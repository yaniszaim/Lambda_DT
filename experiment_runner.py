from __future__ import annotations

from copy import deepcopy
from typing import Any

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset

from backtest import run_lambda_dt_backtests, run_standard_dt_backtests
from data_download import prepare_price_data
from dataset import TrajectoryDataset
from decision_transformer import DecisionTransformer, DecisionTransformerConfig
from features import build_feature_bundle
from lambda_decision_transformer import LambdaDecisionTransformer
from metrics import results_to_metrics_table
from strategies import generate_strategy_trajectories
from utils import resolve_device, set_seed


def masked_action_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    attention_mask: torch.Tensor,
    loss_weights: dict[str, Any],
) -> torch.Tensor:
    mse_per_step = ((predictions - targets) ** 2).mean(dim=-1)
    kl_per_step = F.kl_div(
        (predictions.clamp_min(1e-8)).log(),
        targets.clamp_min(1e-8),
        reduction="none",
    ).sum(dim=-1)

    weights = attention_mask.float()
    mse_loss = (mse_per_step * weights).sum() / weights.sum().clamp_min(1.0)
    kl_loss = (kl_per_step * weights).sum() / weights.sum().clamp_min(1.0)
    mse_weight = float(loss_weights.get("mse", 1.0))
    kl_weight = float(loss_weights.get("kl", 0.0))
    return mse_weight * mse_loss + kl_weight * kl_loss


def build_dataloaders(
    dataset: TrajectoryDataset,
    config: dict[str, Any],
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    val_fraction = float(config["validation_fraction"])
    train_indices: list[int] = []
    val_indices: list[int] = []

    sample_positions_by_trajectory: dict[int, list[tuple[int, int]]] = {}
    for sample_position, (trajectory_index, end_step) in enumerate(dataset.samples):
        sample_positions_by_trajectory.setdefault(trajectory_index, []).append((sample_position, end_step))

    for trajectory_index in sorted(sample_positions_by_trajectory):
        sample_positions = sorted(sample_positions_by_trajectory[trajectory_index], key=lambda item: item[1])
        val_size = max(1, int(len(sample_positions) * val_fraction))
        if val_size >= len(sample_positions):
            val_size = max(1, len(sample_positions) - 1)

        split_point = len(sample_positions) - val_size
        train_indices.extend(position for position, _ in sample_positions[:split_point])
        val_indices.extend(position for position, _ in sample_positions[split_point:])

    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)

    loader_kwargs = {
        "batch_size": int(config["batch_size"]),
        "num_workers": int(config["num_workers"]),
    }
    train_loader = DataLoader(train_subset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_subset, shuffle=False, **loader_kwargs)
    return train_loader, val_loader


def train_single_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict[str, Any],
    device: torch.device,
    use_lambda: bool,
) -> tuple[nn.Module, list[dict[str, float]]]:
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler_config = config.get("scheduler", {})
    scheduler_name = str(scheduler_config.get("name", "none")).lower()
    scheduler = None
    if scheduler_name == "cosine":
        min_lr_ratio = float(scheduler_config.get("min_lr_ratio", 0.1))
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, int(config["epochs"])),
            eta_min=float(config["learning_rate"]) * min_lr_ratio,
        )

    loss_weights = config.get("loss_weights", {"mse": 1.0, "kl": 0.0})
    history: list[dict[str, float]] = []
    best_state = deepcopy(model.state_dict())
    best_val_loss = float("inf")

    model.to(device)
    for epoch in range(1, int(config["epochs"]) + 1):
        model.train()
        train_losses = []
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            if use_lambda:
                predictions = model(
                    states=batch["states"],
                    prev_actions=batch["prev_actions"],
                    returns_to_go=batch["returns_to_go"],
                    timesteps=batch["timesteps"],
                    attention_mask=batch["attention_mask"],
                    lambdas=batch["lambdas"],
                )
            else:
                predictions = model(
                    states=batch["states"],
                    actions=batch["actions"],
                    returns_to_go=batch["returns_to_go"],
                    timesteps=batch["timesteps"],
                    attention_mask=batch["attention_mask"],
                )
            loss = masked_action_loss(
                predictions=predictions,
                targets=batch["actions"],
                attention_mask=batch["attention_mask"],
                loss_weights=loss_weights,
            )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(config["grad_clip_norm"]))
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        val_losses = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {key: value.to(device) for key, value in batch.items()}
                if use_lambda:
                    predictions = model(
                        states=batch["states"],
                        prev_actions=batch["prev_actions"],
                        returns_to_go=batch["returns_to_go"],
                        timesteps=batch["timesteps"],
                        attention_mask=batch["attention_mask"],
                        lambdas=batch["lambdas"],
                    )
                else:
                    predictions = model(
                        states=batch["states"],
                        actions=batch["actions"],
                        returns_to_go=batch["returns_to_go"],
                        timesteps=batch["timesteps"],
                        attention_mask=batch["attention_mask"],
                    )
                val_loss = masked_action_loss(
                    predictions=predictions,
                    targets=batch["actions"],
                    attention_mask=batch["attention_mask"],
                    loss_weights=loss_weights,
                )
                val_losses.append(val_loss.item())

        train_loss = float(sum(train_losses) / max(len(train_losses), 1))
        validation_loss = float(sum(val_losses) / max(len(val_losses), 1))
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": validation_loss,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
            }
        )

        if validation_loss < best_val_loss:
            best_val_loss = validation_loss
            best_state = deepcopy(model.state_dict())

        if scheduler is not None:
            scheduler.step()

    model.load_state_dict(best_state)
    return model, history


def prepare_experiment_data(config: dict[str, Any]) -> dict[str, Any]:
    set_seed(int(config["seed"]))
    device = resolve_device(str(config["train"]["device"]))

    prices, price_meta = prepare_price_data(config["data"])
    bundle = build_feature_bundle(prices=prices, config=config["features"])
    trajectories = generate_strategy_trajectories(
        bundle=bundle,
        config=config["trajectories"],
        start_date=config["data"]["start_date"],
        end_date=config["split"]["train_end_date"],
    )
    dataset = TrajectoryDataset(
        trajectories=trajectories,
        context_length=int(config["model"]["context_length"]),
        sample_stride=int(config["dataset"]["sample_stride"]),
    )
    train_loader, val_loader = build_dataloaders(dataset, config["train"], int(config["seed"]))

    model_config = DecisionTransformerConfig(
        state_dim=dataset.state_dim,
        action_dim=dataset.action_dim,
        context_length=int(config["model"]["context_length"]),
        hidden_size=int(config["model"]["hidden_size"]),
        n_layer=int(config["model"]["n_layer"]),
        n_head=int(config["model"]["n_head"]),
        dropout=float(config["model"]["dropout"]),
        max_timestep=int(config["model"]["max_timestep"]),
    )

    return {
        "config": config,
        "device": device,
        "price_meta": price_meta,
        "bundle": bundle,
        "trajectories": trajectories,
        "dataset": dataset,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "model_config": model_config,
    }


def train_standard_dt(experiment: dict[str, Any]) -> dict[str, Any]:
    model, history = train_single_model(
        model=DecisionTransformer(experiment["model_config"]),
        train_loader=experiment["train_loader"],
        val_loader=experiment["val_loader"],
        config=experiment["config"]["train"],
        device=experiment["device"],
        use_lambda=False,
    )
    return {
        **experiment,
        "model": model,
        "history": history,
        "model_name": "standard_dt",
    }


def train_lambda_dt(experiment: dict[str, Any]) -> dict[str, Any]:
    model, history = train_single_model(
        model=LambdaDecisionTransformer(experiment["model_config"]),
        train_loader=experiment["train_loader"],
        val_loader=experiment["val_loader"],
        config=experiment["config"]["train"],
        device=experiment["device"],
        use_lambda=True,
    )
    return {
        **experiment,
        "model": model,
        "history": history,
        "model_name": "lambda_dt",
    }


def evaluate_standard_dt(experiment: dict[str, Any]) -> dict[str, Any]:
    results = run_standard_dt_backtests(
        standard_model=experiment["model"],
        bundle=experiment["bundle"],
        normalizer=experiment["dataset"].normalizer,
        experiment_config=experiment["config"],
        trajectories=experiment["trajectories"],
        device=experiment["device"],
    )
    metrics = results_to_metrics_table(results)
    return {
        **experiment,
        "backtest_results": results,
        "metrics": metrics,
    }


def evaluate_lambda_dt(experiment: dict[str, Any]) -> dict[str, Any]:
    results = run_lambda_dt_backtests(
        lambda_model=experiment["model"],
        bundle=experiment["bundle"],
        normalizer=experiment["dataset"].normalizer,
        experiment_config=experiment["config"],
        trajectories=experiment["trajectories"],
        device=experiment["device"],
    )
    metrics = results_to_metrics_table(results)
    return {
        **experiment,
        "backtest_results": results,
        "metrics": metrics,
    }


def run_standard_dt_experiment(config: dict[str, Any]) -> dict[str, Any]:
    experiment = prepare_experiment_data(config)
    trained = train_standard_dt(experiment)
    return evaluate_standard_dt(trained)


def run_lambda_dt_experiment(config: dict[str, Any]) -> dict[str, Any]:
    experiment = prepare_experiment_data(config)
    trained = train_lambda_dt(experiment)
    return evaluate_lambda_dt(trained)


def save_model_checkpoint(experiment: dict[str, Any], path: str) -> None:
    torch.save(
        {
            "model_state_dict": experiment["model"].state_dict(),
            "model_config": experiment["model_config"].__dict__,
            "normalizer": experiment["dataset"].normalizer.to_dict(),
            "history": experiment["history"],
            "price_source": experiment["price_meta"]["source"],
        },
        path,
    )


def results_to_return_frame(results: list[dict[str, Any]]) -> pd.DataFrame:
    return pd.concat(
        [result["daily_returns"].rename(result["model_name"]) for result in results],
        axis=1,
    )


def training_history_frame(history: list[dict[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(history)

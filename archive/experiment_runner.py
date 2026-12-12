from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from backtest import backtest_model, resolve_target_rtg, run_lambda_dt_backtests, run_standard_dt_backtests
from data_download import prepare_price_data
from dataset import TrajectoryDataset
from decision_transformer import DecisionTransformer, DecisionTransformerConfig
from features import build_feature_bundle
from lambda_decision_transformer import LambdaDecisionTransformer, ReturnConcatLambdaDecisionTransformer
from metrics import compute_performance_metrics, compute_policy_diagnostics, results_to_metrics_table, results_to_policy_diagnostics_table
from strategies import generate_strategy_trajectories
from utils import ensure_dir, resolve_device, set_seed


def masked_action_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    attention_mask: torch.Tensor,
    loss_weights: dict[str, Any],
    label_smoothing: float = 0.0,
) -> torch.Tensor:
    return masked_action_loss_components(
        predictions=predictions,
        targets=targets,
        attention_mask=attention_mask,
        loss_weights=loss_weights,
        label_smoothing=label_smoothing,
    )["loss"]


def masked_action_loss_components(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    attention_mask: torch.Tensor,
    loss_weights: dict[str, Any],
    label_smoothing: float = 0.0,
) -> dict[str, torch.Tensor]:
    action_dim = targets.shape[-1]
    if label_smoothing > 0.0:
        smoothing = min(max(float(label_smoothing), 0.0), 0.5)
        targets = (1.0 - smoothing) * targets + smoothing / float(action_dim)

    predictions = predictions.clamp_min(1e-8)
    predictions = predictions / predictions.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    targets = targets.clamp_min(1e-8)
    targets = targets / targets.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    mse_per_step = ((predictions - targets) ** 2).mean(dim=-1)
    huber_beta = float(loss_weights.get("huber_beta", 0.01))
    smooth_l1_per_step = F.smooth_l1_loss(
        predictions,
        targets,
        reduction="none",
        beta=max(huber_beta, 1e-8),
    ).mean(dim=-1)
    surrogate_loss_name = str(loss_weights.get("surrogate_loss", "smooth_l1")).lower()
    if surrogate_loss_name in {"mse", "l2"}:
        surrogate_per_step = mse_per_step
    else:
        surrogate_per_step = smooth_l1_per_step

    kl_per_step = (targets * (targets.log() - predictions.log())).sum(dim=-1)
    distribution_loss_name = str(loss_weights.get("distribution_loss", "kl")).lower()
    if distribution_loss_name in {"js", "jensen_shannon", "jensen-shannon"}:
        mixture = (0.5 * (predictions + targets)).clamp_min(1e-8)
        target_kl = (targets * (targets.log() - mixture.log())).sum(dim=-1)
        prediction_kl = (predictions * (predictions.log() - mixture.log())).sum(dim=-1)
        distribution_per_step = 0.5 * (target_kl + prediction_kl)
    else:
        distribution_per_step = kl_per_step
    entropy_per_step = -(predictions * predictions.log()).sum(dim=-1) / max(math.log(action_dim), 1e-8)

    weights = attention_mask.float()
    surrogate_loss = (surrogate_per_step * weights).sum() / weights.sum().clamp_min(1.0)
    mse_loss = (mse_per_step * weights).sum() / weights.sum().clamp_min(1.0)
    distribution_loss = (distribution_per_step * weights).sum() / weights.sum().clamp_min(1.0)
    entropy = (entropy_per_step * weights).sum() / weights.sum().clamp_min(1.0)
    entropy_penalty = 1.0 - entropy
    surrogate_weight = float(loss_weights.get("surrogate", loss_weights.get("mse", 1.0)))
    distribution_weight = float(loss_weights.get("distribution", loss_weights.get("kl", 0.0)))
    entropy_weight = float(loss_weights.get("entropy", 0.0))
    loss = surrogate_weight * surrogate_loss + distribution_weight * distribution_loss + entropy_weight * entropy_penalty
    return {
        "loss": loss,
        "surrogate_loss": surrogate_loss,
        "mse_loss": mse_loss,
        "distribution_loss": distribution_loss,
        "entropy": entropy,
        "entropy_penalty": entropy_penalty,
    }


def loss_weights_for_epoch(config: dict[str, Any], epoch: int) -> dict[str, Any]:
    base_weights = config.get("loss_weights", {"mse": 1.0, "kl": 0.0})
    curriculum = config.get("loss_curriculum", {})
    if not curriculum.get("enabled", False):
        return dict(base_weights)

    transition_epochs = max(1, int(curriculum.get("transition_epochs", curriculum.get("warmup_epochs", 1))))
    raw_progress = min(max((epoch - 1) / float(transition_epochs), 0.0), 1.0)
    schedule = str(curriculum.get("schedule", "linear")).lower()
    if schedule == "cosine":
        progress = 0.5 - 0.5 * math.cos(math.pi * raw_progress)
    else:
        progress = raw_progress

    end_surrogate = float(base_weights.get("surrogate", base_weights.get("mse", 1.0)))
    end_distribution = float(base_weights.get("distribution", base_weights.get("kl", 0.0)))
    end_entropy = float(base_weights.get("entropy", 0.0))

    weights = dict(base_weights)
    start_surrogate = float(
        curriculum.get(
            "start_surrogate",
            curriculum.get("start_mse", base_weights.get("surrogate", base_weights.get("mse", 1.0))),
        )
    )
    start_distribution = float(curriculum.get("start_distribution", curriculum.get("start_kl", 0.0)))
    start_entropy = float(curriculum.get("start_entropy", end_entropy))

    weights["surrogate"] = start_surrogate + progress * (end_surrogate - start_surrogate)
    weights["mse"] = weights["surrogate"]
    weights["distribution"] = start_distribution + progress * (end_distribution - start_distribution)
    weights["entropy"] = start_entropy + progress * (end_entropy - start_entropy)
    weights["curriculum_progress"] = progress
    return weights


def final_loss_weights(config: dict[str, Any]) -> dict[str, Any]:
    weights = dict(config.get("loss_weights", {"mse": 1.0, "kl": 0.0}))
    if "surrogate" not in weights and "mse" in weights:
        weights["surrogate"] = weights["mse"]
    if "mse" not in weights and "surrogate" in weights:
        weights["mse"] = weights["surrogate"]
    weights["curriculum_progress"] = 1.0
    return weights


def label_smoothing_for_epoch(config: dict[str, Any], epoch: int) -> float:
    base_smoothing = float(config.get("label_smoothing", 0.0))
    curriculum = config.get("loss_curriculum", {})
    if not curriculum.get("enabled", False):
        return base_smoothing

    transition_epochs = max(1, int(curriculum.get("transition_epochs", curriculum.get("warmup_epochs", 1))))
    raw_progress = min(max((epoch - 1) / float(transition_epochs), 0.0), 1.0)
    schedule = str(curriculum.get("schedule", "linear")).lower()
    if schedule == "cosine":
        progress = 0.5 - 0.5 * math.cos(math.pi * raw_progress)
    else:
        progress = raw_progress

    start = float(curriculum.get("start_label_smoothing", base_smoothing))
    end = float(curriculum.get("end_label_smoothing", base_smoothing))
    return start + progress * (end - start)


def final_label_smoothing(config: dict[str, Any]) -> float:
    base_smoothing = float(config.get("label_smoothing", 0.0))
    curriculum = config.get("loss_curriculum", {})
    if curriculum.get("enabled", False):
        return float(curriculum.get("end_label_smoothing", base_smoothing))
    return base_smoothing


def loss_settings_for_metric(
    config: dict[str, Any],
    epoch: int,
    metric_mode: str,
) -> tuple[dict[str, Any], float]:
    if metric_mode in {"fixed", "final", "selection"}:
        return final_loss_weights(config), final_label_smoothing(config)
    return loss_weights_for_epoch(config, epoch), label_smoothing_for_epoch(config, epoch)


def _trajectory_quality_score(rewards: np.ndarray, metric: str) -> float:
    rewards = np.asarray(rewards, dtype=float)
    if rewards.size == 0:
        return 0.0

    total_return = float(np.prod(1.0 + rewards) - 1.0)
    volatility = float(rewards.std())
    downside = np.minimum(rewards, 0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside))))
    wealth = np.cumprod(1.0 + rewards)
    drawdown = wealth / np.maximum.accumulate(wealth) - 1.0
    max_drawdown = abs(float(drawdown.min()))

    if metric == "total_return":
        return total_return
    if metric == "sortino":
        return float(rewards.mean() / max(downside_deviation, 1e-8))
    if metric == "return_drawdown":
        return total_return / max(max_drawdown, 1e-8)
    return float(rewards.mean() / max(volatility, 1e-8))


def _quality_replay_sampler(
    dataset: TrajectoryDataset,
    train_indices: list[int],
    config: dict[str, Any],
    seed: int,
) -> WeightedRandomSampler | None:
    sampling_config = config.get("sampling", {})
    method = str(sampling_config.get("method", "uniform"))
    if method not in {"quality_replay", "recent_quality_replay", "balanced_recent_replay"}:
        return None

    metric = str(sampling_config.get("metric", "sharpe"))
    temperature = float(sampling_config.get("temperature", 1.0))
    recency_strength = float(sampling_config.get("recency_strength", 0.0))
    min_weight = float(sampling_config.get("min_weight", 0.5))
    max_weight = float(sampling_config.get("max_weight", 2.0))
    epoch_size_multiplier = float(sampling_config.get("epoch_size_multiplier", 1.0))
    replacement = bool(sampling_config.get("replacement", True))

    if method == "balanced_recent_replay":
        trajectory_counts = np.zeros(len(dataset.trajectories), dtype=float)
        for sample_position in train_indices:
            trajectory_index, _ = dataset.samples[sample_position]
            trajectory_counts[trajectory_index] += 1.0
        trajectory_weights = 1.0 / np.clip(trajectory_counts, 1.0, None)
        trajectory_weights = trajectory_weights / max(float(trajectory_weights.mean()), 1e-8)
    else:
        quality = np.asarray(
            [_trajectory_quality_score(trajectory["rewards"], metric) for trajectory in dataset.trajectories],
            dtype=float,
        )
        quality = np.nan_to_num(quality, nan=0.0, posinf=0.0, neginf=0.0)
        if float(quality.std()) > 1e-8:
            quality = (quality - float(quality.mean())) / float(quality.std())
        else:
            quality = np.zeros_like(quality)
        trajectory_weights = np.exp(temperature * quality)

    trajectory_weights = np.clip(trajectory_weights, min_weight, max_weight)
    sample_weights = []
    for sample_position in train_indices:
        trajectory_index, end_step = dataset.samples[sample_position]
        sample_weight = float(trajectory_weights[trajectory_index])
        if method in {"recent_quality_replay", "balanced_recent_replay"}:
            max_end_step = max(1, len(dataset.trajectories[trajectory_index]["states"]) - 1)
            recency = float(end_step) / float(max_end_step)
            sample_weight *= 1.0 + recency_strength * recency
        sample_weights.append(sample_weight)

    sample_weights_array = np.asarray(sample_weights, dtype=float)
    sample_weights_array = sample_weights_array / max(float(sample_weights_array.mean()), 1e-8)
    sample_weights_array = np.clip(sample_weights_array, min_weight, max_weight)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights_array, dtype=torch.double),
        num_samples=max(1, int(len(sample_weights_array) * epoch_size_multiplier)),
        replacement=replacement,
        generator=generator,
    )


def _mix_actions_with_uniform(actions: torch.Tensor, mix_amount: float) -> torch.Tensor:
    if mix_amount <= 0.0:
        return actions
    action_dim = actions.shape[-1]
    uniform = torch.full_like(actions, 1.0 / float(action_dim))
    return (1.0 - mix_amount) * actions + mix_amount * uniform


def augment_training_inputs(
    batch: dict[str, torch.Tensor],
    config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    augmentation = config.get("augmentation", {})
    if not augmentation.get("enabled", False):
        return batch

    augmented = dict(batch)
    state_noise_std = float(augmentation.get("state_noise_std", 0.0))
    state_dropout = float(augmentation.get("state_dropout", 0.0))
    action_mix = float(augmentation.get("action_mix", 0.0))

    if state_noise_std > 0.0:
        mask = augmented["attention_mask"].unsqueeze(-1)
        augmented["states"] = augmented["states"] + torch.randn_like(augmented["states"]) * state_noise_std * mask
    if state_dropout > 0.0:
        augmented["states"] = F.dropout(augmented["states"], p=min(max(state_dropout, 0.0), 0.8), training=True)
    if action_mix > 0.0:
        if "actions" in augmented:
            augmented["actions"] = _mix_actions_with_uniform(augmented["actions"], action_mix)
        if "prev_actions" in augmented:
            augmented["prev_actions"] = _mix_actions_with_uniform(augmented["prev_actions"], action_mix)

    return augmented


def _predict_actions(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    use_lambda: bool,
) -> torch.Tensor:
    if use_lambda:
        return model(
            states=batch["states"],
            prev_actions=batch["prev_actions"],
            returns_to_go=batch["returns_to_go"],
            timesteps=batch["timesteps"],
            attention_mask=batch["attention_mask"],
            lambdas=batch["lambdas"],
        )

    return model(
        states=batch["states"],
        actions=batch["actions"],
        returns_to_go=batch["returns_to_go"],
        timesteps=batch["timesteps"],
        attention_mask=batch["attention_mask"],
    )


def _uniform_action_predictions(batch: dict[str, torch.Tensor]) -> torch.Tensor:
    action_dim = batch["actions"].shape[-1]
    return torch.full_like(batch["actions"], 1.0 / float(action_dim))


@torch.no_grad()
def evaluate_action_loss(
    model: nn.Module,
    data_loader: DataLoader,
    config: dict[str, Any],
    device: torch.device,
    use_lambda: bool,
    epoch: int,
    uniform_baseline: bool = False,
    metric_mode: str = "curriculum",
) -> tuple[dict[str, float], pd.DataFrame]:
    model.eval()
    loss_weights, label_smoothing = loss_settings_for_metric(config, epoch, metric_mode)
    overall_rows: list[dict[str, float]] = []
    strategy_rows: dict[int, list[dict[str, float]]] = {}

    for batch in data_loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        predictions = _uniform_action_predictions(batch) if uniform_baseline else _predict_actions(model, batch, use_lambda)
        components = masked_action_loss_components(
            predictions=predictions,
            targets=batch["actions"],
            attention_mask=batch["attention_mask"],
            loss_weights=loss_weights,
            label_smoothing=label_smoothing,
        )
        overall_rows.append({key: float(value.item()) for key, value in components.items()})

        for strategy_index in batch["strategy_index"].detach().cpu().unique().tolist():
            row_mask = batch["strategy_index"] == int(strategy_index)
            strategy_components = masked_action_loss_components(
                predictions=predictions[row_mask],
                targets=batch["actions"][row_mask],
                attention_mask=batch["attention_mask"][row_mask],
                loss_weights=loss_weights,
                label_smoothing=label_smoothing,
            )
            strategy_rows.setdefault(int(strategy_index), []).append(
                {key: float(value.item()) for key, value in strategy_components.items()}
            )

    def mean_component(rows: list[dict[str, float]], key: str) -> float:
        return float(sum(row[key] for row in rows) / max(len(rows), 1))

    overall = {
        "loss": mean_component(overall_rows, "loss"),
        "surrogate_loss": mean_component(overall_rows, "surrogate_loss"),
        "mse_loss": mean_component(overall_rows, "mse_loss"),
        "distribution_loss": mean_component(overall_rows, "distribution_loss"),
        "entropy": mean_component(overall_rows, "entropy"),
        "entropy_penalty": mean_component(overall_rows, "entropy_penalty"),
    }
    by_strategy = pd.DataFrame(
        [
            {
                "strategy_index": strategy_index,
                "loss": mean_component(rows, "loss"),
                "surrogate_loss": mean_component(rows, "surrogate_loss"),
                "mse_loss": mean_component(rows, "mse_loss"),
                "distribution_loss": mean_component(rows, "distribution_loss"),
                "entropy": mean_component(rows, "entropy"),
                "entropy_penalty": mean_component(rows, "entropy_penalty"),
            }
            for strategy_index, rows in sorted(strategy_rows.items())
        ]
    )
    return overall, by_strategy


def build_dataloaders(
    dataset: TrajectoryDataset,
    config: dict[str, Any],
    seed: int,
) -> tuple[DataLoader, DataLoader]:
    val_fraction = float(config["validation_fraction"])
    validation_split = str(config.get("validation_split", "chronological")).lower()
    rng = np.random.default_rng(seed)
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

        if validation_split in {"random", "random_by_trajectory", "stratified_random"}:
            shuffled_positions = list(sample_positions)
            rng.shuffle(shuffled_positions)
            val_sample_positions = sorted(shuffled_positions[:val_size], key=lambda item: item[1])
            train_sample_positions = sorted(shuffled_positions[val_size:], key=lambda item: item[1])
        else:
            split_point = len(sample_positions) - val_size
            train_sample_positions = sample_positions[:split_point]
            val_sample_positions = sample_positions[split_point:]

        train_indices.extend(position for position, _ in train_sample_positions)
        val_indices.extend(position for position, _ in val_sample_positions)

    train_subset = Subset(dataset, train_indices)
    val_subset = Subset(dataset, val_indices)
    train_sampler = _quality_replay_sampler(
        dataset=dataset,
        train_indices=train_indices,
        config=config,
        seed=seed,
    )

    loader_kwargs = {
        "batch_size": int(config["batch_size"]),
        "num_workers": int(config["num_workers"]),
    }
    train_loader = DataLoader(
        train_subset,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        **loader_kwargs,
    )
    val_loader = DataLoader(val_subset, shuffle=False, **loader_kwargs)
    return train_loader, val_loader


def standard_dt_test_snapshot(
    model: nn.Module,
    experiment: dict[str, Any],
    epoch: int,
) -> dict[str, float]:
    split_config = experiment["config"]["split"]
    target_rtg = resolve_target_rtg(
        trajectories=experiment["trajectories"],
        backtest_config=experiment["config"]["backtest"],
    )
    result = backtest_model(
        model=model,
        bundle=experiment["bundle"],
        normalizer=experiment["dataset"].normalizer,
        config=experiment["config"],
        start_date=split_config["test_start_date"],
        end_date=experiment["bundle"]["states"].index.max().strftime("%Y-%m-%d"),
        target_rtg=target_rtg,
        device=experiment["device"],
        model_name="standard_dt",
        family="standard_dt",
        lambda_value=None,
    )
    performance = compute_performance_metrics(result["daily_returns"])
    policy = compute_policy_diagnostics(result["weights"])
    return {
        "test_epoch": float(epoch),
        **{f"test_{key}": value for key, value in performance.items()},
        **{f"test_policy_{key}": value for key, value in policy.items()},
    }


def should_run_on_the_fly_test(train_config: dict[str, Any], epoch: int, final_epoch: int) -> bool:
    test_config = train_config.get("on_the_fly_test", {})
    if not test_config.get("enabled", False):
        return False
    if epoch == 0:
        return bool(test_config.get("include_epoch0", True))
    start_epoch = int(test_config.get("start_epoch", 1))
    interval = max(1, int(test_config.get("interval", 50)))
    include_final = bool(test_config.get("include_final", True))
    return epoch >= start_epoch and (epoch % interval == 0 or (include_final and epoch == final_epoch))


def train_single_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: dict[str, Any],
    device: torch.device,
    use_lambda: bool,
    test_evaluator: Callable[[nn.Module, int], dict[str, float]] | None = None,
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
    elif scheduler_name in {"plateau", "reduce_on_plateau", "reduce_lr_on_plateau"}:
        min_lr_ratio = float(scheduler_config.get("min_lr_ratio", 0.05))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(scheduler_config.get("factor", 0.5)),
            patience=int(scheduler_config.get("patience", 6)),
            threshold=float(scheduler_config.get("threshold", 1e-5)),
            min_lr=float(config["learning_rate"]) * min_lr_ratio,
        )

    early_stopping = config.get("early_stopping", {})
    early_stopping_enabled = bool(early_stopping.get("enabled", False))
    early_stopping_patience = int(early_stopping.get("patience", 10))
    early_stopping_min_delta = float(early_stopping.get("min_delta", 0.0))
    early_stopping_min_epochs = int(
        early_stopping.get("min_epochs", early_stopping.get("min_epochs_before_stopping", 0))
    )
    history: list[dict[str, float]] = []
    best_state = deepcopy(model.state_dict())
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    final_epoch = int(config["epochs"])

    model.to(device)
    initial_loss_weights = loss_weights_for_epoch(config, 1)
    fixed_loss_weights = final_loss_weights(config)
    fixed_label_smoothing = final_label_smoothing(config)
    initial_curriculum_val, _ = evaluate_action_loss(
        model=model,
        data_loader=val_loader,
        config=config,
        device=device,
        use_lambda=use_lambda,
        epoch=1,
        metric_mode="curriculum",
    )
    initial_fixed_val, _ = evaluate_action_loss(
        model=model,
        data_loader=val_loader,
        config=config,
        device=device,
        use_lambda=use_lambda,
        epoch=1,
        metric_mode="final",
    )
    best_val_loss = initial_fixed_val["loss"]
    initial_row = {
        "epoch": 0,
        "train_loss": float("nan"),
        "val_loss": initial_fixed_val["loss"],
        "train_curriculum_loss": float("nan"),
        "val_curriculum_loss": initial_curriculum_val["loss"],
        "train_surrogate_loss": float("nan"),
        "val_surrogate_loss": initial_fixed_val["surrogate_loss"],
        "train_mse_loss": float("nan"),
        "val_mse_loss": initial_fixed_val["mse_loss"],
        "train_distribution_loss": float("nan"),
        "val_distribution_loss": initial_fixed_val["distribution_loss"],
        "train_entropy": float("nan"),
        "val_entropy": initial_fixed_val["entropy"],
        "train_entropy_penalty": float("nan"),
        "val_entropy_penalty": initial_fixed_val["entropy_penalty"],
        "train_curriculum_surrogate_loss": float("nan"),
        "val_curriculum_surrogate_loss": initial_curriculum_val["surrogate_loss"],
        "train_curriculum_mse_loss": float("nan"),
        "val_curriculum_mse_loss": initial_curriculum_val["mse_loss"],
        "train_curriculum_distribution_loss": float("nan"),
        "val_curriculum_distribution_loss": initial_curriculum_val["distribution_loss"],
        "train_curriculum_entropy": float("nan"),
        "val_curriculum_entropy": initial_curriculum_val["entropy"],
        "train_curriculum_entropy_penalty": float("nan"),
        "val_curriculum_entropy_penalty": initial_curriculum_val["entropy_penalty"],
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
        "surrogate_weight": float(initial_loss_weights.get("surrogate", initial_loss_weights.get("mse", 0.0))),
        "mse_weight": float(initial_loss_weights.get("mse", 0.0)),
        "distribution_weight": float(initial_loss_weights.get("distribution", initial_loss_weights.get("kl", 0.0))),
        "entropy_weight": float(initial_loss_weights.get("entropy", 0.0)),
        "label_smoothing": float(label_smoothing_for_epoch(config, 1)),
        "selection_surrogate_weight": float(fixed_loss_weights.get("surrogate", fixed_loss_weights.get("mse", 0.0))),
        "selection_distribution_weight": float(
            fixed_loss_weights.get("distribution", fixed_loss_weights.get("kl", 0.0))
        ),
        "selection_entropy_weight": float(fixed_loss_weights.get("entropy", 0.0)),
        "selection_label_smoothing": float(fixed_label_smoothing),
        "selection_metric": initial_fixed_val["loss"],
        "curriculum_progress": float(initial_loss_weights.get("curriculum_progress", 1.0)),
        "epochs_without_improvement": 0.0,
        "early_stopped": 0.0,
    }
    if test_evaluator is not None and should_run_on_the_fly_test(config, epoch=0, final_epoch=final_epoch):
        initial_row.update(test_evaluator(model, 0))
    history.append(initial_row)

    for epoch in range(1, final_epoch + 1):
        loss_weights = loss_weights_for_epoch(config, epoch)
        model.train()
        train_curriculum_components: list[dict[str, float]] = []
        train_fixed_components: list[dict[str, float]] = []
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            input_batch = augment_training_inputs(batch, config)
            optimizer.zero_grad(set_to_none=True)
            predictions = _predict_actions(model, input_batch, use_lambda)
            loss_components = masked_action_loss_components(
                predictions=predictions,
                targets=batch["actions"],
                attention_mask=batch["attention_mask"],
                loss_weights=loss_weights,
                label_smoothing=label_smoothing_for_epoch(config, epoch),
            )
            loss = loss_components["loss"]
            with torch.no_grad():
                fixed_loss_components = masked_action_loss_components(
                    predictions=predictions,
                    targets=batch["actions"],
                    attention_mask=batch["attention_mask"],
                    loss_weights=fixed_loss_weights,
                    label_smoothing=fixed_label_smoothing,
                )
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(config["grad_clip_norm"]))
            optimizer.step()
            train_curriculum_components.append({key: float(value.item()) for key, value in loss_components.items()})
            train_fixed_components.append({key: float(value.item()) for key, value in fixed_loss_components.items()})

        def mean_component(component_rows: list[dict[str, float]], key: str) -> float:
            return float(sum(row[key] for row in component_rows) / max(len(component_rows), 1))

        val_curriculum_overall, _ = evaluate_action_loss(
            model=model,
            data_loader=val_loader,
            config=config,
            device=device,
            use_lambda=use_lambda,
            epoch=epoch,
            metric_mode="curriculum",
        )
        val_fixed_overall, _ = evaluate_action_loss(
            model=model,
            data_loader=val_loader,
            config=config,
            device=device,
            use_lambda=use_lambda,
            epoch=epoch,
            metric_mode="final",
        )
        train_loss = mean_component(train_fixed_components, "loss")
        train_curriculum_loss = mean_component(train_curriculum_components, "loss")
        validation_loss = val_fixed_overall["loss"]
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": validation_loss,
            "train_curriculum_loss": train_curriculum_loss,
            "val_curriculum_loss": val_curriculum_overall["loss"],
            "train_surrogate_loss": mean_component(train_fixed_components, "surrogate_loss"),
            "val_surrogate_loss": val_fixed_overall["surrogate_loss"],
            "train_mse_loss": mean_component(train_fixed_components, "mse_loss"),
            "val_mse_loss": val_fixed_overall["mse_loss"],
            "train_distribution_loss": mean_component(train_fixed_components, "distribution_loss"),
            "val_distribution_loss": val_fixed_overall["distribution_loss"],
            "train_entropy": mean_component(train_fixed_components, "entropy"),
            "val_entropy": val_fixed_overall["entropy"],
            "train_entropy_penalty": mean_component(train_fixed_components, "entropy_penalty"),
            "val_entropy_penalty": val_fixed_overall["entropy_penalty"],
            "train_curriculum_surrogate_loss": mean_component(train_curriculum_components, "surrogate_loss"),
            "val_curriculum_surrogate_loss": val_curriculum_overall["surrogate_loss"],
            "train_curriculum_mse_loss": mean_component(train_curriculum_components, "mse_loss"),
            "val_curriculum_mse_loss": val_curriculum_overall["mse_loss"],
            "train_curriculum_distribution_loss": mean_component(train_curriculum_components, "distribution_loss"),
            "val_curriculum_distribution_loss": val_curriculum_overall["distribution_loss"],
            "train_curriculum_entropy": mean_component(train_curriculum_components, "entropy"),
            "val_curriculum_entropy": val_curriculum_overall["entropy"],
            "train_curriculum_entropy_penalty": mean_component(train_curriculum_components, "entropy_penalty"),
            "val_curriculum_entropy_penalty": val_curriculum_overall["entropy_penalty"],
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "surrogate_weight": float(loss_weights.get("surrogate", loss_weights.get("mse", 0.0))),
            "mse_weight": float(loss_weights.get("mse", 0.0)),
            "distribution_weight": float(loss_weights.get("distribution", loss_weights.get("kl", 0.0))),
            "entropy_weight": float(loss_weights.get("entropy", 0.0)),
            "label_smoothing": float(label_smoothing_for_epoch(config, epoch)),
            "selection_surrogate_weight": float(fixed_loss_weights.get("surrogate", fixed_loss_weights.get("mse", 0.0))),
            "selection_distribution_weight": float(
                fixed_loss_weights.get("distribution", fixed_loss_weights.get("kl", 0.0))
            ),
            "selection_entropy_weight": float(fixed_loss_weights.get("entropy", 0.0)),
            "selection_label_smoothing": float(fixed_label_smoothing),
            "selection_metric": validation_loss,
            "curriculum_progress": float(loss_weights.get("curriculum_progress", 1.0)),
            "epochs_without_improvement": float(epochs_without_improvement),
            "early_stopped": 0.0,
        }
        if test_evaluator is not None and should_run_on_the_fly_test(config, epoch=epoch, final_epoch=final_epoch):
            row.update(test_evaluator(model, epoch))
        history.append(row)

        if validation_loss < best_val_loss - early_stopping_min_delta:
            best_val_loss = validation_loss
            best_state = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            if epoch >= early_stopping_min_epochs:
                epochs_without_improvement += 1
            else:
                epochs_without_improvement = 0

        if scheduler is not None and scheduler_name in {"plateau", "reduce_on_plateau", "reduce_lr_on_plateau"}:
            scheduler.step(validation_loss)
        elif scheduler is not None:
            scheduler.step()

        history[-1]["epochs_without_improvement"] = float(epochs_without_improvement)
        if (
            early_stopping_enabled
            and epoch >= early_stopping_min_epochs
            and epochs_without_improvement >= early_stopping_patience
        ):
            history[-1]["early_stopped"] = 1.0
            break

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


def validation_diagnostics(
    model: nn.Module,
    experiment: dict[str, Any],
    use_lambda: bool,
) -> pd.DataFrame:
    epoch = max(1, len(experiment.get("history", [])) - 1)
    model_overall, model_by_strategy = evaluate_action_loss(
        model=model,
        data_loader=experiment["val_loader"],
        config=experiment["config"]["train"],
        device=experiment["device"],
        use_lambda=use_lambda,
        epoch=epoch,
        metric_mode="final",
    )
    uniform_overall, uniform_by_strategy = evaluate_action_loss(
        model=model,
        data_loader=experiment["val_loader"],
        config=experiment["config"]["train"],
        device=experiment["device"],
        use_lambda=use_lambda,
        epoch=epoch,
        uniform_baseline=True,
        metric_mode="final",
    )
    loss_weights = final_loss_weights(experiment["config"]["train"])
    surrogate_weight = float(loss_weights.get("surrogate", loss_weights.get("mse", 1.0)))
    distribution_weight = float(loss_weights.get("distribution", loss_weights.get("kl", 0.0)))

    def weighted_imitation_loss(row: dict[str, float], suffix: str = "") -> float:
        return (
            surrogate_weight * float(row[f"surrogate_loss{suffix}"])
            + distribution_weight * float(row[f"distribution_loss{suffix}"])
        )

    model_weighted_imitation = weighted_imitation_loss(model_overall)
    uniform_weighted_imitation = weighted_imitation_loss(uniform_overall)

    strategy_names = experiment["dataset"].strategy_names
    rows = [
        {
            "strategy_name": "ALL",
            "model_loss": model_overall["loss"],
            "uniform_loss": uniform_overall["loss"],
            "model_weighted_imitation_loss": model_weighted_imitation,
            "uniform_weighted_imitation_loss": uniform_weighted_imitation,
            "weighted_imitation_improvement_vs_uniform": uniform_weighted_imitation - model_weighted_imitation,
            "model_mse_loss": model_overall["mse_loss"],
            "uniform_mse_loss": uniform_overall["mse_loss"],
            "model_surrogate_loss": model_overall["surrogate_loss"],
            "uniform_surrogate_loss": uniform_overall["surrogate_loss"],
            "model_distribution_loss": model_overall["distribution_loss"],
            "uniform_distribution_loss": uniform_overall["distribution_loss"],
        }
    ]

    if not model_by_strategy.empty and not uniform_by_strategy.empty:
        merged = model_by_strategy.merge(
            uniform_by_strategy,
            on="strategy_index",
            suffixes=("_model", "_uniform"),
        )
        for _, row in merged.iterrows():
            strategy_index = int(row["strategy_index"])
            model_strategy = {
                "surrogate_loss": float(row["surrogate_loss_model"]),
                "mse_loss": float(row["mse_loss_model"]),
                "distribution_loss": float(row["distribution_loss_model"]),
            }
            uniform_strategy = {
                "surrogate_loss": float(row["surrogate_loss_uniform"]),
                "mse_loss": float(row["mse_loss_uniform"]),
                "distribution_loss": float(row["distribution_loss_uniform"]),
            }
            model_strategy_imitation = weighted_imitation_loss(model_strategy)
            uniform_strategy_imitation = weighted_imitation_loss(uniform_strategy)
            rows.append(
                {
                    "strategy_name": strategy_names[strategy_index],
                    "model_loss": float(row["loss_model"]),
                    "uniform_loss": float(row["loss_uniform"]),
                    "model_weighted_imitation_loss": model_strategy_imitation,
                    "uniform_weighted_imitation_loss": uniform_strategy_imitation,
                    "weighted_imitation_improvement_vs_uniform": uniform_strategy_imitation - model_strategy_imitation,
                    "model_mse_loss": float(row["mse_loss_model"]),
                    "uniform_mse_loss": float(row["mse_loss_uniform"]),
                    "model_surrogate_loss": float(row["surrogate_loss_model"]),
                    "uniform_surrogate_loss": float(row["surrogate_loss_uniform"]),
                    "model_distribution_loss": float(row["distribution_loss_model"]),
                    "uniform_distribution_loss": float(row["distribution_loss_uniform"]),
                }
            )

    return pd.DataFrame(rows).sort_values("strategy_name")


def train_standard_dt(experiment: dict[str, Any]) -> dict[str, Any]:
    test_evaluator = lambda model, epoch: standard_dt_test_snapshot(model, experiment, epoch)
    model, history = train_single_model(
        model=DecisionTransformer(experiment["model_config"]),
        train_loader=experiment["train_loader"],
        val_loader=experiment["val_loader"],
        config=experiment["config"]["train"],
        device=experiment["device"],
        use_lambda=False,
        test_evaluator=test_evaluator,
    )
    trained = {
        **experiment,
        "model": model,
        "history": history,
        "model_name": "standard_dt",
    }
    trained["validation_diagnostics"] = validation_diagnostics(
        model=model,
        experiment=trained,
        use_lambda=False,
    )
    return {
        **trained,
    }


def train_lambda_dt(experiment: dict[str, Any]) -> dict[str, Any]:
    lambda_conditioning = str(experiment["config"].get("model", {}).get("lambda_conditioning", "token")).lower()
    model_class = (
        ReturnConcatLambdaDecisionTransformer
        if lambda_conditioning in {"return_concat", "rtg_concat", "lambda_rtg_concat", "concat"}
        else LambdaDecisionTransformer
    )
    model, history = train_single_model(
        model=model_class(experiment["model_config"]),
        train_loader=experiment["train_loader"],
        val_loader=experiment["val_loader"],
        config=experiment["config"]["train"],
        device=experiment["device"],
        use_lambda=True,
    )
    trained = {
        **experiment,
        "model": model,
        "history": history,
        "model_name": f"lambda_dt_{lambda_conditioning}",
    }
    trained["validation_diagnostics"] = validation_diagnostics(
        model=model,
        experiment=trained,
        use_lambda=True,
    )
    return {
        **trained,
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
    policy_diagnostics = results_to_policy_diagnostics_table(results)
    return {
        **experiment,
        "backtest_results": results,
        "metrics": metrics,
        "policy_diagnostics": policy_diagnostics,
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
    policy_diagnostics = results_to_policy_diagnostics_table(results)
    return {
        **experiment,
        "backtest_results": results,
        "metrics": metrics,
        "policy_diagnostics": policy_diagnostics,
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


def _config_for_seed(config: dict[str, Any], seed: int) -> dict[str, Any]:
    seeded_config = deepcopy(config)
    seeded_config["seed"] = int(seed)
    return seeded_config


def _metrics_with_seed(metrics: pd.DataFrame, seed: int) -> pd.DataFrame:
    frame = metrics.copy()
    frame.insert(0, "seed", int(seed))
    return frame


def _aggregate_metrics_by_model(all_metrics: pd.DataFrame) -> pd.DataFrame:
    metric_columns = [
        "total_return",
        "annualized_return",
        "annualized_volatility",
        "downside_deviation",
        "sharpe",
        "sortino",
        "max_drawdown",
    ]
    grouped = (
        all_metrics.groupby(["model_name", "family", "lambda_value"], dropna=False)[metric_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    grouped.columns = [
        "_".join(str(part) for part in column if str(part))
        if isinstance(column, tuple)
        else str(column)
        for column in grouped.columns
    ]
    rename_map = {
        "model_name_": "model_name",
        "family_": "family",
        "lambda_value_": "lambda_value",
    }
    return grouped.rename(columns=rename_map).sort_values(["family", "lambda_value", "model_name"], na_position="last")


def _standard_dt_seed_summary(all_metrics: pd.DataFrame) -> pd.DataFrame:
    return all_metrics[all_metrics["model_name"] == "standard_dt"].copy().sort_values("seed")


def _lambda_dt_seed_summary(all_metrics: pd.DataFrame) -> pd.DataFrame:
    return all_metrics[all_metrics["family"] == "lambda_dt"].copy().sort_values(["seed", "lambda_value"])


def _aggregate_policy_diagnostics_by_model(all_policy_diagnostics: pd.DataFrame) -> pd.DataFrame:
    if all_policy_diagnostics.empty:
        return all_policy_diagnostics
    excluded = {"seed", "model_name", "family", "lambda_value"}
    diagnostic_columns = [column for column in all_policy_diagnostics.columns if column not in excluded]
    grouped = (
        all_policy_diagnostics.groupby(["model_name", "family", "lambda_value"], dropna=False)[diagnostic_columns]
        .agg(["mean", "std"])
        .reset_index()
    )
    grouped.columns = [
        "_".join(str(part) for part in column if str(part))
        if isinstance(column, tuple)
        else str(column)
        for column in grouped.columns
    ]
    rename_map = {
        "model_name_": "model_name",
        "family_": "family",
        "lambda_value_": "lambda_value",
    }
    return grouped.rename(columns=rename_map).sort_values(["family", "lambda_value", "model_name"], na_position="last")


def _best_lambda_seed(lambda_dt_seed_metrics: pd.DataFrame) -> int:
    seed_summary = (
        lambda_dt_seed_metrics.groupby("seed")[["sharpe", "annualized_return", "max_drawdown"]]
        .agg({"sharpe": "mean", "annualized_return": "mean", "max_drawdown": "mean"})
        .reset_index()
        .sort_values(["sharpe", "annualized_return", "max_drawdown"], ascending=[False, False, False])
    )
    return int(seed_summary.iloc[0]["seed"])


def _save_study_outputs(study: dict[str, Any], config: dict[str, Any]) -> Path:
    study_config = config.get("study", {})
    output_root = ensure_dir(study_config.get("output_dir", "data/outputs/standard_dt"))
    run_name = study_config.get("run_name", "standard_dt_run")
    run_dir = ensure_dir(output_root / run_name)

    with (run_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    study["all_metrics"].to_csv(run_dir / "all_metrics.csv", index=False)
    study["summary_metrics"].to_csv(run_dir / "summary_metrics.csv", index=False)
    study["standard_dt_seed_metrics"].to_csv(run_dir / "standard_dt_seed_metrics.csv", index=False)
    if "all_policy_diagnostics" in study:
        study["all_policy_diagnostics"].to_csv(run_dir / "all_policy_diagnostics.csv", index=False)
    if "summary_policy_diagnostics" in study:
        study["summary_policy_diagnostics"].to_csv(run_dir / "summary_policy_diagnostics.csv", index=False)

    for seed, run in study["seed_runs"].items():
        seed_dir = ensure_dir(run_dir / f"seed_{seed}")
        run["metrics"].to_csv(seed_dir / "metrics.csv", index=False)
        if "policy_diagnostics" in run:
            run["policy_diagnostics"].to_csv(seed_dir / "policy_diagnostics.csv", index=False)
        results_to_return_frame(run["backtest_results"]).to_csv(seed_dir / "backtest_returns.csv")
        training_history_frame(run["history"]).to_csv(seed_dir / "training_history.csv", index=False)
        if "validation_diagnostics" in run:
            run["validation_diagnostics"].to_csv(seed_dir / "validation_diagnostics.csv", index=False)
        if study_config.get("save_checkpoints", True):
            save_model_checkpoint(run, str(seed_dir / "standard_dt_checkpoint.pt"))

    return run_dir


def _save_lambda_study_outputs(study: dict[str, Any], config: dict[str, Any]) -> Path:
    study_config = config.get("study", {})
    output_root = ensure_dir(study_config.get("output_dir", "data/outputs/lambda_dt_trajectory"))
    run_name = study_config.get("run_name", "lambda_dt_trajectory_run")
    run_dir = ensure_dir(output_root / run_name)

    with (run_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(config, handle, indent=2)

    study["all_metrics"].to_csv(run_dir / "all_metrics.csv", index=False)
    study["summary_metrics"].to_csv(run_dir / "summary_metrics.csv", index=False)
    study["lambda_dt_seed_metrics"].to_csv(run_dir / "lambda_dt_seed_metrics.csv", index=False)
    if "all_policy_diagnostics" in study:
        study["all_policy_diagnostics"].to_csv(run_dir / "all_policy_diagnostics.csv", index=False)
    if "summary_policy_diagnostics" in study:
        study["summary_policy_diagnostics"].to_csv(run_dir / "summary_policy_diagnostics.csv", index=False)

    for seed, run in study["seed_runs"].items():
        seed_dir = ensure_dir(run_dir / f"seed_{seed}")
        run["metrics"].to_csv(seed_dir / "metrics.csv", index=False)
        if "policy_diagnostics" in run:
            run["policy_diagnostics"].to_csv(seed_dir / "policy_diagnostics.csv", index=False)
        results_to_return_frame(run["backtest_results"]).to_csv(seed_dir / "backtest_returns.csv")
        training_history_frame(run["history"]).to_csv(seed_dir / "training_history.csv", index=False)
        if "validation_diagnostics" in run:
            run["validation_diagnostics"].to_csv(seed_dir / "validation_diagnostics.csv", index=False)
        if study_config.get("save_checkpoints", True):
            save_model_checkpoint(run, str(seed_dir / "lambda_dt_checkpoint.pt"))

    return run_dir


def run_standard_dt_study(config: dict[str, Any]) -> dict[str, Any]:
    study_config = config.get("study", {})
    seeds = study_config.get("seeds", [int(config["seed"])])
    seed_runs: dict[int, dict[str, Any]] = {}
    all_metrics = []
    all_policy_diagnostics = []

    for seed in seeds:
        run = run_standard_dt_experiment(_config_for_seed(config, int(seed)))
        seed_runs[int(seed)] = run
        all_metrics.append(_metrics_with_seed(run["metrics"], int(seed)))
        if "policy_diagnostics" in run:
            all_policy_diagnostics.append(_metrics_with_seed(run["policy_diagnostics"], int(seed)))

    all_metrics_frame = pd.concat(all_metrics, ignore_index=True)
    summary_metrics = _aggregate_metrics_by_model(all_metrics_frame)
    standard_dt_seed_metrics = _standard_dt_seed_summary(all_metrics_frame)
    all_policy_diagnostics_frame = (
        pd.concat(all_policy_diagnostics, ignore_index=True)
        if all_policy_diagnostics
        else pd.DataFrame()
    )
    summary_policy_diagnostics = _aggregate_policy_diagnostics_by_model(all_policy_diagnostics_frame)
    best_seed = int(
        standard_dt_seed_metrics.sort_values(
            ["sharpe", "annualized_return"],
            ascending=[False, False],
        ).iloc[0]["seed"]
    )

    study = {
        "config": deepcopy(config),
        "seed_runs": seed_runs,
        "all_metrics": all_metrics_frame,
        "summary_metrics": summary_metrics,
        "standard_dt_seed_metrics": standard_dt_seed_metrics,
        "all_policy_diagnostics": all_policy_diagnostics_frame,
        "summary_policy_diagnostics": summary_policy_diagnostics,
        "best_seed": best_seed,
        "best_run": seed_runs[best_seed],
        "output_dir": None,
    }

    if study_config.get("save_outputs", True):
        study["output_dir"] = _save_study_outputs(study, config)

    return study


def run_lambda_dt_study(config: dict[str, Any]) -> dict[str, Any]:
    study_config = config.get("study", {})
    seeds = study_config.get("seeds", [int(config["seed"])])
    seed_runs: dict[int, dict[str, Any]] = {}
    all_metrics = []
    all_policy_diagnostics = []

    for seed in seeds:
        run = run_lambda_dt_experiment(_config_for_seed(config, int(seed)))
        seed_runs[int(seed)] = run
        all_metrics.append(_metrics_with_seed(run["metrics"], int(seed)))
        if "policy_diagnostics" in run:
            all_policy_diagnostics.append(_metrics_with_seed(run["policy_diagnostics"], int(seed)))

    all_metrics_frame = pd.concat(all_metrics, ignore_index=True)
    summary_metrics = _aggregate_metrics_by_model(all_metrics_frame)
    lambda_dt_seed_metrics = _lambda_dt_seed_summary(all_metrics_frame)
    all_policy_diagnostics_frame = (
        pd.concat(all_policy_diagnostics, ignore_index=True)
        if all_policy_diagnostics
        else pd.DataFrame()
    )
    summary_policy_diagnostics = _aggregate_policy_diagnostics_by_model(all_policy_diagnostics_frame)
    best_seed = _best_lambda_seed(lambda_dt_seed_metrics)

    study = {
        "config": deepcopy(config),
        "seed_runs": seed_runs,
        "all_metrics": all_metrics_frame,
        "summary_metrics": summary_metrics,
        "lambda_dt_seed_metrics": lambda_dt_seed_metrics,
        "all_policy_diagnostics": all_policy_diagnostics_frame,
        "summary_policy_diagnostics": summary_policy_diagnostics,
        "best_seed": best_seed,
        "best_run": seed_runs[best_seed],
        "output_dir": None,
    }

    if study_config.get("save_outputs", True):
        study["output_dir"] = _save_lambda_study_outputs(study, config)

    return study


def run_standard_dt_ablation_suite(config: dict[str, Any]) -> pd.DataFrame:
    ablation_config = config.get("ablation", {})
    dropout_values = [float(value) for value in ablation_config.get("dropout_values", [config["model"]["dropout"]])]
    batch_size = int(ablation_config.get("batch_size", config["train"]["batch_size"]))
    seeds = [
        int(seed)
        for seed in ablation_config.get("seeds", config.get("study", {}).get("seeds", [config["seed"]]))
    ]
    output_dir = ablation_config.get("output_dir", "data/outputs/standard_dt_ablations")

    rows: list[dict[str, Any]] = []
    for dropout in dropout_values:
        trial_config = deepcopy(config)
        trial_config["model"]["dropout"] = float(dropout)
        trial_config["train"]["batch_size"] = batch_size
        trial_config["study"]["seeds"] = seeds
        trial_config["study"]["save_outputs"] = bool(ablation_config.get("save_outputs", True))
        trial_config["study"]["save_checkpoints"] = bool(ablation_config.get("save_checkpoints", False))
        trial_config["study"]["output_dir"] = output_dir
        trial_config["study"]["run_name"] = f"dropout_{dropout:.2f}_batch_{batch_size}".replace(".", "p")

        study = run_standard_dt_study(trial_config)
        standard_metrics = study["standard_dt_seed_metrics"].copy()
        best_history = training_history_frame(study["best_run"]["history"])
        valid_history = best_history.dropna(subset=["val_loss"])
        if valid_history.empty:
            best_val_epoch = None
            best_val_loss = float("nan")
        else:
            best_validation_row = valid_history.loc[valid_history["val_loss"].idxmin()]
            best_val_epoch = int(best_validation_row["epoch"])
            best_val_loss = float(best_validation_row["val_loss"])
        policy = study.get("summary_policy_diagnostics", pd.DataFrame())
        standard_policy = policy[policy["model_name"] == "standard_dt"] if not policy.empty else pd.DataFrame()

        row = {
            "dropout": float(dropout),
            "batch_size": batch_size,
            "seeds": ",".join(str(seed) for seed in seeds),
            "best_seed": int(study["best_seed"]),
            "best_val_epoch": best_val_epoch,
            "best_val_loss": best_val_loss,
            "output_dir": str(study.get("output_dir")),
            "total_return_mean": float(standard_metrics["total_return"].mean()),
            "annualized_return_mean": float(standard_metrics["annualized_return"].mean()),
            "annualized_volatility_mean": float(standard_metrics["annualized_volatility"].mean()),
            "sharpe_mean": float(standard_metrics["sharpe"].mean()),
            "sortino_mean": float(standard_metrics["sortino"].mean()),
            "max_drawdown_mean": float(standard_metrics["max_drawdown"].mean()),
        }
        if not standard_policy.empty:
            policy_row = standard_policy.iloc[0]
            for column in standard_policy.columns:
                if column.endswith("_mean") and column not in row:
                    row[f"policy_{column}"] = float(policy_row[column])
        rows.append(row)

    results = pd.DataFrame(rows).sort_values("dropout").reset_index(drop=True)
    if bool(ablation_config.get("save_outputs", True)):
        output_root = ensure_dir(output_dir)
        results.to_csv(output_root / "ablation_summary.csv", index=False)
    return results

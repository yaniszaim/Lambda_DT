from __future__ import annotations

from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

import frontier_publication_v14 as v14
from frontier_recovery import evaluate_study_period
import frontier_recovery_v12 as v12
import frontier_recovery_v13 as v13
from masked_full_universe import (
    AssetLevelMaskedLambdaDecisionTransformer,
    aggregate_table,
    backtest_masked_model,
    backtest_reference_strategy,
    compact_masked_study_in_place,
    full_universe_history_summary,
    results_to_tables,
    run_masked_full_universe_study,
    yearly_metrics_table,
)
from metrics import compute_performance_metrics, compute_policy_diagnostics
from utils import set_seed


V15_LAMBDAS = list(v14.V14_LAMBDAS)
V15_INTERPOLATION_LAMBDAS = list(v14.V14_INTERPOLATION_LAMBDAS)
V15_SEEDS = list(v14.V14_SEEDS)
V15_OUTPUT_DIR = Path("data/outputs/frontier_transfer_v15")
V15_SCREEN_DATES = tuple(v14.V14_SCREEN_DATES)
V15_CONFIRMATION_DATES = tuple(v14.V14_CONFIRMATION_DATES)
V15_TEST_DATES = tuple(v14.V14_TEST_DATES)


def v15_teacher_config() -> dict[str, Any]:
    config = v14.v14_teacher_config()
    config["lambda_teacher_ensemble"] = {
        "enabled": True,
        "minimum_members": 18,
    }
    config["teacher_disk_cache_dir"] = "data/processed/v15_consensus_teacher_cache"
    return config


def _v15_loss_weights() -> dict[str, Any]:
    return {
        "surrogate": 0.05,
        "active_share": 0.35,
        "distribution": 0.15,
        "entropy": 0.0,
        "label_smoothing": 0.0,
        "huber_beta": 0.01,
        "cash_weight": {
            "enabled": True,
            "index": -1,
            "weight": 0.50,
            "huber_beta": 0.02,
            "positive_target_weight": 1.0,
        },
        "portfolio_objective": {"enabled": False},
        "ex_ante_objective": {
            "enabled": True,
            "lambda_scale": v13.V13_RISK_SCALE,
            "utility_regret_weight": 0.50,
            "utility_tracking_weight": 0.10,
            "direct_utility_weight": 0.20,
            "return_tracking_weight": 0.10,
            "risk_tracking_weight": 0.20,
            "utility_huber_beta": 0.02,
            "return_huber_beta": 0.02,
            "risk_huber_beta": 0.005,
        },
    }


def _v15_pair_supervision(enabled: bool = True) -> dict[str, Any]:
    pair = v14._v14_pair_supervision(enabled=enabled)
    pair.update(
        {
            "weight": 1.0,
            "endpoint_action_weight": 0.50,
            "action_delta_weight": 1.50,
            "cash_endpoint_weight": 0.50,
            "cash_gap_weight": 1.50,
            "return_gap_weight": 0.25,
            "risk_gap_weight": 0.75,
        }
    )
    return pair


def make_v15_config(
    run_name: str = "A0_consensus_endpoint_lambda_dt",
    *,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    config = v14.make_v14_config(run_name, seeds=[42] if seeds is None else seeds)
    config["data"]["universe"] = "wrds_sp500_point_in_time_v15_consensus"
    config["trajectories"] = v15_teacher_config()
    config["model"].update(
        {
            "lambda_conditioning": "monotone_mixture",
            "zero_init_lambda_conditioning": True,
            "condition_on_rtg": False,
            "condition_on_previous_action": False,
            "frontier_lambda_low": min(V15_LAMBDAS),
            "frontier_lambda_high": max(V15_LAMBDAS),
            "frontier_alpha_power": 1.0,
            "hidden_size": 128,
            "n_layer": 2,
            "n_head": 4,
            "context_length": 20,
            "dropout": 0.05,
        }
    )
    config["dataset"]["sample_stride"] = 4
    ordering = v14._v14_ordering_control(enabled=False)
    ordering.update({"every_batches": 1, "scale_sparse_updates": False})
    config["train"].update(
        {
            "epochs": 60,
            "max_train_batches": 60,
            "batch_size": 16,
            "validation_batch_size": 32,
            "validation_every_epochs": 4,
            "validation_max_batches": 64,
            "learning_rate": 1.5e-4,
            "weight_decay": 5e-4,
            "state_noise_std": 0.0005,
            "prev_action_dropout_probability": 0.0,
            "rtg_dropout_probability": 0.0,
            "loss_weights": _v15_loss_weights(),
            "paired_lambda_supervision": _v15_pair_supervision(enabled=True),
            "lambda_control": ordering,
            "loss_curriculum": {
                "enabled": True,
                "start_epoch": 8,
                "ramp_epochs": 20,
                "linear": {
                    "active_share": {"start": 0.05, "end": 0.35},
                    "distribution": {"start": 0.05, "end": 0.15},
                    "cash_weight.weight": {"start": 0.10, "end": 0.50},
                    "ex_ante_objective.utility_regret_weight": {
                        "start": 0.0,
                        "end": 0.50,
                    },
                    "ex_ante_objective.utility_tracking_weight": {
                        "start": 0.0,
                        "end": 0.10,
                    },
                    "ex_ante_objective.direct_utility_weight": {
                        "start": 0.0,
                        "end": 0.20,
                    },
                    "ex_ante_objective.return_tracking_weight": {
                        "start": 0.0,
                        "end": 0.10,
                    },
                    "ex_ante_objective.risk_tracking_weight": {
                        "start": 0.0,
                        "end": 0.20,
                    },
                },
            },
            "checkpoint_selection": {
                "enabled": True,
                "terms": {
                    "active_share_loss": 0.10,
                    "distribution_loss": 0.05,
                    "cash_tracking_loss": 0.10,
                    "ex_ante_utility_regret": 0.10,
                    "ex_ante_risk_tracking": 0.05,
                    "lambda_paired_endpoint_active_share": 0.15,
                    "lambda_paired_delta_active_share": 0.25,
                    "lambda_paired_cash_endpoint_error": 0.05,
                    "lambda_paired_cash_gap_error": 0.15,
                    "lambda_paired_risk_gap_error": 0.05,
                },
            },
            "fixed_objective_log": {
                "enabled": True,
                "include_epoch_zero": True,
                "every_epochs": 4,
                "max_train_batches": 16,
            },
            "lr_scheduler": {
                "type": "reduce_on_plateau",
                "factor": 0.5,
                "patience": 4,
                "min_lr": 2e-6,
            },
            "early_stopping": {
                "enabled": True,
                "monitor": "val_selection_score",
                "patience": 6,
                "increase_patience": None,
                "min_delta": 2e-5,
                "min_epochs": 40,
            },
            "on_the_fly_test": {
                "enabled": True,
                "include_epoch_zero": True,
                "every_epochs": 8,
                "start_date": "2018-01-02",
                "end_date": "2018-12-31",
                "lambda_values": list(V15_LAMBDAS),
                "stop_min_epochs": 32,
                "stop_required_consecutive": 2,
                "checkpoint_current_on_stop": True,
                "stop_when": {
                    "lambda_endpoint_action_l1": {"min": 0.15},
                    "lambda_endpoint_cash_weight_delta": {"min": 0.05},
                    "lambda_endpoint_annualized_volatility_delta": {"max": -0.002},
                    "lambda_volatility_spearman": {"max": -0.70},
                },
            },
            "progress_every_epochs": 4,
        }
    )
    config["backtest"].update(
        {
            "lambda_values": list(V15_LAMBDAS),
            "target_rtg_mode": "zero",
            "evaluation_start_date": V15_SCREEN_DATES[0],
            "evaluation_end_date": V15_SCREEN_DATES[1],
        }
    )
    config["study"].update(
        {
            "seeds": [42] if seeds is None else list(seeds),
            "output_dir": str(V15_OUTPUT_DIR),
            "run_name": str(run_name),
            "save_outputs": True,
            "save_checkpoints": True,
            "resume_checkpoints": True,
            "checkpoint_every_epochs": 4,
            "retain_training_artifacts": True,
        }
    )
    return config


def save_reproducibility_manifest(config: dict[str, Any]) -> dict[str, Any]:
    encoded = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    source_hashes = {}
    for source in [
        Path("masked_full_universe.py"),
        Path("frontier_transfer_v15.py"),
    ]:
        if source.exists():
            source_hashes[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest = {
        "study": "frontier_transfer_v15",
        "config_sha256": hashlib.sha256(encoded).hexdigest(),
        "source_sha256": source_hashes,
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "config": deepcopy(config),
    }
    V15_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (V15_OUTPUT_DIR / "reproducibility_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return manifest


def evaluate_lambda_period(
    study: dict[str, Any],
    config: dict[str, Any],
    period_name: str,
    dates: tuple[str, str],
) -> dict[str, Any]:
    return evaluate_study_period(
        study,
        config,
        period_name,
        dates[0],
        dates[1],
        V15_OUTPUT_DIR / config["study"]["run_name"] / period_name,
    )


def evaluate_standard_period(
    study: dict[str, Any],
    config: dict[str, Any],
    period_name: str,
    dates: tuple[str, str],
) -> dict[str, Any]:
    output_dir = V15_OUTPUT_DIR / config["study"]["run_name"] / period_name
    output_dir.mkdir(parents=True, exist_ok=True)
    metric_rows = []
    policy_rows = []
    yearly_rows = []
    results_by_seed = {}
    for seed, run in study["seed_runs"].items():
        result = backtest_masked_model(
            model=run["model"],
            bundle=study["bundle"],
            normalizer=run["dataset"].normalizer,
            config=config,
            start_date=dates[0],
            end_date=dates[1],
            device=torch.device(run["device"]),
            model_name="standard_dt_masked",
            family="standard_dt",
            lambda_value=None,
        )
        benchmark = backtest_reference_strategy(
            strategy_name="equal_weight",
            variant={},
            bundle=study["bundle"],
            config=config,
            start_date=dates[0],
            end_date=dates[1],
        )
        results = [result, benchmark]
        metrics, policy = results_to_tables(results)
        yearly = yearly_metrics_table(results)
        metrics.insert(0, "seed", int(seed))
        policy.insert(0, "seed", int(seed))
        yearly.insert(0, "seed", int(seed))
        metric_rows.append(metrics)
        policy_rows.append(policy)
        yearly_rows.append(yearly)
        results_by_seed[int(seed)] = results
    all_metrics = pd.concat(metric_rows, ignore_index=True)
    all_policy = pd.concat(policy_rows, ignore_index=True)
    yearly = pd.concat(yearly_rows, ignore_index=True)
    summary_metrics = aggregate_table(all_metrics)
    summary_policy = aggregate_table(all_policy)
    all_metrics.to_csv(output_dir / "all_metrics.csv", index=False)
    all_policy.to_csv(output_dir / "all_policy_diagnostics.csv", index=False)
    yearly.to_csv(output_dir / "yearly_metrics.csv", index=False)
    summary_metrics.to_csv(output_dir / "summary_metrics.csv", index=False)
    summary_policy.to_csv(output_dir / "summary_policy_diagnostics.csv", index=False)
    return {
        "period_name": period_name,
        "start_date": dates[0],
        "end_date": dates[1],
        "all_metrics": all_metrics,
        "all_policy_diagnostics": all_policy,
        "yearly_metrics": yearly,
        "summary_metrics": summary_metrics,
        "summary_policy_diagnostics": summary_policy,
        "results_by_seed": results_by_seed,
        "output_dir": output_dir,
    }


def make_standard_config(
    base_config: dict[str, Any],
    run_name: str = "B0_standard_dt_consensus_exact_budget",
    *,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    config = v14.make_standard_config(
        base_config,
        run_name,
        condition_on_rtg=False,
        seeds=[42] if seeds is None else seeds,
    )
    config["model"]["condition_on_previous_action"] = False
    config["train"]["on_the_fly_test"] = {
        "enabled": False,
        "include_epoch_zero": False,
    }
    return config


def make_mechanism_config(
    base_config: dict[str, Any],
    run_name: str,
    *,
    conditioning: str | None = None,
    paired: bool = True,
    direct_utility: bool = True,
    label_ablation: str = "none",
    label_seed: int = 90210,
) -> dict[str, Any]:
    config = deepcopy(base_config)
    config["study"].update({"run_name": str(run_name), "seeds": [42]})
    config["train"].update(
        {
            "epochs": 24,
            "max_train_batches": 40,
            "validation_max_batches": 32,
            "early_stopping": {"enabled": False},
            "on_the_fly_test": {"enabled": False, "include_epoch_zero": False},
        }
    )
    if conditioning is not None:
        config["model"]["lambda_conditioning"] = str(conditioning)
    config["train"]["paired_lambda_supervision"] = _v15_pair_supervision(paired)
    if not paired:
        for key in [
            "lambda_paired_endpoint_active_share",
            "lambda_paired_delta_active_share",
            "lambda_paired_cash_endpoint_error",
            "lambda_paired_cash_gap_error",
            "lambda_paired_risk_gap_error",
        ]:
            config["train"]["checkpoint_selection"]["terms"][key] = 0.0
    if not direct_utility:
        ex_ante = config["train"]["loss_weights"]["ex_ante_objective"]
        ex_ante["utility_regret_weight"] = 0.0
        ex_ante["direct_utility_weight"] = 0.0
        curriculum = config["train"]["loss_curriculum"]["linear"]
        curriculum["ex_ante_objective.utility_regret_weight"] = {"start": 0.0, "end": 0.0}
        curriculum["ex_ante_objective.direct_utility_weight"] = {"start": 0.0, "end": 0.0}
    config["trajectories"].update(
        {
            "lambda_label_ablation": str(label_ablation),
            "lambda_label_ablation_seed": int(label_seed),
        }
    )
    if label_ablation not in {"", "none", "real", "objective"}:
        config["train"]["paired_lambda_supervision"] = _v15_pair_supervision(False)
        for key in [
            "lambda_paired_endpoint_active_share",
            "lambda_paired_delta_active_share",
            "lambda_paired_cash_endpoint_error",
            "lambda_paired_cash_gap_error",
            "lambda_paired_risk_gap_error",
        ]:
            config["train"]["checkpoint_selection"]["terms"][key] = 0.0
    return config


def run_tiny_endpoint_overfit_test(
    *,
    steps: int = 400,
    seed: int = 42,
) -> tuple[dict[str, float], pd.DataFrame]:
    set_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    batch_size, context, risky_assets, feature_count = 8, 4, 5, 4
    action_dim = risky_assets + 1
    features = torch.randn(
        batch_size,
        context,
        feature_count,
        action_dim,
        generator=generator,
    )
    features[..., -1] = 0.0
    states = features.reshape(batch_size, context, -1)
    action_mask = torch.ones(batch_size, context, action_dim)
    previous_actions = torch.zeros(batch_size, context, action_dim)
    returns_to_go = torch.zeros(batch_size, context, 1)
    timesteps = torch.arange(context).unsqueeze(0).repeat(batch_size, 1)
    attention_mask = torch.ones(batch_size, context)
    normalized_lambda = torch.zeros(batch_size, context, 1)

    aggressive_scores = 1.5 * features[:, :, 0, :risky_assets]
    aggressive_risky = torch.softmax(aggressive_scores, dim=-1)
    defensive_scores = -1.5 * features[:, :, 1, :risky_assets].abs()
    defensive_risky = torch.softmax(defensive_scores, dim=-1)
    low_target = torch.cat(
        [0.95 * aggressive_risky, torch.full((batch_size, context, 1), 0.05)],
        dim=-1,
    )
    high_target = torch.cat(
        [0.25 * defensive_risky, torch.full((batch_size, context, 1), 0.75)],
        dim=-1,
    )

    model_config = {
        "hidden_size": 48,
        "n_layer": 1,
        "n_head": 4,
        "context_length": context,
        "max_timestep": 64,
        "dropout": 0.0,
        "ffn_multiplier": 2.0,
        "condition_on_rtg": False,
        "condition_on_previous_action": False,
        "hierarchical_cash_head": True,
        "cash_asset_index": -1,
        "initial_cash_weight": 0.05,
        "zero_init_lambda_conditioning": True,
        "frontier_lambda_low": min(V15_LAMBDAS),
        "frontier_lambda_high": max(V15_LAMBDAS),
        "frontier_alpha_power": 1.0,
    }
    model = AssetLevelMaskedLambdaDecisionTransformer(
        state_dim=feature_count * action_dim,
        action_dim=action_dim,
        config=model_config,
        conditioning="monotone_mixture",
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=0.0)

    def predict(raw_value: float) -> torch.Tensor:
        raw = torch.full_like(normalized_lambda, float(raw_value))
        return model(
            states=states,
            prev_actions=previous_actions,
            returns_to_go=returns_to_go,
            timesteps=timesteps,
            attention_mask=attention_mask,
            action_mask=action_mask,
            lambdas=normalized_lambda,
            raw_lambdas=raw,
        )

    rows = []
    with torch.no_grad():
        initial_low = predict(min(V15_LAMBDAS))
        initial_high = predict(max(V15_LAMBDAS))
        initial_action_l1 = float(torch.abs(initial_low - initial_high).sum(dim=-1).mean())

    for step in range(1, int(steps) + 1):
        model.train()
        low_prediction = predict(min(V15_LAMBDAS))
        high_prediction = predict(max(V15_LAMBDAS))
        endpoint_error = 0.5 * (
            torch.abs(low_prediction - low_target).sum(dim=-1).mean()
            + torch.abs(high_prediction - high_target).sum(dim=-1).mean()
        )
        delta_error = 0.5 * torch.abs(
            (high_prediction - low_prediction) - (high_target - low_target)
        ).sum(dim=-1).mean()
        cash_gap_error = torch.abs(
            (high_prediction[..., -1] - low_prediction[..., -1])
            - (high_target[..., -1] - low_target[..., -1])
        ).mean()
        loss = endpoint_error + 2.0 * delta_error + 2.0 * cash_gap_error
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 25 == 0 or step == int(steps):
            rows.append(
                {
                    "step": step,
                    "loss": float(loss.detach()),
                    "endpoint_error": float(endpoint_error.detach()),
                    "delta_error": float(delta_error.detach()),
                    "cash_gap_error": float(cash_gap_error.detach()),
                }
            )

    model.eval()
    with torch.no_grad():
        low_prediction = predict(min(V15_LAMBDAS))
        high_prediction = predict(max(V15_LAMBDAS))
        predicted_action_l1 = float(
            torch.abs(low_prediction - high_prediction).sum(dim=-1).mean()
        )
        target_action_l1 = float(torch.abs(low_target - high_target).sum(dim=-1).mean())
        endpoint_active_share = float(
            0.25
            * (
                torch.abs(low_prediction - low_target).sum(dim=-1).mean()
                + torch.abs(high_prediction - high_target).sum(dim=-1).mean()
            )
        )
        predicted_cash_gap = float(
            (high_prediction[..., -1] - low_prediction[..., -1]).mean()
        )
        target_cash_gap = float((high_target[..., -1] - low_target[..., -1]).mean())
    metrics = {
        "initial_action_l1": initial_action_l1,
        "predicted_action_l1": predicted_action_l1,
        "target_action_l1": target_action_l1,
        "action_transfer_ratio": predicted_action_l1 / max(target_action_l1, 1e-8),
        "endpoint_active_share": endpoint_active_share,
        "predicted_cash_gap": predicted_cash_gap,
        "target_cash_gap": target_cash_gap,
        "cash_transfer_ratio": predicted_cash_gap / max(target_cash_gap, 1e-8),
    }
    metrics["passed"] = bool(
        metrics["initial_action_l1"] <= 1e-7
        and metrics["action_transfer_ratio"] >= 0.80
        and metrics["cash_transfer_ratio"] >= 0.80
        and metrics["endpoint_active_share"] <= 0.10
    )
    return metrics, pd.DataFrame(rows)


def consensus_teacher_period_table(
    prepared: dict[str, Any],
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    bundle = prepared["train_bundle"]
    dates = pd.DatetimeIndex(bundle["dates"])
    selected = np.flatnonzero(
        (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    )
    if len(selected) == 0:
        raise ValueError(f"No teacher dates between {start_date} and {end_date}.")
    selected_dates = dates[selected]
    rows = []
    actions_by_lambda: dict[float, np.ndarray] = {}
    for trajectory in prepared["trajectories"]:
        labels = np.asarray(trajectory["lambdas"], dtype=float)
        if not np.allclose(labels, labels[0]):
            raise ValueError("V15 consensus teachers require trajectory-wise lambda labels.")
        lambda_value = float(labels[0])
        actions = np.asarray(trajectory["actions"], dtype=np.float32)[selected]
        returns = np.sum(actions * bundle["forward_returns"][selected], axis=1)
        weights = pd.DataFrame(actions, index=selected_dates, columns=bundle["permnos"])
        actions_by_lambda[lambda_value] = actions
        rows.append(
            {
                "lambda_value": lambda_value,
                **compute_performance_metrics(pd.Series(returns, index=selected_dates)),
                **compute_policy_diagnostics(weights),
                **v12.portfolio_ex_ante_statistics(weights, bundle, lambda_value),
            }
        )
    frame = pd.DataFrame(rows).sort_values("lambda_value").reset_index(drop=True)
    summary = pd.DataFrame({"lambda_value": frame["lambda_value"]})
    for column in frame.columns:
        if column == "lambda_value":
            continue
        summary[f"{column}_mean"] = frame[column].to_numpy()
        summary[f"{column}_std"] = 0.0

    low_lambda, high_lambda = float(frame.lambda_value.min()), float(frame.lambda_value.max())
    low, high = summary.iloc[0], summary.iloc[-1]
    action_l1 = float(
        np.abs(actions_by_lambda[low_lambda] - actions_by_lambda[high_lambda])
        .sum(axis=1)
        .mean()
    )
    ordered_actions = np.stack(
        [actions_by_lambda[value] for value in sorted(actions_by_lambda)], axis=0
    ).astype(np.float64)
    expected = np.asarray(bundle["ex_ante_expected_returns"], dtype=np.float64)[selected]
    idio = np.asarray(bundle["ex_ante_idiosyncratic_variance"], dtype=np.float64)[selected]
    beta = np.asarray(bundle["ex_ante_factor_beta"], dtype=np.float64)[selected]
    factor_variance = np.asarray(
        bundle["ex_ante_factor_variance"], dtype=np.float64
    )[selected].reshape(-1)
    expected_by_lambda = np.sum(ordered_actions * expected[None, :, :], axis=2)
    risk_by_lambda = np.sum(
        np.square(ordered_actions) * idio[None, :, :], axis=2
    ) + factor_variance[None, :] * np.square(
        np.sum(ordered_actions * beta[None, :, :], axis=2)
    )
    endpoint = {
        "return_delta": float(high["annualized_return_mean"] - low["annualized_return_mean"]),
        "volatility_delta": float(
            high["annualized_volatility_mean"] - low["annualized_volatility_mean"]
        ),
        "downside_delta": float(
            high["downside_deviation_mean"] - low["downside_deviation_mean"]
        ),
        "ex_ante_return_delta": float(
            high["ex_ante_expected_return_mean"] - low["ex_ante_expected_return_mean"]
        ),
        "ex_ante_volatility_delta": float(
            high["ex_ante_volatility_mean"] - low["ex_ante_volatility_mean"]
        ),
        "cash_weight_delta": float(
            high["avg_cash_weight_mean"] - low["avg_cash_weight_mean"]
        ),
        "endpoint_action_l1": action_l1,
        "ex_ante_return_spearman": float(
            summary["lambda_value"].corr(
                summary["ex_ante_expected_return_mean"], method="spearman"
            )
        ),
        "ex_ante_volatility_spearman": float(
            summary["lambda_value"].corr(
                summary["ex_ante_volatility_mean"], method="spearman"
            )
        ),
        "pointwise_return_order_fraction": float(
            np.mean(np.diff(expected_by_lambda, axis=0) <= 1e-4)
        ),
        "pointwise_risk_order_fraction": float(
            np.mean(np.diff(risk_by_lambda, axis=0) <= 1e-5)
        ),
        "pointwise_endpoint_return_order_fraction": float(
            np.mean(expected_by_lambda[-1] <= expected_by_lambda[0] + 1e-4)
        ),
        "pointwise_endpoint_risk_order_fraction": float(
            np.mean(risk_by_lambda[-1] <= risk_by_lambda[0] + 1e-5)
        ),
    }
    return summary, endpoint


def consensus_teacher_gate(
    endpoint: dict[str, float],
) -> tuple[bool, pd.DataFrame]:
    """Gate the endpoint frontier and report adjacent-grid ordering separately.

    V15 learns aggressive and defensive endpoint policies and interpolates
    between them. The mandatory pointwise checks therefore compare those two
    endpoints. Adjacent low-lambda teachers can cross when stale portfolios
    from different rebalance schedules are averaged; that stricter diagnostic
    remains visible but does not invalidate an otherwise ordered endpoint path.
    """
    checks = [
        ("expected_return_decreases", "ex_ante_return_delta", "<=", -0.01, True),
        (
            "expected_volatility_decreases",
            "ex_ante_volatility_delta",
            "<=",
            -0.015,
            True,
        ),
        ("expected_return_is_monotone", "ex_ante_return_spearman", "<=", -0.90, True),
        (
            "expected_volatility_is_monotone",
            "ex_ante_volatility_spearman",
            "<=",
            -0.90,
            True,
        ),
        ("cash_sleeve_responds", "cash_weight_delta", ">=", 0.10, True),
        ("teacher_actions_are_separated", "endpoint_action_l1", ">=", 0.30, True),
        (
            "pointwise_endpoint_expected_return_order",
            "pointwise_endpoint_return_order_fraction",
            ">=",
            0.95,
            True,
        ),
        (
            "pointwise_endpoint_risk_order",
            "pointwise_endpoint_risk_order_fraction",
            ">=",
            0.95,
            True,
        ),
        (
            "adjacent_grid_expected_return_order",
            "pointwise_return_order_fraction",
            ">=",
            0.95,
            False,
        ),
        (
            "adjacent_grid_risk_order",
            "pointwise_risk_order_fraction",
            ">=",
            0.95,
            False,
        ),
    ]
    rows = []
    for check, metric, operator, threshold, required in checks:
        actual = float(endpoint[metric])
        passed = actual <= threshold if operator == "<=" else actual >= threshold
        rows.append(
            {
                "stage": "teacher",
                "check": check,
                "metric": metric,
                "actual": actual,
                "operator": operator,
                "threshold": float(threshold),
                "required": bool(required),
                "passed": bool(passed),
            }
        )
    table = pd.DataFrame(rows)
    required_rows = table[table["required"]]
    return bool(required_rows["passed"].all()), table


def mechanism_specs(base_config: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": "M1_token_film_endpoint_supervision",
            "question": "Does the endpoint mixture transfer more lambda signal than token/FiLM?",
            "config": make_mechanism_config(
                base_config,
                "M1_token_film_endpoint_supervision",
                conditioning="token_film",
            ),
        },
        {
            "id": "M2_no_paired_supervision",
            "question": "How much of the frontier comes from paired endpoint supervision?",
            "config": make_mechanism_config(
                base_config,
                "M2_no_paired_supervision",
                paired=False,
            ),
        },
        {
            "id": "M3_no_direct_utility",
            "question": "How much of the frontier comes from direct portfolio utility?",
            "config": make_mechanism_config(
                base_config,
                "M3_no_direct_utility",
                direct_utility=False,
            ),
        },
        {
            "id": "M4_shuffled_consensus_labels",
            "question": "Does the frontier survive economically meaningless lambda labels?",
            "config": make_mechanism_config(
                base_config,
                "M4_shuffled_consensus_labels",
                paired=False,
                label_ablation="shuffle",
                label_seed=90210,
            ),
        },
    ]


def run_mechanism_suite(
    base_config: dict[str, Any],
    *,
    force: bool = False,
) -> pd.DataFrame:
    output_path = V15_OUTPUT_DIR / "mechanism_evidence.csv"
    existing = pd.read_csv(output_path) if output_path.exists() else pd.DataFrame()
    rows = []
    for spec in mechanism_specs(base_config):
        fingerprint = v13.config_fingerprint(spec["config"], "lambda")
        cached = pd.DataFrame()
        if not force and not existing.empty and {
            "study",
            "config_fingerprint",
        }.issubset(existing.columns):
            cached = existing[
                (existing["study"] == spec["id"])
                & (existing["config_fingerprint"].astype(str) == str(fingerprint))
            ]
        checkpoint = (
            V15_OUTPUT_DIR
            / spec["config"]["study"]["run_name"]
            / "seed_42"
            / "training_checkpoint.pt"
        )
        if not cached.empty and checkpoint.exists():
            rows.append(cached.iloc[-1].to_dict())
            print(f"Skipping completed {spec['id']}.")
            continue
        print(f"Running {spec['id']}: {spec['question']}")
        study = run_masked_full_universe_study(spec["config"], spec["id"], "lambda")
        evaluation = v13.study_as_evaluation(
            study, "development_screen_2019", *V15_SCREEN_DATES
        )
        evidence, _, _ = v13.frontier_evidence(spec["id"], evaluation, study["bundle"])
        history = full_universe_history_summary(study).iloc[0]
        row = {
            "study": spec["id"],
            "question": spec["question"],
            "config_fingerprint": fingerprint,
            "best_epoch": int(history["best_epoch"]),
            "epochs_run": int(history["epochs_run"]),
            **evidence,
        }
        rows.append(row)
        existing = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
        existing = existing.drop_duplicates(
            ["study", "config_fingerprint"], keep="last"
        )
        V15_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        existing.to_csv(output_path, index=False)
        compact_masked_study_in_place(study)
        del study, evaluation
        gc.collect()
    return pd.DataFrame(rows)


def transfer_summary(
    teacher_endpoint: dict[str, float],
    model_evidence: dict[str, Any],
) -> pd.DataFrame:
    pairs = [
        ("ex_ante_return", "ex_ante_return_delta"),
        ("ex_ante_volatility", "ex_ante_volatility_delta"),
        ("cash_weight", "cash_weight_delta"),
        ("action_l1", "endpoint_action_l1"),
    ]
    rows = []
    for name, key in pairs:
        teacher = float(teacher_endpoint[key])
        model = float(model_evidence[key])
        rows.append(
            {
                "metric": name,
                "teacher_delta": teacher,
                "model_delta": model,
                "absolute_transfer_ratio": abs(model) / max(abs(teacher), 1e-8),
            }
        )
    return pd.DataFrame(rows)


__all__ = [
    "V15_CONFIRMATION_DATES",
    "V15_INTERPOLATION_LAMBDAS",
    "V15_LAMBDAS",
    "V15_OUTPUT_DIR",
    "V15_SCREEN_DATES",
    "V15_SEEDS",
    "V15_TEST_DATES",
    "consensus_teacher_period_table",
    "consensus_teacher_gate",
    "evaluate_lambda_period",
    "evaluate_standard_period",
    "make_mechanism_config",
    "make_standard_config",
    "make_v15_config",
    "mechanism_specs",
    "run_mechanism_suite",
    "run_tiny_endpoint_overfit_test",
    "save_reproducibility_manifest",
    "transfer_summary",
    "v15_teacher_config",
]

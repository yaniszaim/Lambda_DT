from __future__ import annotations

from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import frontier_recovery_v13 as v13
from frontier_recovery import evaluate_study_period
from masked_full_universe import (
    AssetLevelMaskedLambdaDecisionTransformer,
    _predict,
    aggregate_table,
    backtest_masked_lambda_grid,
    backtest_masked_model,
    backtest_reference_strategy,
    compact_masked_study_in_place,
    full_universe_history_summary,
    lambda_monotonicity,
    prepare_masked_full_universe_data,
    results_to_tables,
    run_masked_full_universe_study,
    strategy_variant_catalog_summary,
    yearly_metrics_table,
)
from utils import resolve_device, set_seed


V14_LAMBDAS = list(v13.V13_LAMBDAS)
V14_INTERPOLATION_LAMBDAS = list(v13.V13_INTERPOLATION_LAMBDAS)
V14_SEEDS = [42, 84, 126]
V14_SHUFFLE_SEEDS = [90210, 31415, 27182]
V14_OUTPUT_DIR = Path("data/outputs/publication_frontier_v14")
V14_SCREEN_DATES = tuple(v13.V13_SCREEN_DATES)
V14_CONFIRMATION_DATES = tuple(v13.V13_CONFIRMATION_DATES)
V14_TEST_DATES = tuple(v13.V13_TEST_DATES)


def _teacher_base_variants() -> list[dict[str, Any]]:
    """A broader but still coherent set of constrained utility teachers."""
    return [
        {"max_equity_weight": 0.02, "cash_cap": 0.95, "rebalance": 21},
        {"max_equity_weight": 0.03, "cash_cap": 0.95, "rebalance": 21},
        {"max_equity_weight": 0.05, "cash_cap": 0.95, "rebalance": 21},
        {"max_equity_weight": 0.08, "cash_cap": 0.95, "rebalance": 21},
        {"max_equity_weight": 0.12, "cash_cap": 0.95, "rebalance": 21},
        {"max_equity_weight": 0.03, "cash_cap": 0.75, "rebalance": 21},
        {"max_equity_weight": 0.05, "cash_cap": 0.75, "rebalance": 21},
        {"max_equity_weight": 0.08, "cash_cap": 0.75, "rebalance": 21},
        {"max_equity_weight": 0.12, "cash_cap": 0.75, "rebalance": 21},
        {"max_equity_weight": 0.05, "cash_cap": 0.50, "rebalance": 21},
        {"max_equity_weight": 0.08, "cash_cap": 0.50, "rebalance": 21},
        {"max_equity_weight": 0.12, "cash_cap": 0.50, "rebalance": 21},
        {"max_equity_weight": 0.03, "cash_cap": 0.95, "rebalance": 10},
        {"max_equity_weight": 0.08, "cash_cap": 0.95, "rebalance": 10},
        {"max_equity_weight": 0.12, "cash_cap": 0.95, "rebalance": 10},
        {"max_equity_weight": 0.03, "cash_cap": 0.95, "rebalance": 42},
        {"max_equity_weight": 0.08, "cash_cap": 0.95, "rebalance": 42},
        {"max_equity_weight": 0.12, "cash_cap": 0.95, "rebalance": 42},
    ]


def v14_teacher_config() -> dict[str, Any]:
    config = v13.v13_teacher_config()
    config.update(
        {
            "factor_utility_base_variants": _teacher_base_variants(),
            "factor_utility_optimizer_iterations": 60,
            "teacher_disk_cache_enabled": True,
            "teacher_disk_cache_dir": "data/processed/v14_teacher_action_cache",
        }
    )
    return config


def _v14_final_loss() -> dict[str, Any]:
    return {
        "surrogate": 0.05,
        "active_share": 0.55,
        "distribution": 0.30,
        "entropy": 0.0,
        "label_smoothing": 0.0,
        "huber_beta": 0.01,
        "cash_weight": {
            "enabled": True,
            "index": -1,
            "weight": 0.35,
            "huber_beta": 0.03,
            "positive_target_weight": 0.0,
        },
        "portfolio_objective": {"enabled": False},
        "ex_ante_objective": {
            "enabled": True,
            "lambda_scale": v13.V13_RISK_SCALE,
            "utility_regret_weight": 0.0,
            "utility_tracking_weight": 0.15,
            "return_tracking_weight": 0.15,
            "risk_tracking_weight": 0.20,
            "utility_huber_beta": 0.02,
            "return_huber_beta": 0.02,
            "risk_huber_beta": 0.005,
        },
    }


def _v14_pair_supervision(enabled: bool = True) -> dict[str, Any]:
    return {
        "enabled": bool(enabled),
        "low_lambda": min(V14_LAMBDAS),
        "high_lambda": max(V14_LAMBDAS),
        "require_complete": True,
        "neutralize_previous_action": True,
        "neutralize_rtg": True,
        "weight": 0.30,
        "endpoint_action_weight": 0.45,
        "action_delta_weight": 0.35,
        "cash_endpoint_weight": 0.50,
        "cash_gap_weight": 0.35,
        "return_gap_weight": 0.15,
        "risk_gap_weight": 0.30,
        "cash_huber_beta": 0.02,
        "return_huber_beta": 0.01,
        "risk_huber_beta": 0.002,
    }


def _v14_ordering_control(enabled: bool = True) -> dict[str, Any]:
    control = v13._v13_control(enabled=enabled)
    control.update(
        {
            "pair_sampling": "endpoints",
            "every_batches": 4,
            "weight": 0.04,
            "risk_reduction_fraction": 0.05,
            "min_action_l1": 0.0,
            "min_cash_increase": 0.0,
            "return_order_weight": 0.20,
            "separation_weight": 0.0,
            "cash_order_weight": 0.0,
        }
    )
    return control


def make_v14_config(
    run_name: str = "A0_paired_utility_lambda_dt",
    *,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    config = v13.make_v13_config(run_name, seeds=[42] if seeds is None else seeds)
    config["data"]["universe"] = "wrds_sp500_point_in_time_v14"
    config["trajectories"] = v14_teacher_config()
    config["model"].update(
        {
            "hidden_size": 128,
            "n_layer": 2,
            "n_head": 4,
            "context_length": 20,
            "dropout": 0.08,
            "lambda_conditioning": "token_film",
            "zero_init_lambda_conditioning": True,
        }
    )
    config["dataset"]["sample_stride"] = 10
    config["train"].update(
        {
            "epochs": 80,
            "max_train_batches": 100,
            "batch_size": 16,
            "validation_batch_size": 32,
            "validation_every_epochs": 4,
            "validation_max_batches": 64,
            "learning_rate": 8e-5,
            "weight_decay": 1e-3,
            "state_noise_std": 0.001,
            "prev_action_dropout_probability": 0.65,
            "rtg_dropout_probability": 0.35,
            "progress_every_epochs": 4,
            "loss_weights": _v14_final_loss(),
            "paired_lambda_supervision": _v14_pair_supervision(enabled=True),
            "lambda_control": _v14_ordering_control(enabled=True),
            "loss_curriculum": {
                "enabled": True,
                "start_epoch": 12,
                "ramp_epochs": 28,
                "linear": {
                    "active_share": {"start": 0.70, "end": 0.55},
                    "distribution": {"start": 0.35, "end": 0.30},
                    "cash_weight.weight": {"start": 0.60, "end": 0.35},
                    "ex_ante_objective.utility_tracking_weight": {
                        "start": 0.0,
                        "end": 0.15,
                    },
                    "ex_ante_objective.return_tracking_weight": {
                        "start": 0.0,
                        "end": 0.15,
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
                    "active_share_loss": 0.30,
                    "distribution_loss": 0.15,
                    "cash_tracking_loss": 0.20,
                    "ex_ante_utility_tracking": 0.10,
                    "ex_ante_return_tracking": 0.05,
                    "ex_ante_risk_tracking": 0.05,
                    "lambda_paired_endpoint_active_share": 0.10,
                    "lambda_paired_cash_endpoint_error": 0.05,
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
                "min_lr": 1e-6,
            },
            "early_stopping": {
                "enabled": True,
                "monitor": "val_selection_score",
                "patience": 6,
                "increase_patience": None,
                "min_delta": 5e-5,
                "min_epochs": 48,
            },
            "on_the_fly_test": {"enabled": False, "include_epoch_zero": False},
        }
    )
    config["backtest"].update(
        {
            "lambda_values": list(V14_LAMBDAS),
            "batch_lambda_grid": True,
            "save_all_lambda_weights": False,
            "evaluation_start_date": V14_SCREEN_DATES[0],
            "evaluation_end_date": V14_SCREEN_DATES[1],
        }
    )
    config["study"].update(
        {
            "seeds": [42] if seeds is None else list(seeds),
            "output_dir": str(V14_OUTPUT_DIR),
            "run_name": str(run_name),
            "save_outputs": True,
            "save_checkpoints": True,
            "resume_checkpoints": True,
            "checkpoint_every_epochs": 4,
            "retain_training_artifacts": True,
        }
    )
    return config


def make_standard_config(
    base_config: dict[str, Any],
    run_name: str = "B0_standard_dt_exact_budget",
    *,
    condition_on_rtg: bool = True,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    config = deepcopy(base_config)
    config["study"]["run_name"] = str(run_name)
    config["study"]["seeds"] = [42] if seeds is None else list(seeds)
    config["model"]["condition_on_rtg"] = bool(condition_on_rtg)
    config["train"]["lambda_control"] = _v14_ordering_control(enabled=False)
    config["train"]["paired_lambda_supervision"] = _v14_pair_supervision(enabled=False)
    config["train"]["checkpoint_selection"]["terms"].update(
        {
            "lambda_paired_endpoint_active_share": 0.0,
            "lambda_paired_cash_endpoint_error": 0.0,
        }
    )
    return config


def make_mechanism_config(
    base_config: dict[str, Any],
    run_name: str,
    *,
    label_ablation: str = "none",
    label_ablation_seed: int = 90210,
    paired_supervision: bool = False,
    ordering_control: bool = False,
    condition_on_rtg: bool = True,
) -> dict[str, Any]:
    config = deepcopy(base_config)
    config["study"].update({"run_name": str(run_name), "seeds": [42]})
    config["trajectories"].update(
        {
            "lambda_label_ablation": str(label_ablation),
            "lambda_label_ablation_seed": int(label_ablation_seed),
        }
    )
    config["model"]["condition_on_rtg"] = bool(condition_on_rtg)
    config["train"].update(
        {
            "epochs": 20,
            "max_train_batches": 25,
            "validation_every_epochs": 4,
            "validation_max_batches": 24,
            "progress_every_epochs": 4,
            "paired_lambda_supervision": _v14_pair_supervision(paired_supervision),
            "lambda_control": _v14_ordering_control(ordering_control),
            "early_stopping": {"enabled": False},
        }
    )
    config["train"]["fixed_objective_log"]["max_train_batches"] = 8
    if not paired_supervision:
        config["train"]["checkpoint_selection"]["terms"].update(
            {
                "lambda_paired_endpoint_active_share": 0.0,
                "lambda_paired_cash_endpoint_error": 0.0,
            }
        )
    return config


def protocol_manifest() -> pd.DataFrame:
    table = v13.protocol_manifest().copy()
    table["v14_rule"] = [
        "coverage only; never returns",
        "gradient updates only",
        "checkpoint selection only",
        "one-seed development gate",
        "three-seed confirmation gate",
        "opened once after both gates pass",
        "required for the final publication claim",
    ]
    return table


def configuration_summary(config: dict[str, Any]) -> pd.DataFrame:
    teachers = strategy_variant_catalog_summary(config["trajectories"])
    count = int(teachers["selected_trajectories"].sum())
    updates = int(config["train"]["epochs"] * config["train"]["max_train_batches"])
    return pd.DataFrame(
        [
            {
                "assets": "500 equities + cash",
                "teachers": count,
                "paired_base_variants": count // len(V14_LAMBDAS),
                "lambda_values": len(V14_LAMBDAS),
                "context": config["model"]["context_length"],
                "hidden": config["model"]["hidden_size"],
                "epochs": config["train"]["epochs"],
                "batches_per_epoch_cap": config["train"]["max_train_batches"],
                "maximum_optimizer_updates_per_seed": updates,
                "checkpoint_selection": "2018 only",
                "development_screen": "2019 only",
            }
        ]
    )


def save_reproducibility_manifest(config: dict[str, Any]) -> dict[str, Any]:
    payload = deepcopy(config)
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    files = {}
    for value in [
        config["data"].get("membership_path"),
        config["data"].get("membership_daily_path"),
    ]:
        if not value:
            continue
        path = Path(value)
        files[str(path)] = {
            "exists": path.exists(),
            "bytes": path.stat().st_size if path.exists() else None,
            "modified_ns": path.stat().st_mtime_ns if path.exists() else None,
        }
    manifest = {
        "study": "publication_frontier_v14",
        "config_sha256": hashlib.sha256(encoded).hexdigest(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "files": files,
        "config": payload,
    }
    V14_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (V14_OUTPUT_DIR / "reproducibility_manifest.json").write_text(
        json.dumps(manifest, indent=2, default=str), encoding="utf-8"
    )
    return manifest


def archived_frontier_inventory() -> pd.DataFrame:
    rows = [
        {
            "artifact": "research_note_v1",
            "data": "WRDS, 1,936 equities",
            "evaluation": "2022-2024",
            "return_delta": 0.0492 - 0.0497,
            "volatility_delta": 0.1697 - 0.1716,
            "note": "archived PDF values; exact source checkpoint not pinned",
        },
        {
            "artifact": "research_note_v2",
            "data": "WRDS, 1,936 equities",
            "evaluation": "2022-2024",
            "return_delta": 0.0496 - 0.0500,
            "volatility_delta": 0.1699 - 0.1705,
            "note": "archived PDF values; exact source checkpoint not pinned",
        },
    ]
    saved = {
        "early_trajectory_v1": Path(
            "data/outputs/lambda_dt_trajectory/lambda_dt_v1_clean_strategy_labels/all_metrics.csv"
        ),
        "early_trajectory_v2": Path(
            "data/outputs/lambda_dt_trajectory/lambda_dt_v2_stepwise_empirical_labels/all_metrics.csv"
        ),
        "final_main_v1_objective": Path(
            "data/outputs/final_main_run_asset_level/"
            "lambda_dt_v1_trajectory_objective_asset_level/summary_metrics.csv"
        ),
        "final_main_v2_objective": Path(
            "data/outputs/final_main_run_asset_level/"
            "lambda_dt_v2_stepwise_objective_asset_level/summary_metrics.csv"
        ),
    }
    for name, path in saved.items():
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        suffix = "_mean" if "annualized_return_mean" in frame else ""
        family = frame.query("family == 'lambda_dt'").sort_values("lambda_value")
        if len(family) < 2:
            continue
        rows.append(
            {
                "artifact": name,
                "data": "synthetic cached 500" if name.startswith("early") else "WRDS full universe",
                "evaluation": "2022-2024",
                "return_delta": float(
                    family.iloc[-1][f"annualized_return{suffix}"]
                    - family.iloc[0][f"annualized_return{suffix}"]
                ),
                "volatility_delta": float(
                    family.iloc[-1][f"annualized_volatility{suffix}"]
                    - family.iloc[0][f"annualized_volatility{suffix}"]
                ),
                "note": "saved result; protocol differs from V14",
            }
        )
    return pd.DataFrame(rows)


@torch.no_grad()
def validation_teacher_diagnostics(
    study: dict[str, Any],
    *,
    max_batches: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows: list[dict[str, Any]] = []
    for seed, run in study["seed_runs"].items():
        model = run["model"]
        model.eval()
        device = torch.device(run["device"])
        for batch_index, cpu_batch in enumerate(run["val_loader"]):
            if max_batches is not None and batch_index >= int(max_batches):
                break
            batch = {key: value.to(device) for key, value in cpu_batch.items()}
            predictions = _predict(model, batch, use_lambda=True)[:, -1]
            targets = batch["actions"][:, -1].float()
            mask = batch["action_mask"][:, -1].float()
            predictions = predictions * mask
            predictions = predictions / predictions.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            targets = targets * mask
            targets = targets / targets.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            raw_lambdas = batch["raw_lambdas"][:, -1, 0].float()

            mixture = (0.5 * (predictions + targets)).clamp_min(1e-8)
            safe_predictions = predictions.clamp_min(1e-8)
            safe_targets = targets.clamp_min(1e-8)
            js = 0.5 * (
                (predictions * (safe_predictions.log() - mixture.log()) * mask).sum(dim=-1)
                + (targets * (safe_targets.log() - mixture.log()) * mask).sum(dim=-1)
            )
            active_share = 0.5 * torch.abs(predictions - targets).sum(dim=-1)

            expected = batch["ex_ante_expected_returns"][:, -1].float() * mask
            idio = batch["ex_ante_idiosyncratic_variance"][:, -1].float().clamp_min(0.0) * mask
            beta = batch["ex_ante_factor_beta"][:, -1].float() * mask
            factor_variance = batch["ex_ante_factor_variance"][:, -1, 0].float().clamp_min(0.0)
            predicted_return = (predictions * expected).sum(dim=-1)
            target_return = (targets * expected).sum(dim=-1)
            predicted_risk = (predictions.square() * idio).sum(dim=-1) + factor_variance * (
                predictions.mul(beta).sum(dim=-1).square()
            )
            target_risk = (targets.square() * idio).sum(dim=-1) + factor_variance * (
                targets.mul(beta).sum(dim=-1).square()
            )
            cash_index = predictions.shape[-1] - 1
            for index in range(predictions.shape[0]):
                rows.append(
                    {
                        "seed": int(seed),
                        "lambda_value": float(raw_lambdas[index].item()),
                        "active_share": float(active_share[index].item()),
                        "js_divergence": float(js[index].item()),
                        "predicted_cash": float(predictions[index, cash_index].item()),
                        "target_cash": float(targets[index, cash_index].item()),
                        "predicted_return": float(predicted_return[index].item()),
                        "target_return": float(target_return[index].item()),
                        "predicted_risk": float(predicted_risk[index].item()),
                        "target_risk": float(target_risk[index].item()),
                    }
                )

    observations = pd.DataFrame(rows)
    grouped = (
        observations.groupby(["seed", "lambda_value"], as_index=False)
        .mean(numeric_only=True)
        .sort_values(["seed", "lambda_value"])
    )
    summary = (
        grouped.groupby("lambda_value", as_index=False)
        .agg(
            active_share_mean=("active_share", "mean"),
            active_share_std=("active_share", "std"),
            js_divergence_mean=("js_divergence", "mean"),
            predicted_cash_mean=("predicted_cash", "mean"),
            target_cash_mean=("target_cash", "mean"),
            predicted_return_mean=("predicted_return", "mean"),
            target_return_mean=("target_return", "mean"),
            predicted_risk_mean=("predicted_risk", "mean"),
            target_risk_mean=("target_risk", "mean"),
        )
        .sort_values("lambda_value")
    )
    endpoint_rows = []
    for seed, frame in grouped.groupby("seed"):
        frame = frame.sort_values("lambda_value")
        low, high = frame.iloc[0], frame.iloc[-1]
        for metric in ["cash", "return", "risk"]:
            predicted_delta = float(high[f"predicted_{metric}"] - low[f"predicted_{metric}"])
            target_delta = float(high[f"target_{metric}"] - low[f"target_{metric}"])
            endpoint_rows.append(
                {
                    "seed": int(seed),
                    "metric": metric,
                    "predicted_delta": predicted_delta,
                    "target_delta": target_delta,
                    "signed_transfer_ratio": (
                        predicted_delta / target_delta if abs(target_delta) > 1e-8 else np.nan
                    ),
                }
            )
    endpoint = pd.DataFrame(endpoint_rows)
    return observations, summary, endpoint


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
        V14_OUTPUT_DIR / config["study"]["run_name"] / period_name,
    )


def evaluate_standard_period(
    study: dict[str, Any],
    config: dict[str, Any],
    period_name: str,
    dates: tuple[str, str],
) -> dict[str, Any]:
    output_dir = V14_OUTPUT_DIR / config["study"]["run_name"] / period_name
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


@torch.no_grad()
def evaluate_untrained_lambda_prior(
    config: dict[str, Any],
    prepared: dict[str, Any],
    dates: tuple[str, str] = V14_SCREEN_DATES,
) -> tuple[dict[str, Any], dict[str, Any]]:
    set_seed(int(config["seed"]))
    dataset = prepared["dataset"]
    device = resolve_device(str(config["train"].get("device", "auto")))
    model = AssetLevelMaskedLambdaDecisionTransformer(
        dataset.state_dim,
        dataset.action_dim,
        config["model"],
        conditioning=str(config["model"].get("lambda_conditioning", "token_film")),
    ).to(device)
    results = backtest_masked_lambda_grid(
        model=model,
        bundle=prepared["full_bundle"],
        normalizer=dataset.normalizer,
        config=config,
        start_date=dates[0],
        end_date=dates[1],
        device=device,
        lambda_values=V14_LAMBDAS,
        family="lambda_dt",
        model_name_prefix="untrained_lambda_dt",
    )
    metrics, policy = results_to_tables(results)
    metrics.insert(0, "seed", int(config["seed"]))
    policy.insert(0, "seed", int(config["seed"]))
    evaluation = {
        "period_name": "untrained_initialization_prior",
        "start_date": dates[0],
        "end_date": dates[1],
        "all_metrics": metrics,
        "all_policy_diagnostics": policy,
        "summary_metrics": aggregate_table(metrics),
        "summary_policy_diagnostics": aggregate_table(policy),
        "lambda_monotonicity": lambda_monotonicity(aggregate_table(metrics), aggregate_table(policy)),
        "yearly_metrics": pd.DataFrame(),
        "results_by_seed": {int(config["seed"]): results},
    }
    evidence, _, _ = v13.frontier_evidence(
        "untrained_initialization_prior", evaluation, prepared["full_bundle"]
    )
    return evaluation, evidence


def _forward_returns_for_weights(
    weights: pd.DataFrame,
    bundle: dict[str, Any],
) -> pd.DataFrame:
    dates = pd.DatetimeIndex(bundle["dates"])
    positions = dates.get_indexer(pd.DatetimeIndex(weights.index))
    if bool((positions < 0).any()):
        raise ValueError("Portfolio weights contain dates absent from the market bundle.")
    frame = pd.DataFrame(
        np.asarray(bundle["forward_returns"])[positions],
        index=weights.index,
        columns=list(bundle["permnos"]),
    )
    return frame.reindex(columns=weights.columns).fillna(0.0)


def portfolio_sleeve_diagnostics(
    evaluation: dict[str, Any],
    bundle: dict[str, Any],
    *,
    fixed_cash_weight: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    metric_rows = []
    policy_rows = []
    endpoint_rows = []
    for seed, results in evaluation["results_by_seed"].items():
        transformed_results = []
        by_sleeve: dict[str, list[dict[str, Any]]] = {
            "full_portfolio": [],
            "fixed_cash": [],
            "risky_sleeve_only": [],
        }
        for result in results:
            if result["family"] != "lambda_dt":
                continue
            weights = result["weights"].astype(float)
            cash_columns = [column for column in weights.columns if str(column).upper() == "CASH"]
            if len(cash_columns) != 1:
                raise ValueError("V14 sleeve diagnostics require exactly one CASH column.")
            cash_column = cash_columns[0]
            risky = weights.copy()
            risky[cash_column] = 0.0
            risky = risky.div(risky.sum(axis=1).replace(0.0, np.nan), axis=0).fillna(0.0)
            fixed = risky * (1.0 - float(fixed_cash_weight))
            fixed[cash_column] = float(fixed_cash_weight)
            risky_only = risky.copy()
            risky_only[cash_column] = 0.0
            variants = {
                "full_portfolio": weights,
                "fixed_cash": fixed,
                "risky_sleeve_only": risky_only,
            }
            for sleeve, sleeve_weights in variants.items():
                forward = _forward_returns_for_weights(sleeve_weights, bundle)
                daily_returns = (sleeve_weights * forward).sum(axis=1)
                transformed = {
                    "model_name": f"{result['model_name']}_{sleeve}",
                    "family": "lambda_dt",
                    "lambda_value": float(result["lambda_value"]),
                    "daily_returns": daily_returns,
                    "weights": sleeve_weights,
                    "sleeve": sleeve,
                }
                transformed_results.append(transformed)
                by_sleeve[sleeve].append(transformed)

        metrics, policy = results_to_tables(transformed_results)
        sleeve_lookup = {
            result["model_name"]: result["sleeve"] for result in transformed_results
        }
        metrics.insert(0, "seed", int(seed))
        policy.insert(0, "seed", int(seed))
        metrics["sleeve"] = metrics["model_name"].map(sleeve_lookup)
        policy["sleeve"] = policy["model_name"].map(sleeve_lookup)
        metric_rows.append(metrics)
        policy_rows.append(policy)

        for sleeve, sleeve_results in by_sleeve.items():
            ordered = sorted(sleeve_results, key=lambda item: float(item["lambda_value"]))
            low, high = ordered[0], ordered[-1]
            low_metrics, _ = results_to_tables([low])
            high_metrics, _ = results_to_tables([high])
            endpoint_rows.append(
                {
                    "seed": int(seed),
                    "sleeve": sleeve,
                    "return_delta": float(
                        high_metrics.iloc[0]["annualized_return"]
                        - low_metrics.iloc[0]["annualized_return"]
                    ),
                    "volatility_delta": float(
                        high_metrics.iloc[0]["annualized_volatility"]
                        - low_metrics.iloc[0]["annualized_volatility"]
                    ),
                    "downside_delta": float(
                        high_metrics.iloc[0]["downside_deviation"]
                        - low_metrics.iloc[0]["downside_deviation"]
                    ),
                    "endpoint_action_l1": float(
                        np.abs(low["weights"].to_numpy() - high["weights"].to_numpy())
                        .sum(axis=1)
                        .mean()
                    ),
                }
            )
    return (
        pd.concat(metric_rows, ignore_index=True),
        pd.concat(policy_rows, ignore_index=True),
        pd.DataFrame(endpoint_rows),
    )


def development_gate(
    evidence: dict[str, Any],
    validation_transfer: pd.DataFrame,
    sleeve_endpoints: pd.DataFrame,
) -> tuple[bool, pd.DataFrame]:
    base_passed, base_table = v13.model_frontier_gate(evidence, "screen")
    transfer = validation_transfer.groupby("metric", as_index=True)["signed_transfer_ratio"].mean()
    risky = sleeve_endpoints.query("sleeve == 'risky_sleeve_only'")
    risky_l1 = float(risky["endpoint_action_l1"].mean()) if not risky.empty else 0.0
    extra = pd.DataFrame(
        [
            {
                "stage": "screen",
                "check": "validation_return_transfer_at_least_8pct",
                "passed": bool(float(transfer.get("return", 0.0)) >= 0.08),
            },
            {
                "stage": "screen",
                "check": "validation_risk_transfer_at_least_8pct",
                "passed": bool(float(transfer.get("risk", 0.0)) >= 0.08),
            },
            {
                "stage": "screen",
                "check": "validation_cash_transfer_at_least_20pct",
                "passed": bool(float(transfer.get("cash", 0.0)) >= 0.20),
            },
            {
                "stage": "screen",
                "check": "risky_sleeve_actions_change",
                "passed": bool(risky_l1 >= 0.05),
            },
        ]
    )
    table = pd.concat([base_table, extra], ignore_index=True)
    return bool(base_passed and extra["passed"].all()), table


def confirmation_gate(
    evidence: dict[str, Any],
    validation_transfer: pd.DataFrame,
    sleeve_endpoints: pd.DataFrame,
) -> tuple[bool, pd.DataFrame]:
    """Require a material, seed-consistent frontier before opening the test set."""
    base_passed, base_table = v13.model_frontier_gate(evidence, "confirmation")
    transfer = validation_transfer.groupby("metric", as_index=True)["signed_transfer_ratio"].mean()
    risky = sleeve_endpoints.query("sleeve == 'risky_sleeve_only'")
    risky_l1 = float(risky["endpoint_action_l1"].mean()) if not risky.empty else 0.0
    risky_direction_fraction = (
        float((risky["volatility_delta"] < 0.0).mean()) if not risky.empty else 0.0
    )
    extra = pd.DataFrame(
        [
            {
                "stage": "confirmation",
                "check": "validation_return_transfer_at_least_10pct",
                "passed": bool(float(transfer.get("return", 0.0)) >= 0.10),
            },
            {
                "stage": "confirmation",
                "check": "validation_risk_transfer_at_least_10pct",
                "passed": bool(float(transfer.get("risk", 0.0)) >= 0.10),
            },
            {
                "stage": "confirmation",
                "check": "validation_cash_transfer_at_least_25pct",
                "passed": bool(float(transfer.get("cash", 0.0)) >= 0.25),
            },
            {
                "stage": "confirmation",
                "check": "risky_sleeve_actions_materially_change",
                "passed": bool(risky_l1 >= 0.08),
            },
            {
                "stage": "confirmation",
                "check": "risky_sleeve_volatility_falls_for_two_of_three_seeds",
                "passed": bool(risky_direction_fraction >= 2.0 / 3.0),
            },
        ]
    )
    table = pd.concat([base_table, extra], ignore_index=True)
    return bool(base_passed and extra["passed"].all()), table


def mechanism_specs(base_config: dict[str, Any]) -> list[dict[str, Any]]:
    specs = [
        {
            "id": "M1_real_labels_only",
            "question": "Do economically ordered labels work without pair or ordering losses?",
            "config": make_mechanism_config(base_config, "M1_real_labels_only"),
        },
        {
            "id": "M2_paired_teacher_only",
            "question": "How much control comes from same-state teacher-pair supervision?",
            "config": make_mechanism_config(
                base_config,
                "M2_paired_teacher_only",
                paired_supervision=True,
            ),
        },
        {
            "id": "M3_constant_with_ordering",
            "question": "How much control can the ordering regularizer create by itself?",
            "config": make_mechanism_config(
                base_config,
                "M3_constant_with_ordering",
                label_ablation="constant",
                ordering_control=True,
            ),
        },
        {
            "id": "M4_paired_no_rtg",
            "question": "Does RTG contribute once states and lambda teacher pairs are present?",
            "config": make_mechanism_config(
                base_config,
                "M4_paired_no_rtg",
                paired_supervision=True,
                condition_on_rtg=False,
            ),
        },
    ]
    for index, shuffle_seed in enumerate(V14_SHUFFLE_SEEDS, start=1):
        specs.append(
            {
                "id": f"M5_shuffled_labels_{index}",
                "question": "Does a meaningless lambda permutation retain an ordered frontier?",
                "config": make_mechanism_config(
                    base_config,
                    f"M5_shuffled_labels_{index}",
                    label_ablation="shuffle",
                    label_ablation_seed=shuffle_seed,
                ),
            }
        )
    return specs


def run_mechanism_suite(
    base_config: dict[str, Any],
    *,
    force: bool = False,
) -> pd.DataFrame:
    output_path = V14_OUTPUT_DIR / "mechanism_evidence.csv"
    existing = pd.read_csv(output_path) if output_path.exists() else pd.DataFrame()
    rows = []
    for spec in mechanism_specs(base_config):
        fingerprint = v13.config_fingerprint(spec["config"], "lambda")
        cached = pd.DataFrame()
        if not force and not existing.empty and {"study", "config_fingerprint"}.issubset(existing):
            cached = existing[
                (existing["study"] == spec["id"])
                & (existing["config_fingerprint"].astype(str) == str(fingerprint))
            ]
        checkpoint = (
            V14_OUTPUT_DIR
            / spec["config"]["study"]["run_name"]
            / "seed_42"
            / "training_checkpoint.pt"
        )
        if not cached.empty and checkpoint.exists():
            print(f"Skipping completed {spec['id']}.")
            rows.append(cached.iloc[-1].to_dict())
            continue

        print(f"Running {spec['id']}: {spec['question']}")
        study = run_masked_full_universe_study(spec["config"], spec["id"], "lambda")
        evaluation = v13.study_as_evaluation(
            study, "development_screen_2019", *V14_SCREEN_DATES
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
        existing = existing.drop_duplicates(["study", "config_fingerprint"], keep="last")
        V14_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        existing.to_csv(output_path, index=False)
        compact_masked_study_in_place(study)
        del study, evaluation
        gc.collect()
    return pd.DataFrame(rows)


def mechanism_summary(
    core_evidence: dict[str, Any],
    untrained_evidence: dict[str, Any],
    mechanism: pd.DataFrame,
) -> pd.DataFrame:
    columns = [
        "return_delta",
        "volatility_delta",
        "ex_ante_return_delta",
        "ex_ante_volatility_delta",
        "cash_weight_delta",
        "endpoint_action_l1",
    ]
    rows = [
        {"study": "untrained_initialization", **{key: untrained_evidence.get(key) for key in columns}},
        {"study": "trained_core", **{key: core_evidence.get(key) for key in columns}},
    ]
    rows.extend(mechanism[["study", *columns]].to_dict("records"))
    summary = pd.DataFrame(rows)
    shuffled = summary[summary["study"].str.startswith("M5_shuffled")]
    if not shuffled.empty:
        rows.append(
            {
                "study": "M5_shuffled_mean",
                **{key: float(shuffled[key].mean()) for key in columns},
            }
        )
        summary = pd.DataFrame(rows)
    return summary


def plot_training_diagnostics(study: dict[str, Any], output_path: str | Path) -> None:
    panels = [
        ("val_selection_score", "Validation selection"),
        ("val_fixed_loss", "Fixed validation objective"),
        ("val_active_share_loss", "Teacher active share"),
        ("val_cash_tracking_loss", "Cash tracking"),
        ("val_lambda_paired_delta_active_share", "Paired action-delta error"),
        ("val_ex_ante_utility_tracking", "Symmetric utility tracking"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(18, 9))
    for seed, run in study["seed_runs"].items():
        history = pd.DataFrame(run["history"])
        for axis, (column, title) in zip(axes.ravel(), panels):
            if column not in history:
                continue
            selected = history[history[column].notna()]
            axis.plot(selected["epoch"], selected[column], marker="o", label=f"seed {seed}")
            axis.set_title(title)
            axis.set_xlabel("epoch")
            axis.grid(alpha=0.25)
    for axis in axes.ravel():
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=7)
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()


def plot_validation_transfer(summary: pd.DataFrame, output_path: str | Path) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for axis, predicted, target, title in [
        (axes[0], "predicted_return_mean", "target_return_mean", "Ex-ante return"),
        (axes[1], "predicted_risk_mean", "target_risk_mean", "Ex-ante risk"),
        (axes[2], "predicted_cash_mean", "target_cash_mean", "Cash weight"),
    ]:
        axis.plot(summary["lambda_value"], summary[predicted], marker="o", label="model")
        axis.plot(summary["lambda_value"], summary[target], marker="o", label="teacher")
        axis.set_xscale("log")
        axis.set_title(title)
        axis.set_xlabel("lambda")
        axis.grid(alpha=0.25)
        axis.legend()
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()


def plot_sleeve_frontiers(metrics: pd.DataFrame, output_path: str | Path) -> None:
    summary = (
        metrics.groupby(["sleeve", "lambda_value"], as_index=False)
        .agg(
            annualized_return=("annualized_return", "mean"),
            annualized_volatility=("annualized_volatility", "mean"),
        )
        .sort_values(["sleeve", "lambda_value"])
    )
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for sleeve, frame in summary.groupby("sleeve"):
        axes[0].plot(
            frame["annualized_volatility"],
            frame["annualized_return"],
            marker="o",
            label=sleeve,
        )
        axes[1].plot(frame["lambda_value"], frame["annualized_volatility"], marker="o", label=sleeve)
    axes[0].set(title="Full vs fixed-cash vs risky-sleeve frontier", xlabel="Volatility", ylabel="Return")
    axes[1].set(title="Risk response beyond the cash sleeve", xlabel="lambda", ylabel="Volatility")
    axes[1].set_xscale("log")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()


def save_frozen_candidate(
    config: dict[str, Any],
    screen_gate: pd.DataFrame,
    confirmation_gate: pd.DataFrame,
) -> dict[str, Any]:
    payload = {
        "candidate": config["study"]["run_name"],
        "config_fingerprint": v13.config_fingerprint(config, "lambda"),
        "lambda_grid": list(V14_LAMBDAS),
        "screen_passed": bool(screen_gate["passed"].all()),
        "confirmation_passed": bool(confirmation_gate["passed"].all()),
        "test_start": V14_TEST_DATES[0],
        "test_end": V14_TEST_DATES[1],
        "warning": (
            "2022-2024 is model-out-of-sample but has been inspected in earlier project iterations. "
            "A publication claim still requires a newly frozen 2025+ holdout."
        ),
    }
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    payload["sha256"] = hashlib.sha256(encoded).hexdigest()
    V14_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (V14_OUTPUT_DIR / "frozen_candidate_manifest.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


__all__ = [
    "V14_CONFIRMATION_DATES",
    "V14_INTERPOLATION_LAMBDAS",
    "V14_LAMBDAS",
    "V14_OUTPUT_DIR",
    "V14_SCREEN_DATES",
    "V14_SEEDS",
    "V14_TEST_DATES",
    "archived_frontier_inventory",
    "configuration_summary",
    "confirmation_gate",
    "development_gate",
    "evaluate_lambda_period",
    "evaluate_standard_period",
    "evaluate_untrained_lambda_prior",
    "make_standard_config",
    "make_v14_config",
    "mechanism_specs",
    "mechanism_summary",
    "plot_sleeve_frontiers",
    "plot_training_diagnostics",
    "plot_validation_transfer",
    "portfolio_sleeve_diagnostics",
    "prepare_masked_full_universe_data",
    "protocol_manifest",
    "run_masked_full_universe_study",
    "run_mechanism_suite",
    "save_frozen_candidate",
    "save_reproducibility_manifest",
    "strategy_variant_catalog_summary",
    "v14_teacher_config",
    "validation_teacher_diagnostics",
]

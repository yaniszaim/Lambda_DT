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

from experiment_config import get_default_config
from frontier_recovery import evaluate_study_period, paired_endpoint_block_bootstrap
from frontier_recovery_v12 import (
    aggregate_ex_ante_table,
    ex_ante_evaluation_table,
    frontier_evidence,
    model_frontier_gate,
    plot_v12_frontier,
    teacher_gate,
    teacher_period_table,
)
from masked_full_universe import (
    _normalize_masked,
    _rolling_arrays,
    _softmax_masked,
    _weights_for_strategy,
    aggregate_table,
    backtest_masked_model,
    backtest_reference_strategy,
    build_masked_dataloaders,
    compact_masked_study_in_place,
    full_universe_history_summary,
    prepare_masked_full_universe_data,
    results_to_tables,
    run_masked_full_universe_study,
    strategy_variant_catalog_summary,
    yearly_metrics_table,
)


V13_LAMBDAS = [0.05, 0.10, 0.20, 0.50, 1.0, 2.0, 5.0, 10.0, 20.0]
V13_INTERPOLATION_LAMBDAS = [0.075, 0.15, 0.30, 0.75, 1.5, 3.0, 7.5, 15.0]
V13_RISK_SCALE = 4.0
V13_SEEDS = [42, 84, 126]
V13_OUTPUT_DIR = Path("data/outputs/frontier_recovery_v13")
V13_SCREEN_DATES = ("2019-01-02", "2019-12-31")
V13_CONFIRMATION_DATES = ("2020-01-02", "2021-12-30")
V13_TEST_DATES = ("2022-01-03", "2024-12-31")


def v13_teacher_config() -> dict[str, Any]:
    """A direct utility frontier with six implementation variants per lambda."""
    return {
        "strategies": ["factor_utility"],
        "expanded_strategy_variants": True,
        "factor_utility_lambdas": list(V13_LAMBDAS),
        "factor_utility_risk_scale": V13_RISK_SCALE,
        "factor_utility_base_variants": [
            {"max_equity_weight": 0.03, "cash_cap": 0.95, "rebalance": 21},
            {"max_equity_weight": 0.05, "cash_cap": 0.95, "rebalance": 21},
            {"max_equity_weight": 0.08, "cash_cap": 0.95, "rebalance": 21},
            {"max_equity_weight": 0.12, "cash_cap": 0.95, "rebalance": 21},
            {"max_equity_weight": 0.08, "cash_cap": 0.75, "rebalance": 10},
            {"max_equity_weight": 0.12, "cash_cap": 0.50, "rebalance": 42},
        ],
        "factor_utility_optimizer_iterations": 60,
        "factor_utility_optimizer_tolerance": 1e-6,
        "ex_ante_estimator": {
            "enabled": True,
            "lookback": 126,
            "return_lookbacks": [63, 126, 252],
            "return_lookback_weights": [0.25, 0.50, 0.25],
            "min_periods": 63,
            "annualization": 252.0,
            "return_shrinkage": 0.30,
            "expected_return_prior": 0.06,
            "expected_return_floor": -0.25,
            "expected_return_ceiling": 0.50,
            "default_volatility": 0.20,
            "minimum_idiosyncratic_variance": 1e-4,
            "beta_clip": 3.0,
            "include_in_state": True,
        },
        "lambda_label_mode": "variant_risk_aversion",
        "objective_lambda_values": list(V13_LAMBDAS),
        "objective_window": 126,
        "objective_risk_measure": "variance",
        "lambda_label_ablation": "none",
        "lambda_teacher_ensemble": {"enabled": False},
        "max_trajectories": None,
        "action_storage_dtype": "float16",
        "store_action_masks": False,
        "rtg_segment_end_dates": ["2017-09-29", "2018-12-31"],
    }


def _v13_loss() -> dict[str, Any]:
    return {
        "surrogate": 0.05,
        "active_share": 0.50,
        "distribution": 0.25,
        "entropy": 0.0,
        "label_smoothing": 0.0,
        "huber_beta": 0.01,
        "cash_weight": {
            "enabled": True,
            "index": -1,
            "weight": 0.40,
            "huber_beta": 0.05,
            "positive_target_weight": 3.0,
        },
        # The noisy one-day realized-return objective remains disabled.
        "portfolio_objective": {"enabled": False},
        "ex_ante_objective": {
            "enabled": True,
            "lambda_scale": V13_RISK_SCALE,
            "utility_regret_weight": 0.30,
            "return_tracking_weight": 0.05,
            "risk_tracking_weight": 0.15,
            "return_huber_beta": 0.02,
            "risk_huber_beta": 0.005,
        },
    }


def _v13_control(enabled: bool = True) -> dict[str, Any]:
    return {
        "enabled": bool(enabled),
        "low_lambda": min(V13_LAMBDAS),
        "high_lambda": max(V13_LAMBDAS),
        "pair_sampling": "random_ordered_grid",
        "lambda_grid": list(V13_LAMBDAS),
        "deterministic_pair": True,
        "risk_source": "ex_ante_factor",
        "normalize_concentration": False,
        "every_batches": 4,
        "scale_sparse_updates": True,
        "evaluate_during_validation": True,
        "weight": 0.15,
        "risk_margin": 0.0,
        "risk_reduction_fraction": 0.10,
        "min_action_l1": 0.12,
        "min_cash_increase": 0.08,
        "cash_index": -1,
        "risk_weights": {
            "downside": 0.0,
            "second_moment": 1.0,
            "concentration": 0.0,
            "turnover": 0.0,
        },
        "risk_order_weight": 1.0,
        "turnover_order_weight": 0.0,
        "concentration_order_weight": 0.0,
        "return_order_weight": 0.35,
        "separation_weight": 0.20,
        "cash_order_weight": 0.75,
    }


def make_v13_config(
    run_name: str = "A0_core_trajectory_lambda",
    *,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    config = get_default_config()
    config["seed"] = 42
    config["data"].update(
        {
            "universe": "wrds_sp500_point_in_time_v13",
            "start_date": "2012-01-01",
            "end_date": V13_TEST_DATES[1],
            "membership_path": "MSP500LIST.csv",
            "membership_daily_path": "data/raw/wrds_sp500_daily_membership_long.csv",
            "processed_cache_dir": "data/processed/full_universe_masked",
            "cache_name": "wrds_sp500_full_masked_compact_20120101_20241231",
            "use_processed_cache": True,
            "save_processed_cache": True,
            "fallback_to_synthetic": False,
            "asset_subset_size": 500,
            "asset_subset_method": "training_coverage",
            "asset_subset_selection_start_date": "2012-01-01",
            "asset_subset_selection_end_date": "2017-06-30",
            "cash_asset": {
                "enabled": True,
                "label": "CASH",
                "annual_return": 0.02,
            },
        }
    )
    config["features"] = {
        "return_lags": [1, 20],
        "volatility_window": 20,
        "moving_average_windows": [20],
    }
    config["split"] = {
        "train_end_date": "2018-12-31",
        "test_start_date": V13_TEST_DATES[0],
    }
    config["trajectories"] = v13_teacher_config()
    config["model"].update(
        {
            "architecture": "asset_level",
            "context_length": 20,
            "hidden_size": 96,
            "n_layer": 2,
            "n_head": 4,
            "ffn_multiplier": 2.0,
            "dropout": 0.08,
            "max_timestep": 4096,
            "condition_on_rtg": True,
            "lambda_conditioning": "token_film",
            "frontier_lambda_low": min(V13_LAMBDAS),
            "frontier_lambda_high": max(V13_LAMBDAS),
            "frontier_alpha_power": 1.0,
            "hierarchical_cash_head": True,
            "cash_asset_index": -1,
            "initial_cash_weight": 0.05,
        }
    )
    config["dataset"] = {"sample_stride": 5}
    config["train"].update(
        {
            "batch_size": 16,
            "validation_batch_size": 32,
            "epochs": 50,
            "max_train_batches": 40,
            "validation_every_epochs": 5,
            "validation_max_batches": 24,
            "learning_rate": 5e-5,
            "weight_decay": 0.0015,
            "adam_eps": 1e-6,
            "grad_clip_norm": 0.5,
            "validation_fraction": 0.2,
            "validation_split": "year_blocked",
            "validation_years": [2018],
            "validation_embargo_steps": 63,
            "state_noise_std": 0.001,
            "prev_action_dropout_probability": 0.65,
            "rtg_dropout_probability": 0.35,
            "num_workers": 0,
            "device": "auto",
            "progress_every_epochs": 5,
            "loss_weights": _v13_loss(),
            "loss_curriculum": {"enabled": False},
            "lambda_control": _v13_control(enabled=True),
            "balanced_sampling": {
                "enabled": True,
                "strategy_power": 0.0,
                "lambda_power": 0.5,
                "quality_power": 0.0,
                "max_weight_ratio": 3.0,
            },
            "checkpoint_selection": {
                "enabled": True,
                "terms": {
                    "active_share_loss": 0.40,
                    "distribution_loss": 0.20,
                    "ex_ante_utility_regret": 0.20,
                    "cash_tracking_loss": 0.15,
                    "lambda_control_penalty": 0.05,
                },
            },
            "fixed_objective_log": {
                "enabled": True,
                "include_epoch_zero": True,
                "every_epochs": 5,
                "max_train_batches": 10,
            },
            "lr_scheduler": {
                "type": "reduce_on_plateau",
                "factor": 0.5,
                "patience": 2,
                "min_lr": 1e-6,
            },
            "early_stopping": {
                "enabled": True,
                "monitor": "val_selection_score",
                "patience": 3,
                "increase_patience": 3,
                "min_delta": 5e-5,
                "min_epochs": 20,
            },
            "on_the_fly_test": {"enabled": False, "include_epoch_zero": False},
        }
    )
    config["backtest"].update(
        {
            "target_rtg_mode": "wealth_multiple",
            "target_wealth_multiple": 1.3,
            "batch_lambda_grid": True,
            "save_all_lambda_weights": False,
            "lambda_values": list(V13_LAMBDAS),
            "benchmark_strategies": ["equal_weight"],
            "evaluation_start_date": V13_SCREEN_DATES[0],
            "evaluation_end_date": V13_SCREEN_DATES[1],
        }
    )
    config["study"].update(
        {
            "seeds": [42] if seeds is None else list(seeds),
            "save_outputs": True,
            "save_checkpoints": True,
            "resume_checkpoints": True,
            "checkpoint_every_epochs": 5,
            "retain_training_artifacts": True,
            "output_dir": str(V13_OUTPUT_DIR),
            "run_name": str(run_name),
        }
    )
    return config


def make_standard_config(
    base_config: dict[str, Any],
    run_name: str,
    *,
    condition_on_rtg: bool = True,
    seeds: list[int] | None = None,
    reduced_budget: bool = True,
) -> dict[str, Any]:
    config = deepcopy(base_config)
    config["study"]["run_name"] = str(run_name)
    config["study"]["seeds"] = [42] if seeds is None else list(seeds)
    config["model"]["condition_on_rtg"] = bool(condition_on_rtg)
    config["train"]["lambda_control"] = _v13_control(enabled=False)
    config["train"]["checkpoint_selection"]["terms"]["lambda_control_penalty"] = 0.0
    if reduced_budget:
        _apply_reduced_budget(config)
    return config


def _apply_reduced_budget(config: dict[str, Any]) -> None:
    config["train"].update(
        {
            "epochs": 30,
            "max_train_batches": 25,
            "validation_max_batches": 16,
            "progress_every_epochs": 5,
        }
    )
    config["train"]["fixed_objective_log"]["max_train_batches"] = 8
    config["train"]["early_stopping"].update(
        {
            "patience": 2,
            "increase_patience": 2,
            "min_epochs": 15,
        }
    )
    config["study"]["seeds"] = [42]


def make_lambda_ablation_config(
    base_config: dict[str, Any],
    run_name: str,
    *,
    label_mode: str = "variant_risk_aversion",
    label_ablation: str = "none",
    lambda_control: bool = True,
    conditioning: str = "token_film",
) -> dict[str, Any]:
    config = deepcopy(base_config)
    _apply_reduced_budget(config)
    config["study"]["run_name"] = str(run_name)
    config["model"]["lambda_conditioning"] = str(conditioning)
    config["trajectories"]["lambda_label_mode"] = str(label_mode)
    config["trajectories"]["lambda_label_ablation"] = str(label_ablation)
    config["trajectories"]["lambda_label_ablation_seed"] = 90210
    config["train"]["lambda_control"] = _v13_control(enabled=lambda_control)
    config["train"]["checkpoint_selection"]["terms"]["lambda_control_penalty"] = (
        0.05 if lambda_control else 0.0
    )
    return config


def ablation_plan(base_config: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": "1A_no_rtg_behavior_cloning",
            "model_type": "standard",
            "question": "Does RTG add information beyond state/action imitation?",
            "config": make_standard_config(
                base_config,
                "1A_no_rtg_behavior_cloning",
                condition_on_rtg=False,
            ),
        },
        {
            "id": "1B_shuffled_labels_with_control",
            "model_type": "lambda",
            "question": "Can the regularizer create control when labels are meaningless?",
            "config": make_lambda_ablation_config(
                base_config,
                "1B_shuffled_labels_with_control",
                label_ablation="shuffle",
            ),
        },
        {
            "id": "1C_constant_labels_control_only",
            "model_type": "lambda",
            "question": "What behavior is induced by the control regularizer alone?",
            "config": make_lambda_ablation_config(
                base_config,
                "1C_constant_labels_control_only",
                label_ablation="constant",
            ),
        },
        {
            "id": "1D_real_labels_no_control",
            "model_type": "lambda",
            "question": "Do meaningful teacher labels create control without an ordering penalty?",
            "config": make_lambda_ablation_config(
                base_config,
                "1D_real_labels_no_control",
                lambda_control=False,
            ),
        },
        {
            "id": "1E_shuffled_labels_no_control",
            "model_type": "lambda",
            "question": "Does control disappear when both meaningful labels and the regularizer are removed?",
            "config": make_lambda_ablation_config(
                base_config,
                "1E_shuffled_labels_no_control",
                label_ablation="shuffle",
                lambda_control=False,
            ),
        },
        {
            "id": "1F_rtg_lambda_concatenation",
            "model_type": "lambda",
            "question": "Is the lambda effect robust to the conditioning interface?",
            "config": make_lambda_ablation_config(
                base_config,
                "1F_rtg_lambda_concatenation",
                conditioning="return_concat",
            ),
        },
        {
            "id": "2A_stepwise_objective_labels",
            "model_type": "lambda",
            "question": "Do step-wise objective labels transfer better than paired trajectory-wise labels?",
            "config": make_lambda_ablation_config(
                base_config,
                "2A_stepwise_objective_labels",
                label_mode="objective",
            ),
        },
        {
            "id": "2B_monotone_mixture_architecture",
            "model_type": "lambda",
            "question": "Does architectural monotonicity improve the frontier or merely impose it?",
            "config": make_lambda_ablation_config(
                base_config,
                "2B_monotone_mixture_architecture",
                conditioning="monotone_mixture",
            ),
        },
    ]


def ablation_plan_table(base_config: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for spec in ablation_plan(base_config):
        config = spec["config"]
        rows.append(
            {
                "study": spec["id"],
                "model_type": spec["model_type"],
                "RTG": "real" if config["model"].get("condition_on_rtg", True) else "removed",
                "labels": config["trajectories"].get("lambda_label_ablation", "none"),
                "label_mode": config["trajectories"].get("lambda_label_mode"),
                "control_regularizer": bool(config["train"]["lambda_control"]["enabled"]),
                "conditioning": config["model"].get("lambda_conditioning"),
                "question": spec["question"],
            }
        )
    return pd.DataFrame(rows)


def protocol_manifest() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "stage": "asset selection",
                "start": "2012-01-01",
                "end": "2017-06-30",
                "used_for": "coverage-only 500-stock development universe",
            },
            {
                "stage": "optimizer training",
                "start": "2012-01-01",
                "end": "before 2018 minus 63 sessions",
                "used_for": "gradient updates",
            },
            {
                "stage": "checkpoint validation",
                "start": "2018-01-01",
                "end": "2018-12-31",
                "used_for": "early stopping and checkpoint selection only",
            },
            {
                "stage": "development screen",
                "start": V13_SCREEN_DATES[0],
                "end": V13_SCREEN_DATES[1],
                "used_for": "mechanism comparison; already inspected in V12",
            },
            {
                "stage": "multi-seed confirmation",
                "start": V13_CONFIRMATION_DATES[0],
                "end": V13_CONFIRMATION_DATES[1],
                "used_for": "model-OOS confirmation; previously inspected by the project",
            },
            {
                "stage": "locked model-OOS test",
                "start": V13_TEST_DATES[0],
                "end": V13_TEST_DATES[1],
                "used_for": "opened only after the predeclared confirmation gate",
            },
            {
                "stage": "future publication holdout",
                "start": "2025-01-01",
                "end": "TBD",
                "used_for": "researcher-unseen evaluation after acquiring new WRDS data",
            },
        ]
    )


def audit_chronology(prepared: dict[str, Any], config: dict[str, Any]) -> pd.DataFrame:
    dataset = prepared["dataset"]
    train_loader, val_loader = build_masked_dataloaders(dataset, config["train"], int(config["seed"]))

    def loader_dates(loader: Any) -> pd.DatetimeIndex:
        positions = list(loader.dataset.indices)
        endpoints = [dataset.samples[int(position)][1] for position in positions]
        return pd.DatetimeIndex(dataset.dates[np.asarray(endpoints, dtype=int)])

    train_dates = loader_dates(train_loader)
    val_dates = loader_dates(val_loader)
    if not train_dates.max() < val_dates.min():
        raise AssertionError("Training must end before validation starts.")
    if set(val_dates.year) != {2018}:
        raise AssertionError(f"Expected 2018-only validation; found {sorted(set(val_dates.year))}.")
    if not val_dates.max() < pd.Timestamp(V13_SCREEN_DATES[0]):
        raise AssertionError("The development screen overlaps training or validation.")
    return pd.DataFrame(
        [
            {"partition": "train", "first_date": train_dates.min(), "last_date": train_dates.max(), "windows": len(train_dates)},
            {"partition": "validation", "first_date": val_dates.min(), "last_date": val_dates.max(), "windows": len(val_dates)},
            {"partition": "screen", "first_date": V13_SCREEN_DATES[0], "last_date": V13_SCREEN_DATES[1], "windows": np.nan},
            {"partition": "confirmation", "first_date": V13_CONFIRMATION_DATES[0], "last_date": V13_CONFIRMATION_DATES[1], "windows": np.nan},
            {"partition": "test", "first_date": V13_TEST_DATES[0], "last_date": V13_TEST_DATES[1], "windows": np.nan},
        ]
    )


def study_as_evaluation(
    study: dict[str, Any],
    period_name: str,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    return {
        "period_name": str(period_name),
        "start_date": str(start_date),
        "end_date": str(end_date),
        "all_metrics": study["all_metrics"],
        "all_policy_diagnostics": study["all_policy_diagnostics"],
        "yearly_metrics": study["yearly_metrics"],
        "summary_metrics": study["summary_metrics"],
        "summary_policy_diagnostics": study["summary_policy_diagnostics"],
        "lambda_monotonicity": study["lambda_monotonicity"],
        "results_by_seed": {
            int(seed): run["backtest_results"] for seed, run in study["seed_runs"].items()
        },
        "output_dir": study.get("output_dir"),
    }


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
        V13_OUTPUT_DIR / config["study"]["run_name"] / period_name,
    )


def evaluate_standard_period(
    study: dict[str, Any],
    config: dict[str, Any],
    period_name: str,
    dates: tuple[str, str],
) -> dict[str, Any]:
    output_dir = V13_OUTPUT_DIR / config["study"]["run_name"] / period_name
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_rows = []
    policy_rows = []
    yearly_rows = []
    results_by_seed: dict[int, list[dict[str, Any]]] = {}
    for seed, run in study["seed_runs"].items():
        results = [
            backtest_masked_model(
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
            ),
            backtest_reference_strategy(
                strategy_name="equal_weight",
                variant={},
                bundle=study["bundle"],
                config=config,
                start_date=dates[0],
                end_date=dates[1],
            ),
        ]
        metrics, policy = results_to_tables(results)
        yearly = yearly_metrics_table(results)
        metrics.insert(0, "seed", int(seed))
        policy.insert(0, "seed", int(seed))
        yearly.insert(0, "seed", int(seed))
        metrics_rows.append(metrics)
        policy_rows.append(policy)
        yearly_rows.append(yearly)
        results_by_seed[int(seed)] = results
        pd.concat(
            [result["daily_returns"].rename(result["model_name"]) for result in results],
            axis=1,
        ).to_csv(output_dir / f"seed_{int(seed)}_returns.csv")
    all_metrics = pd.concat(metrics_rows, ignore_index=True)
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


def evaluate_reference_baselines(
    bundle: dict[str, Any],
    config: dict[str, Any],
    dates: tuple[str, str],
    output_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    variants = {
        "equal_weight": {},
        "buy_and_hold": {"lookback": 60},
        "momentum": {"lookback": 60, "top_k": 150},
        "minimum_variance": {"window": 120, "top_k": 100},
        "mean_variance": {"window": 120, "top_k": 100, "risk_aversion": 4.0},
        "risk_parity": {"window": 60, "power": 1.0},
        "low_volatility": {"window": 60, "power": 2.0},
    }
    results = [
        _backtest_reference_with_warmup(name, variant, bundle, dates)
        for name, variant in variants.items()
    ]
    metrics, policy = results_to_tables(results)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "strong_baseline_metrics.csv", index=False)
    policy.to_csv(output_dir / "strong_baseline_policy.csv", index=False)
    return metrics, policy


def _backtest_reference_with_warmup(
    strategy_name: str,
    variant: dict[str, Any],
    bundle: dict[str, Any],
    dates: tuple[str, str],
    warmup_steps: int = 252,
) -> dict[str, Any]:
    """Evaluate a rolling baseline without discarding its pre-period history."""
    all_dates = pd.DatetimeIndex(bundle["dates"])
    evaluation = np.flatnonzero(
        (all_dates >= pd.Timestamp(dates[0])) & (all_dates <= pd.Timestamp(dates[1]))
    )
    if len(evaluation) == 0:
        raise ValueError(f"No baseline dates found between {dates[0]} and {dates[1]}.")
    work_start = max(0, int(evaluation[0]) - max(1, int(warmup_steps)))
    work_indices = np.arange(work_start, int(evaluation[-1]) + 1, dtype=int)
    sliced = {**bundle}
    for key in [
        "dates",
        "states",
        "returns",
        "forward_returns",
        "prices",
        "tradable_mask",
        "ex_ante_expected_returns",
        "ex_ante_idiosyncratic_variance",
        "ex_ante_factor_beta",
        "ex_ante_factor_variance",
    ]:
        if key in bundle:
            sliced[key] = all_dates[work_indices] if key == "dates" else bundle[key][work_indices]
    windows = [int(variant[key]) for key in ["lookback", "window"] if key in variant]
    rolling = _rolling_arrays(sliced, windows or [60, 120])
    local_start = int(evaluation[0]) - work_start
    local_stop = int(evaluation[-1]) - work_start + 1
    if strategy_name == "buy_and_hold":
        lookback = int(variant.get("lookback", 60))
        initial = _softmax_masked(
            rolling[lookback]["momentum"][local_start],
            sliced["tradable_mask"][local_start],
            temperature=float(variant.get("temperature", 5.0)),
            top_k=int(variant.get("top_k", 250)),
        )
        weights = np.stack(
            [
                _normalize_masked(initial, sliced["tradable_mask"][step])
                for step in range(local_start, local_stop)
            ],
            axis=0,
        )
    else:
        all_weights = _weights_for_strategy(strategy_name, variant, sliced, rolling)
        weights = all_weights[local_start:local_stop]
    forward_returns = np.asarray(sliced["forward_returns"])[local_start:local_stop]
    rewards = np.sum(weights * forward_returns, axis=1)
    index = all_dates[evaluation]
    return {
        "model_name": strategy_name,
        "family": "benchmark",
        "lambda_value": np.nan,
        "daily_returns": pd.Series(rewards, index=index, name=strategy_name),
        "weights": pd.DataFrame(weights, index=index, columns=bundle["permnos"]),
    }


def run_v13_study(
    config: dict[str, Any],
    experiment_name: str,
    model_type: str = "lambda",
) -> dict[str, Any]:
    return run_masked_full_universe_study(config, experiment_name, model_type)


def config_fingerprint(config: dict[str, Any], model_type: str) -> str:
    payload = deepcopy(config)
    payload["study"].pop("seeds", None)
    encoded = json.dumps({"model_type": model_type, "config": payload}, sort_keys=True, default=str).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def _standard_summary(name: str, evaluation: dict[str, Any]) -> dict[str, Any]:
    metrics = evaluation["summary_metrics"].query("family == 'standard_dt'").iloc[0]
    policy = evaluation["summary_policy_diagnostics"].query("family == 'standard_dt'").iloc[0]
    return {
        "study": name,
        "annualized_return": float(metrics["annualized_return_mean"]),
        "annualized_volatility": float(metrics["annualized_volatility_mean"]),
        "downside_deviation": float(metrics["downside_deviation_mean"]),
        "max_drawdown": float(metrics["max_drawdown_mean"]),
        "effective_assets": float(policy["avg_effective_assets_mean"]),
    }


def run_ablation_suite(
    base_config: dict[str, Any],
    *,
    force: bool = False,
) -> pd.DataFrame:
    """Run short, one-seed mechanism tests and persist one row after every study."""
    output_path = V13_OUTPUT_DIR / "mechanism_ablation_evidence.csv"
    existing = (
        pd.read_csv(output_path, dtype={"study": str, "config_fingerprint": str})
        if output_path.exists()
        else pd.DataFrame()
    )
    rows: list[dict[str, Any]] = []
    for spec in ablation_plan(base_config):
        fingerprint = config_fingerprint(spec["config"], spec["model_type"])
        cached = pd.DataFrame()
        checkpoint_path = (
            Path(spec["config"]["study"]["output_dir"])
            / spec["config"]["study"]["run_name"]
            / "seed_42"
            / "training_checkpoint.pt"
        )
        if not force and not existing.empty and {"study", "config_fingerprint"}.issubset(existing.columns):
            cached = existing[
                (existing["study"] == spec["id"])
                & (existing["config_fingerprint"] == fingerprint)
            ]
        if not cached.empty and checkpoint_path.exists():
            print(f"Skipping completed {spec['id']} (evidence row and checkpoint already exist).")
            rows.append(cached.iloc[-1].to_dict())
            continue

        print(f"\nRunning {spec['id']}: {spec['question']}")
        study = run_v13_study(spec["config"], spec["id"], spec["model_type"])
        evaluation = study_as_evaluation(study, "development_screen_2019", *V13_SCREEN_DATES)
        history = full_universe_history_summary(study).iloc[0].to_dict()
        if spec["model_type"] == "lambda":
            evidence, _, _ = frontier_evidence(spec["id"], evaluation, study["bundle"])
            row = {"study": spec["id"], **evidence}
        else:
            row = _standard_summary(spec["id"], evaluation)
        row.update(
            {
                "question": spec["question"],
                "model_type": spec["model_type"],
                "config_fingerprint": fingerprint,
                "epochs_ran": history.get("epochs_run"),
                "best_epoch": history.get("best_epoch"),
                "best_val_selection_score": history.get("best_selection_score"),
            }
        )
        rows.append(row)
        combined = pd.concat([existing, pd.DataFrame([row])], ignore_index=True)
        combined = combined.drop_duplicates(["study", "config_fingerprint"], keep="last")
        output_path.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(output_path, index=False)
        existing = combined
        compact_masked_study_in_place(study)
        del study, evaluation
        gc.collect()
    return pd.DataFrame(rows)


def teacher_student_transfer_table(
    teacher_summary: pd.DataFrame,
    model_ex_ante_summary: pd.DataFrame,
) -> pd.DataFrame:
    teacher = teacher_summary.sort_values("lambda_value")
    model = model_ex_ante_summary.sort_values("lambda_value")
    rows = []
    mappings = {
        "expected_return": "ex_ante_expected_return_mean",
        "expected_volatility": "ex_ante_volatility_mean",
        "cash_weight": "avg_cash_weight_mean",
    }
    for metric, column in mappings.items():
        teacher_delta = float(teacher.iloc[-1][column] - teacher.iloc[0][column])
        model_delta = float(model.iloc[-1][column] - model.iloc[0][column])
        rows.append(
            {
                "metric": metric,
                "teacher_endpoint_delta": teacher_delta,
                "model_endpoint_delta": model_delta,
                "signed_transfer_ratio": (
                    model_delta / teacher_delta if abs(teacher_delta) > 1e-8 else np.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def export_representative_weights(
    evaluation: dict[str, Any],
    output_dir: str | Path,
    lambdas: tuple[float, ...] = (0.05, 1.0, 20.0),
    top_k: int = 10,
) -> pd.DataFrame:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    selected_lambdas = np.asarray(lambdas, dtype=float)
    for seed, results in evaluation["results_by_seed"].items():
        lambda_results = [result for result in results if result["family"] == "lambda_dt"]
        for result in lambda_results:
            value = float(result["lambda_value"])
            if not np.isclose(selected_lambdas, value).any():
                continue
            weights = result["weights"]
            stem = f"seed_{int(seed)}_lambda_{value:g}".replace(".", "p")
            np.savez_compressed(
                output_dir / f"{stem}.npz",
                dates=weights.index.astype(str).to_numpy(),
                assets=weights.columns.astype(str).to_numpy(),
                weights=weights.to_numpy(dtype=np.float16),
                daily_returns=result["daily_returns"].to_numpy(dtype=np.float32),
            )
            rebalance_rows = np.arange(0, len(weights), 21, dtype=int)
            for position in rebalance_rows:
                vector = weights.iloc[position]
                for asset, weight in vector.nlargest(int(top_k)).items():
                    rows.append(
                        {
                            "seed": int(seed),
                            "lambda_value": value,
                            "date": weights.index[position],
                            "asset": str(asset),
                            "weight": float(weight),
                        }
                    )
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "representative_top_holdings.csv", index=False)
    return summary


def evaluate_interpolation_grid(
    study: dict[str, Any],
    config: dict[str, Any],
    period_name: str,
    dates: tuple[str, str],
) -> dict[str, Any]:
    original = list(config["backtest"]["lambda_values"])
    try:
        config["backtest"]["lambda_values"] = list(V13_INTERPOLATION_LAMBDAS)
        # evaluate_study_period reads the historical shared lambda constant, so use
        # direct per-lambda calls here for genuinely unseen intermediate values.
        metrics_rows = []
        policy_rows = []
        results_by_seed = {}
        for seed, run in study["seed_runs"].items():
            from masked_full_universe import backtest_masked_lambda_grid

            results = backtest_masked_lambda_grid(
                model=run["model"],
                bundle=study["bundle"],
                normalizer=run["dataset"].normalizer,
                config=config,
                start_date=dates[0],
                end_date=dates[1],
                device=torch.device(run["device"]),
                lambda_values=V13_INTERPOLATION_LAMBDAS,
                family="lambda_dt",
                model_name_prefix="lambda_dt_interpolation",
            )
            metrics, policy = results_to_tables(results)
            metrics.insert(0, "seed", int(seed))
            policy.insert(0, "seed", int(seed))
            metrics_rows.append(metrics)
            policy_rows.append(policy)
            results_by_seed[int(seed)] = results
        metrics = pd.concat(metrics_rows, ignore_index=True)
        policy = pd.concat(policy_rows, ignore_index=True)
        return {
            "period_name": period_name,
            "start_date": dates[0],
            "end_date": dates[1],
            "all_metrics": metrics,
            "all_policy_diagnostics": policy,
            "summary_metrics": aggregate_table(metrics),
            "summary_policy_diagnostics": aggregate_table(policy),
            "yearly_metrics": pd.DataFrame(),
            "results_by_seed": results_by_seed,
        }
    finally:
        config["backtest"]["lambda_values"] = original


def yearly_endpoint_table(evaluation: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for seed, results in evaluation["results_by_seed"].items():
        ordered = sorted(
            [result for result in results if result["family"] == "lambda_dt"],
            key=lambda result: float(result["lambda_value"]),
        )
        if len(ordered) < 2:
            continue
        paired = pd.concat(
            [ordered[0]["daily_returns"].rename("low"), ordered[-1]["daily_returns"].rename("high")],
            axis=1,
        ).dropna()
        for year, frame in paired.groupby(paired.index.year):
            low = results_to_tables(
                [{"model_name": "low", "family": "lambda_dt", "lambda_value": min(V13_LAMBDAS), "daily_returns": frame["low"], "weights": ordered[0]["weights"].loc[frame.index]}]
            )[0].iloc[0]
            high = results_to_tables(
                [{"model_name": "high", "family": "lambda_dt", "lambda_value": max(V13_LAMBDAS), "daily_returns": frame["high"], "weights": ordered[-1]["weights"].loc[frame.index]}]
            )[0].iloc[0]
            rows.append(
                {
                    "seed": int(seed),
                    "year": int(year),
                    "return_delta": float(high["annualized_return"] - low["annualized_return"]),
                    "volatility_delta": float(high["annualized_volatility"] - low["annualized_volatility"]),
                    "downside_delta": float(high["downside_deviation"] - low["downside_deviation"]),
                    "drawdown_delta": float(high["max_drawdown"] - low["max_drawdown"]),
                }
            )
    return pd.DataFrame(rows)


def claim_scorecard(
    teacher_passed: bool,
    screen_evidence: dict[str, Any],
    screen_passed: bool,
    confirmation_evidence: dict[str, Any] | None,
    confirmation_passed: bool,
    bootstrap: pd.DataFrame | None = None,
) -> pd.DataFrame:
    bootstrap = pd.DataFrame() if bootstrap is None else bootstrap
    volatility_ci_pass = False
    downside_ci_pass = False
    if not bootstrap.empty:
        volatility = bootstrap.query("metric == 'annualized_volatility'")
        downside = bootstrap.query("metric == 'downside_deviation'")
        volatility_ci_pass = bool((volatility["ci95_upper"] < 0.0).mean() >= 2.0 / 3.0) if not volatility.empty else False
        downside_ci_pass = bool((downside["ci95_upper"] < 0.0).mean() >= 2.0 / 3.0) if not downside.empty else False
    rows = [
        {"claim": "Teacher frontier spans distinct utility preferences", "passed": bool(teacher_passed)},
        {"claim": "One-seed development frontier passes predeclared checks", "passed": bool(screen_passed)},
        {
            "claim": "High lambda raises model cash allocation materially",
            "passed": bool(screen_evidence.get("cash_weight_delta", 0.0) >= 0.05),
        },
        {
            "claim": "Three-seed model-OOS confirmation passes",
            "passed": bool(confirmation_passed),
        },
        {"claim": "Volatility endpoint difference has a negative paired CI", "passed": volatility_ci_pass},
        {"claim": "Downside endpoint difference has a negative paired CI", "passed": downside_ci_pass},
        {
            "claim": "A researcher-unseen 2025+ holdout has been evaluated",
            "passed": False,
        },
    ]
    if confirmation_evidence is not None:
        rows.append(
            {
                "claim": "Confirmed ex-ante return and volatility are monotone",
                "passed": bool(
                    confirmation_evidence.get("ex_ante_return_spearman", 0.0) <= -0.80
                    and confirmation_evidence.get("ex_ante_volatility_spearman", 0.0) <= -0.80
                ),
            }
        )
    return pd.DataFrame(rows)


def save_frozen_manifest(
    config: dict[str, Any],
    confirmation_gate: pd.DataFrame,
) -> dict[str, Any]:
    payload = {
        "candidate": config["study"]["run_name"],
        "config_fingerprint": config_fingerprint(config, "lambda"),
        "lambda_grid": list(V13_LAMBDAS),
        "test_start": V13_TEST_DATES[0],
        "test_end": V13_TEST_DATES[1],
        "confirmation_gate_passed": bool(confirmation_gate["passed"].all()),
        "research_holdout_note": (
            "The model never trained on 2022-2024, but this project has inspected that period before. "
            "Publication claims require a newly frozen 2025+ researcher-unseen holdout."
        ),
    }
    encoded = json.dumps(payload, sort_keys=True).encode()
    payload["sha256"] = hashlib.sha256(encoded).hexdigest()
    V13_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (V13_OUTPUT_DIR / "frozen_candidate_manifest.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def plot_training_diagnostics(study: dict[str, Any], output_path: str | Path) -> None:
    figure, axes = plt.subplots(1, 5, figsize=(27, 4.2))
    panels = [
        ("val_selection_score", "Checkpoint selection"),
        ("val_active_share_loss", "Validation active share"),
        ("val_cash_tracking_loss", "Validation cash tracking"),
        ("val_ex_ante_utility_regret", "Validation utility regret"),
        ("val_lambda_control_cash_gap", "High-minus-low cash"),
    ]
    for seed, run in study["seed_runs"].items():
        history = pd.DataFrame(run["history"])
        for axis, (column, title) in zip(axes, panels):
            if column not in history:
                continue
            selected = history[history[column].notna()]
            axis.plot(selected["epoch"], selected[column], marker="o", label=f"seed {seed}")
            axis.set_title(title)
    for axis in axes:
        axis.set_xlabel("epoch")
        axis.grid(alpha=0.25)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=7)
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()


def plot_ablation_evidence(frame: pd.DataFrame, output_path: str | Path) -> None:
    lambdas = frame[frame["model_type"] == "lambda"].copy()
    if lambdas.empty:
        return
    panels = [
        ("return_delta", "Return delta"),
        ("volatility_delta", "Volatility delta"),
        ("downside_delta", "Downside delta"),
        ("ex_ante_return_delta", "Ex-ante return delta"),
        ("ex_ante_volatility_delta", "Ex-ante volatility delta"),
        ("cash_weight_delta", "Cash-weight delta"),
    ]
    figure, axes = plt.subplots(2, 3, figsize=(19, 9))
    labels = lambdas["study"].str.replace("_", " ", regex=False)
    for axis, (column, title) in zip(axes.ravel(), panels):
        values = pd.to_numeric(lambdas[column], errors="coerce")
        colors = ["#176b87" if value < 0 else "#d97706" for value in values.fillna(0.0)]
        axis.barh(labels, values, color=colors)
        axis.axvline(0.0, color="black", linewidth=0.8)
        axis.set_title(title + " (high lambda - low lambda)")
        axis.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()


def plot_standard_vs_lambda(
    lambda_evaluation: dict[str, Any],
    standard_evaluation: dict[str, Any],
    output_path: str | Path,
) -> None:
    lambda_metrics = lambda_evaluation["summary_metrics"].query("family == 'lambda_dt'").sort_values("lambda_value")
    standard_metrics = standard_evaluation["summary_metrics"]
    figure, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    axes[0].plot(
        lambda_metrics["annualized_volatility_mean"],
        lambda_metrics["annualized_return_mean"],
        marker="o",
        label="lambda-DT",
    )
    for family, marker, color in [("standard_dt", "s", "#c2410c"), ("benchmark", "x", "black")]:
        rows = standard_metrics.query("family == @family")
        axes[0].scatter(
            rows["annualized_volatility_mean"],
            rows["annualized_return_mean"],
            marker=marker,
            color=color,
            s=70,
            label=family,
        )
    axes[0].set(xlabel="Annualized volatility", ylabel="Annualized return", title="Exact-config comparison")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    for seed, results in lambda_evaluation["results_by_seed"].items():
        endpoints = sorted(
            [result for result in results if result["family"] == "lambda_dt"],
            key=lambda result: float(result["lambda_value"]),
        )
        for result, label, linestyle in [
            (endpoints[0], f"lambda-DT low, seed {seed}", "-"),
            (endpoints[-1], f"lambda-DT high, seed {seed}", "--"),
        ]:
            wealth = (1.0 + result["daily_returns"]).cumprod()
            axes[1].plot(wealth.index, wealth, linestyle=linestyle, alpha=0.65, label=label)
    first_standard_seed = sorted(standard_evaluation["results_by_seed"])[0]
    standard_result = next(
        result
        for result in standard_evaluation["results_by_seed"][first_standard_seed]
        if result["family"] == "standard_dt"
    )
    axes[1].plot(
        standard_result["daily_returns"].index,
        (1.0 + standard_result["daily_returns"]).cumprod(),
        color="#c2410c",
        linewidth=2.0,
        label="standard DT",
    )
    axes[1].set(title="Growth of $1", ylabel="Portfolio value")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()


__all__ = [
    "V13_CONFIRMATION_DATES",
    "V13_INTERPOLATION_LAMBDAS",
    "V13_LAMBDAS",
    "V13_OUTPUT_DIR",
    "V13_SCREEN_DATES",
    "V13_SEEDS",
    "V13_TEST_DATES",
    "ablation_plan_table",
    "aggregate_ex_ante_table",
    "audit_chronology",
    "claim_scorecard",
    "evaluate_interpolation_grid",
    "evaluate_lambda_period",
    "evaluate_reference_baselines",
    "evaluate_standard_period",
    "ex_ante_evaluation_table",
    "export_representative_weights",
    "frontier_evidence",
    "make_standard_config",
    "make_v13_config",
    "model_frontier_gate",
    "paired_endpoint_block_bootstrap",
    "plot_ablation_evidence",
    "plot_standard_vs_lambda",
    "plot_training_diagnostics",
    "plot_v12_frontier",
    "prepare_masked_full_universe_data",
    "protocol_manifest",
    "run_ablation_suite",
    "run_v13_study",
    "save_frozen_manifest",
    "strategy_variant_catalog_summary",
    "study_as_evaluation",
    "teacher_gate",
    "teacher_period_table",
    "teacher_student_transfer_table",
    "v13_teacher_config",
    "yearly_endpoint_table",
]

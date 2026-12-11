from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from experiment_config import get_default_config
from frontier_recovery import (
    V11_LAMBDAS,
    endpoint_summary,
    evaluate_study_period,
    paired_endpoint_block_bootstrap,
    plot_v11_training_diagnostics,
)
from masked_full_universe import (
    _rolling_arrays,
    _weights_for_strategy,
    aggregate_table,
    backtest_masked_lambda_grid,
    backtest_reference_strategy,
    build_masked_dataloaders,
    build_strategy_variant_catalog,
    prepare_masked_full_universe_data,
    results_to_tables,
    run_masked_full_universe_study,
    strategy_variant_catalog_summary,
    yearly_metrics_table,
)
from metrics import compute_performance_metrics, compute_policy_diagnostics


V12_LAMBDAS = list(V11_LAMBDAS)
V12_RISK_SCALE = 4.0
V12_INTERPOLATION_LAMBDAS = [0.075, 0.15, 0.3, 0.75, 1.5, 3.0, 7.5, 15.0]
V12_OUTPUT_DIR = Path("data/outputs/frontier_recovery_v12")
V12_SCREEN_DATES = ("2019-01-02", "2019-12-31")
V12_CONFIRMATION_DATES = ("2020-01-02", "2021-12-30")
V12_TEST_DATES = ("2022-01-03", "2024-12-31")


def v12_teacher_config() -> dict[str, Any]:
    return {
        "strategies": ["factor_utility"],
        "expanded_strategy_variants": True,
        "factor_utility_lambdas": list(V12_LAMBDAS),
        "factor_utility_risk_scale": V12_RISK_SCALE,
        "factor_utility_base_variants": [
            {"max_equity_weight": 0.04, "cash_cap": 0.95, "rebalance": 21},
            {"max_equity_weight": 0.08, "cash_cap": 0.95, "rebalance": 21},
            {"max_equity_weight": 0.12, "cash_cap": 0.95, "rebalance": 21},
        ],
        "factor_utility_optimizer_iterations": 50,
        "factor_utility_optimizer_tolerance": 2e-6,
        "ex_ante_estimator": {
            "enabled": True,
            "lookback": 126,
            "min_periods": 63,
            "annualization": 252.0,
            "return_shrinkage": 0.35,
            "expected_return_prior": 0.06,
            "expected_return_floor": -0.25,
            "expected_return_ceiling": 0.50,
            "default_volatility": 0.20,
            "minimum_idiosyncratic_variance": 1e-4,
            "beta_clip": 3.0,
            "include_in_state": True,
        },
        "lambda_label_mode": "variant_risk_aversion",
        "objective_lambda_values": list(V12_LAMBDAS),
        "objective_window": 126,
        "objective_risk_measure": "variance",
        "lambda_teacher_ensemble": {"enabled": False},
        "max_trajectories": None,
        "action_storage_dtype": "float16",
        "store_action_masks": False,
        "rtg_segment_end_dates": ["2017-09-29", "2018-12-31"],
    }


def _v12_loss() -> dict[str, Any]:
    return {
        "surrogate": 0.05,
        "active_share": 0.65,
        "distribution": 0.30,
        "entropy": 0.0,
        "label_smoothing": 0.0,
        "huber_beta": 0.01,
        # The old one-day objective remains available but is disabled in V12.
        "portfolio_objective": {"enabled": False},
        "ex_ante_objective": {
            "enabled": True,
            "lambda_scale": V12_RISK_SCALE,
            "utility_regret_weight": 0.30,
            "return_tracking_weight": 0.05,
            "risk_tracking_weight": 0.15,
            "return_huber_beta": 0.02,
            "risk_huber_beta": 0.005,
        },
    }


def _v12_control(enabled: bool = True) -> dict[str, Any]:
    return {
        "enabled": bool(enabled),
        "low_lambda": min(V12_LAMBDAS),
        "high_lambda": max(V12_LAMBDAS),
        "pair_sampling": "random_ordered_grid",
        "lambda_grid": list(V12_LAMBDAS),
        "deterministic_pair": True,
        "risk_source": "ex_ante_factor",
        "normalize_concentration": False,
        "every_batches": 4,
        "scale_sparse_updates": True,
        "evaluate_during_validation": True,
        "weight": 0.20,
        "risk_margin": 0.0,
        "risk_reduction_fraction": 0.10,
        "min_action_l1": 0.12,
        "risk_weights": {
            "downside": 0.0,
            "second_moment": 1.0,
            "concentration": 0.0,
            "turnover": 0.0,
        },
        "risk_order_weight": 1.0,
        "turnover_order_weight": 0.0,
        "concentration_order_weight": 0.0,
        "return_order_weight": 0.40,
        "separation_weight": 0.25,
    }


def make_v12_config(
    run_name: str,
    design: str,
    *,
    seeds: list[int] | None = None,
    lambda_control: bool = True,
) -> dict[str, Any]:
    design = str(design).lower()
    if design not in {"token_film", "monotone_mixture"}:
        raise ValueError(f"Unsupported V12 design: {design}")

    config = get_default_config()
    config["seed"] = 42
    config["data"].update(
        {
            "universe": "wrds_sp500_point_in_time_v12",
            "start_date": "2012-01-01",
            "end_date": V12_TEST_DATES[1],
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
    # Trajectories end with validation. No model optimizer window reaches 2019+.
    config["split"] = {
        "train_end_date": "2018-12-31",
        "test_start_date": V12_TEST_DATES[0],
    }
    config["trajectories"] = v12_teacher_config()
    config["model"].update(
        {
            "architecture": "asset_level",
            "context_length": 20,
            "hidden_size": 80,
            "n_layer": 2,
            "n_head": 4,
            "ffn_multiplier": 2.0,
            "dropout": 0.08,
            "max_timestep": 4096,
            "condition_on_rtg": True,
            "lambda_conditioning": design,
            "frontier_lambda_low": min(V12_LAMBDAS),
            "frontier_lambda_high": max(V12_LAMBDAS),
            "frontier_alpha_power": 1.0,
        }
    )
    config["dataset"] = {"sample_stride": 5}

    epochs = 35 if design == "token_film" else 40
    max_batches = 35 if design == "token_film" else 40
    config["train"].update(
        {
            "batch_size": 16,
            "validation_batch_size": 32,
            "epochs": epochs,
            "max_train_batches": max_batches,
            "validation_every_epochs": 5,
            "validation_max_batches": 20,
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
            "loss_weights": _v12_loss(),
            "loss_curriculum": {"enabled": False},
            "lambda_control": _v12_control(enabled=lambda_control),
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
                    "active_share_loss": 0.50,
                    "distribution_loss": 0.25,
                    "ex_ante_utility_regret": 0.20,
                    "lambda_control_penalty": 0.05 if lambda_control else 0.0,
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
                "increase_patience": 2,
                "min_delta": 5e-5,
                "min_epochs": 15,
            },
            # Never inspect a future backtest while choosing a checkpoint.
            "on_the_fly_test": {"enabled": False, "include_epoch_zero": False},
        }
    )
    config["backtest"].update(
        {
            "target_rtg_mode": "wealth_multiple",
            "target_wealth_multiple": 1.3,
            "batch_lambda_grid": True,
            "save_all_lambda_weights": True,
            "lambda_values": list(V12_LAMBDAS),
            "benchmark_strategies": ["equal_weight"],
            "evaluation_start_date": V12_SCREEN_DATES[0],
            "evaluation_end_date": V12_SCREEN_DATES[1],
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
            "output_dir": str(V12_OUTPUT_DIR),
            "run_name": run_name,
        }
    )
    return config


def protocol_manifest() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"stage": "asset selection", "start": "2012-01-01", "end": "2017-06-30", "used_for": "coverage-only universe selection"},
            {"stage": "optimizer training", "start": "2012-01-01", "end": "before 2018 minus 63 sessions", "used_for": "gradient updates"},
            {"stage": "checkpoint validation", "start": "2018-01-01", "end": "2018-12-31", "used_for": "early stopping only"},
            {"stage": "design screen", "start": V12_SCREEN_DATES[0], "end": V12_SCREEN_DATES[1], "used_for": "choose one architecture"},
            {"stage": "multi-seed confirmation", "start": V12_CONFIRMATION_DATES[0], "end": V12_CONFIRMATION_DATES[1], "used_for": "prospective gate"},
            {"stage": "locked model-OOS test", "start": V12_TEST_DATES[0], "end": V12_TEST_DATES[1], "used_for": "opened only after confirmation passes"},
        ]
    )


def audit_chronology(prepared: dict[str, Any], config: dict[str, Any]) -> pd.DataFrame:
    dataset = prepared["dataset"]
    train_loader, val_loader = build_masked_dataloaders(dataset, config["train"], int(config["seed"]))

    def subset_dates(loader: Any) -> pd.DatetimeIndex:
        sample_positions = list(loader.dataset.indices)
        endpoints = [dataset.samples[int(position)][1] for position in sample_positions]
        return pd.DatetimeIndex(dataset.dates[np.asarray(endpoints, dtype=int)])

    train_dates = subset_dates(train_loader)
    val_dates = subset_dates(val_loader)
    rows = pd.DataFrame(
        [
            {"partition": "train", "first_date": train_dates.min(), "last_date": train_dates.max(), "windows": len(train_dates)},
            {"partition": "validation", "first_date": val_dates.min(), "last_date": val_dates.max(), "windows": len(val_dates)},
            {"partition": "screen", "first_date": pd.Timestamp(V12_SCREEN_DATES[0]), "last_date": pd.Timestamp(V12_SCREEN_DATES[1]), "windows": np.nan},
            {"partition": "confirmation", "first_date": pd.Timestamp(V12_CONFIRMATION_DATES[0]), "last_date": pd.Timestamp(V12_CONFIRMATION_DATES[1]), "windows": np.nan},
            {"partition": "test", "first_date": pd.Timestamp(V12_TEST_DATES[0]), "last_date": pd.Timestamp(V12_TEST_DATES[1]), "windows": np.nan},
        ]
    )
    if not train_dates.max() < val_dates.min():
        raise AssertionError("Training must end before checkpoint validation starts.")
    if set(val_dates.year) != {2018}:
        raise AssertionError(f"Expected only 2018 validation windows, found {sorted(set(val_dates.year))}.")
    if not val_dates.max() < pd.Timestamp(V12_SCREEN_DATES[0]):
        raise AssertionError("The design screen overlaps model training or checkpoint validation.")
    if pd.Timestamp(config["split"]["train_end_date"]) >= pd.Timestamp(V12_SCREEN_DATES[0]):
        raise AssertionError("Trajectory generation must end before the design screen.")
    return rows


def portfolio_ex_ante_statistics(
    weights: pd.DataFrame,
    bundle: dict[str, Any],
    lambda_value: float | None,
) -> dict[str, float]:
    dates = pd.DatetimeIndex(bundle["dates"])
    positions = dates.get_indexer(pd.DatetimeIndex(weights.index))
    if bool((positions < 0).any()):
        raise ValueError("Portfolio dates are not present in the ex-ante feature bundle.")
    ordered = weights.reindex(columns=bundle["permnos"], fill_value=0.0).to_numpy(dtype=np.float64)
    mask = np.asarray(bundle["tradable_mask"], dtype=np.float64)[positions]
    ordered *= mask
    ordered /= np.clip(ordered.sum(axis=1, keepdims=True), 1e-12, None)
    expected = np.asarray(bundle["ex_ante_expected_returns"], dtype=np.float64)[positions]
    idio = np.asarray(bundle["ex_ante_idiosyncratic_variance"], dtype=np.float64)[positions]
    beta = np.asarray(bundle["ex_ante_factor_beta"], dtype=np.float64)[positions]
    factor_variance = np.asarray(bundle["ex_ante_factor_variance"], dtype=np.float64)[positions].reshape(-1)
    expected_return = np.sum(ordered * expected, axis=1)
    variance = np.sum(np.square(ordered) * idio, axis=1) + factor_variance * np.square(
        np.sum(ordered * beta, axis=1)
    )
    cash_label = str(bundle.get("cash_asset", {}).get("label", "CASH"))
    cash_weight = ordered[:, bundle["permnos"].index(cash_label)] if cash_label in bundle["permnos"] else np.zeros(len(ordered))
    lam = (
        0.0
        if lambda_value is None or not np.isfinite(lambda_value)
        else V12_RISK_SCALE * float(lambda_value)
    )
    return {
        "ex_ante_expected_return": float(expected_return.mean()),
        "ex_ante_variance": float(variance.mean()),
        "ex_ante_volatility": float(np.sqrt(max(float(variance.mean()), 0.0))),
        "ex_ante_utility": float(np.mean(expected_return - lam * variance)),
        "avg_cash_weight": float(cash_weight.mean()),
        "avg_risky_weight": float(1.0 - cash_weight.mean()),
    }


def ex_ante_evaluation_table(evaluation: dict[str, Any], bundle: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for seed, results in evaluation["results_by_seed"].items():
        for result in results:
            if result["family"] != "lambda_dt":
                continue
            rows.append(
                {
                    "seed": int(seed),
                    "model_name": result["model_name"],
                    "family": result["family"],
                    "lambda_value": float(result["lambda_value"]),
                    **portfolio_ex_ante_statistics(result["weights"], bundle, result["lambda_value"]),
                }
            )
    return pd.DataFrame(rows).sort_values(["seed", "lambda_value"]).reset_index(drop=True)


def aggregate_ex_ante_table(frame: pd.DataFrame) -> pd.DataFrame:
    metrics = [
        "ex_ante_expected_return",
        "ex_ante_variance",
        "ex_ante_volatility",
        "ex_ante_utility",
        "avg_cash_weight",
        "avg_risky_weight",
    ]
    grouped = frame.groupby("lambda_value", dropna=False)[metrics].agg(["mean", "std"]).reset_index()
    grouped.columns = [
        "_".join(str(part) for part in column if str(part)) if isinstance(column, tuple) else str(column)
        for column in grouped.columns
    ]
    return grouped.rename(columns={"lambda_value_": "lambda_value"})


def _pointwise_model_ordering(
    evaluation: dict[str, Any],
    bundle: dict[str, Any],
) -> pd.DataFrame:
    bundle_dates = pd.DatetimeIndex(bundle["dates"])
    rows = []
    for seed, results in evaluation["results_by_seed"].items():
        ordered_results = sorted(
            [result for result in results if result["family"] == "lambda_dt"],
            key=lambda result: float(result["lambda_value"]),
        )
        if len(ordered_results) < 2:
            continue
        common_dates = ordered_results[0]["weights"].index
        positions = bundle_dates.get_indexer(pd.DatetimeIndex(common_dates))
        weights = np.stack(
            [
                result["weights"].reindex(index=common_dates, columns=bundle["permnos"], fill_value=0.0).to_numpy(dtype=np.float64)
                for result in ordered_results
            ],
            axis=0,
        )
        expected = np.asarray(bundle["ex_ante_expected_returns"], dtype=np.float64)[positions]
        idio = np.asarray(bundle["ex_ante_idiosyncratic_variance"], dtype=np.float64)[positions]
        beta = np.asarray(bundle["ex_ante_factor_beta"], dtype=np.float64)[positions]
        factor_variance = np.asarray(bundle["ex_ante_factor_variance"], dtype=np.float64)[positions].reshape(-1)
        expected_by_lambda = np.sum(weights * expected[None, :, :], axis=2)
        risk_by_lambda = np.sum(np.square(weights) * idio[None, :, :], axis=2) + factor_variance[None, :] * np.square(
            np.sum(weights * beta[None, :, :], axis=2)
        )
        rows.append(
            {
                "seed": int(seed),
                "pointwise_ex_ante_return_order_fraction": float(
                    np.mean(np.diff(expected_by_lambda, axis=0) <= 1e-4)
                ),
                "pointwise_ex_ante_risk_order_fraction": float(
                    np.mean(np.diff(risk_by_lambda, axis=0) <= 1e-5)
                ),
            }
        )
    return pd.DataFrame(rows)


def _slice_bundle(bundle: dict[str, Any], start_date: str, end_date: str) -> dict[str, Any]:
    dates = pd.DatetimeIndex(bundle["dates"])
    selected = np.flatnonzero((dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date)))
    if len(selected) == 0:
        raise ValueError(f"No observations between {start_date} and {end_date}.")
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
            sliced[key] = dates[selected] if key == "dates" else bundle[key][selected]
    sliced.pop("_factor_utility_weights_cache", None)
    return sliced


def teacher_period_table(
    config: dict[str, Any],
    bundle: dict[str, Any],
    start_date: str,
    end_date: str,
) -> tuple[pd.DataFrame, dict[str, float]]:
    sliced = _slice_bundle(bundle, start_date, end_date)
    catalog = build_strategy_variant_catalog(config["trajectories"])
    rolling = _rolling_arrays(sliced, [126])
    rows = []
    endpoint_weights: dict[tuple[float, float, int], dict[float, np.ndarray]] = {}
    for strategy_name, variant in catalog:
        weights = _weights_for_strategy(strategy_name, variant, sliced, rolling)
        rewards = np.sum(weights * sliced["forward_returns"], axis=1)
        weight_frame = pd.DataFrame(weights, index=sliced["dates"], columns=sliced["permnos"])
        lambda_value = float(variant["risk_aversion"])
        base_key = (
            float(variant.get("max_equity_weight", 0.08)),
            float(variant.get("cash_cap", 0.95)),
            int(variant.get("rebalance", 21)),
        )
        endpoint_weights.setdefault(base_key, {})[lambda_value] = weights
        rows.append(
            {
                "lambda_value": lambda_value,
                "max_equity_weight": base_key[0],
                "cash_cap": base_key[1],
                "rebalance": base_key[2],
                **compute_performance_metrics(pd.Series(rewards, index=sliced["dates"])),
                **compute_policy_diagnostics(weight_frame),
                **portfolio_ex_ante_statistics(weight_frame, sliced, lambda_value),
            }
        )
    frame = pd.DataFrame(rows).sort_values(["lambda_value", "max_equity_weight"])
    summary = frame.groupby("lambda_value").agg(["mean", "std"]).reset_index()
    summary.columns = [
        "_".join(str(part) for part in column if str(part)) if isinstance(column, tuple) else str(column)
        for column in summary.columns
    ]
    summary = summary.rename(columns={"lambda_value_": "lambda_value"})
    action_l1 = [
        float(np.abs(by_lambda[min(V12_LAMBDAS)] - by_lambda[max(V12_LAMBDAS)]).sum(axis=1).mean())
        for by_lambda in endpoint_weights.values()
    ]
    endpoint = _teacher_endpoint(summary, float(np.mean(action_l1)))
    pointwise_return_order = []
    pointwise_risk_order = []
    expected = np.asarray(sliced["ex_ante_expected_returns"], dtype=np.float64)
    idio = np.asarray(sliced["ex_ante_idiosyncratic_variance"], dtype=np.float64)
    beta = np.asarray(sliced["ex_ante_factor_beta"], dtype=np.float64)
    factor_variance = np.asarray(sliced["ex_ante_factor_variance"], dtype=np.float64).reshape(-1)
    for base_key, by_lambda in endpoint_weights.items():
        rebalance = int(base_key[2])
        selected_steps = np.arange(0, len(sliced["dates"]), rebalance, dtype=int)
        ordered_weights = np.stack([by_lambda[value][selected_steps] for value in sorted(by_lambda)], axis=0)
        expected_by_lambda = np.sum(ordered_weights * expected[selected_steps][None, :, :], axis=2)
        risk_by_lambda = np.sum(
            np.square(ordered_weights) * idio[selected_steps][None, :, :],
            axis=2,
        ) + factor_variance[selected_steps][None, :] * np.square(
            np.sum(ordered_weights * beta[selected_steps][None, :, :], axis=2)
        )
        pointwise_return_order.extend((np.diff(expected_by_lambda, axis=0) <= 1e-4).reshape(-1).tolist())
        pointwise_risk_order.extend((np.diff(risk_by_lambda, axis=0) <= 1e-5).reshape(-1).tolist())
    endpoint["pointwise_return_order_fraction"] = float(np.mean(pointwise_return_order))
    endpoint["pointwise_risk_order_fraction"] = float(np.mean(pointwise_risk_order))
    return summary, endpoint


def _teacher_endpoint(summary: pd.DataFrame, action_l1: float) -> dict[str, float]:
    ordered = summary.sort_values("lambda_value")
    low, high = ordered.iloc[0], ordered.iloc[-1]
    return {
        "return_delta": float(high["annualized_return_mean"] - low["annualized_return_mean"]),
        "volatility_delta": float(high["annualized_volatility_mean"] - low["annualized_volatility_mean"]),
        "downside_delta": float(high["downside_deviation_mean"] - low["downside_deviation_mean"]),
        "ex_ante_return_delta": float(high["ex_ante_expected_return_mean"] - low["ex_ante_expected_return_mean"]),
        "ex_ante_volatility_delta": float(high["ex_ante_volatility_mean"] - low["ex_ante_volatility_mean"]),
        "cash_weight_delta": float(high["avg_cash_weight_mean"] - low["avg_cash_weight_mean"]),
        "endpoint_action_l1": float(action_l1),
        "ex_ante_return_spearman": float(ordered["lambda_value"].corr(ordered["ex_ante_expected_return_mean"], method="spearman")),
        "ex_ante_volatility_spearman": float(ordered["lambda_value"].corr(ordered["ex_ante_volatility_mean"], method="spearman")),
    }


def teacher_gate(endpoint: dict[str, float]) -> tuple[bool, pd.DataFrame]:
    checks = {
        "expected_return_decreases": endpoint["ex_ante_return_delta"] <= -0.01,
        "expected_volatility_decreases": endpoint["ex_ante_volatility_delta"] <= -0.015,
        "expected_return_is_monotone": endpoint["ex_ante_return_spearman"] <= -0.90,
        "expected_volatility_is_monotone": endpoint["ex_ante_volatility_spearman"] <= -0.90,
        "cash_sleeve_responds": endpoint["cash_weight_delta"] >= 0.10,
        "teacher_actions_are_separated": endpoint["endpoint_action_l1"] >= 0.30,
        "pointwise_expected_return_order": endpoint["pointwise_return_order_fraction"] >= 0.95,
        "pointwise_risk_order": endpoint["pointwise_risk_order_fraction"] >= 0.95,
    }
    table = pd.DataFrame([{"stage": "teacher", "check": key, "passed": bool(value)} for key, value in checks.items()])
    return bool(all(checks.values())), table


def frontier_evidence(
    name: str,
    evaluation: dict[str, Any],
    bundle: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    realized = endpoint_summary(name, evaluation)
    ex_ante = ex_ante_evaluation_table(evaluation, bundle)
    summary = aggregate_ex_ante_table(ex_ante)
    low, high = summary.sort_values("lambda_value").iloc[[0, -1]].to_dict("records")
    realized.update(
        {
            "ex_ante_return_delta": float(high["ex_ante_expected_return_mean"] - low["ex_ante_expected_return_mean"]),
            "ex_ante_volatility_delta": float(high["ex_ante_volatility_mean"] - low["ex_ante_volatility_mean"]),
            "cash_weight_delta": float(high["avg_cash_weight_mean"] - low["avg_cash_weight_mean"]),
            "ex_ante_return_spearman": float(summary["lambda_value"].corr(summary["ex_ante_expected_return_mean"], method="spearman")),
            "ex_ante_volatility_spearman": float(summary["lambda_value"].corr(summary["ex_ante_volatility_mean"], method="spearman")),
        }
    )
    seed_directions = []
    for _, frame in ex_ante.groupby("seed"):
        frame = frame.sort_values("lambda_value")
        seed_directions.append(
            {
                "return": float(frame.iloc[-1]["ex_ante_expected_return"] - frame.iloc[0]["ex_ante_expected_return"]),
                "volatility": float(frame.iloc[-1]["ex_ante_volatility"] - frame.iloc[0]["ex_ante_volatility"]),
                "cash": float(frame.iloc[-1]["avg_cash_weight"] - frame.iloc[0]["avg_cash_weight"]),
            }
        )
    realized["ex_ante_return_direction_seed_fraction"] = float(np.mean([row["return"] < 0.0 for row in seed_directions]))
    realized["ex_ante_volatility_direction_seed_fraction"] = float(np.mean([row["volatility"] < 0.0 for row in seed_directions]))
    realized["cash_direction_seed_fraction"] = float(np.mean([row["cash"] > 0.0 for row in seed_directions]))
    pointwise = _pointwise_model_ordering(evaluation, bundle)
    realized["pointwise_ex_ante_return_order_fraction"] = float(
        pointwise["pointwise_ex_ante_return_order_fraction"].mean()
    )
    realized["pointwise_ex_ante_risk_order_fraction"] = float(
        pointwise["pointwise_ex_ante_risk_order_fraction"].mean()
    )
    return realized, ex_ante, summary


def model_frontier_gate(evidence: dict[str, Any], stage: str) -> tuple[bool, pd.DataFrame]:
    confirmation = str(stage).lower() == "confirmation"
    seed_fraction = 2.0 / 3.0 if confirmation else 1.0
    checks = {
        "expected_return_decreases": evidence["ex_ante_return_delta"] <= (-0.010 if confirmation else -0.005),
        "expected_volatility_decreases": evidence["ex_ante_volatility_delta"] <= (-0.010 if confirmation else -0.005),
        "expected_return_is_monotone": evidence["ex_ante_return_spearman"] <= -0.80,
        "expected_volatility_is_monotone": evidence["ex_ante_volatility_spearman"] <= -0.80,
        "realized_volatility_decreases": evidence["volatility_delta"] <= (-0.003 if confirmation else 0.0),
        "realized_volatility_is_monotone": evidence["volatility_spearman"] <= (-0.70 if confirmation else -0.60),
        "realized_downside_is_monotone": evidence["downside_spearman"] <= (-0.70 if confirmation else -0.60),
        "realized_downside_does_not_increase": evidence["downside_delta"] <= (0.0 if confirmation else 0.003),
        "actions_are_separated": evidence["endpoint_action_l1"] >= (0.15 if confirmation else 0.10),
        "cash_sleeve_responds": evidence["cash_weight_delta"] >= 0.05,
        "pointwise_expected_return_order": evidence["pointwise_ex_ante_return_order_fraction"] >= 0.90,
        "pointwise_expected_risk_order": evidence["pointwise_ex_ante_risk_order_fraction"] >= 0.90,
        "seed_consistent_expected_return": evidence["ex_ante_return_direction_seed_fraction"] >= seed_fraction,
        "seed_consistent_expected_volatility": evidence["ex_ante_volatility_direction_seed_fraction"] >= seed_fraction,
        "seed_consistent_realized_volatility": evidence["volatility_direction_seed_fraction"] >= seed_fraction,
    }
    table = pd.DataFrame(
        [{"stage": str(stage), "check": key, "passed": bool(value)} for key, value in checks.items()]
    )
    return bool(all(checks.values())), table


def select_screen_winner(evidence_rows: pd.DataFrame, gates: pd.DataFrame) -> str | None:
    passed = set(gates.loc[gates.groupby("run")["passed"].transform("all"), "run"])
    candidates = evidence_rows[evidence_rows["run"].isin(passed)].copy()
    if candidates.empty:
        return None
    candidates["selection_score"] = (
        -candidates["ex_ante_return_spearman"]
        - candidates["ex_ante_volatility_spearman"]
        - candidates["volatility_spearman"]
        + np.minimum(candidates["endpoint_action_l1"], 1.0)
    )
    return str(candidates.sort_values(["selection_score", "run"], ascending=[False, True]).iloc[0]["run"])


def freeze_candidate_manifest(
    candidate: str,
    config: dict[str, Any],
    confirmation_gate: pd.DataFrame,
) -> dict[str, Any]:
    payload = {
        "candidate": str(candidate),
        "config": deepcopy(config),
        "lambda_grid": list(V12_LAMBDAS),
        "test_start": V12_TEST_DATES[0],
        "test_end": V12_TEST_DATES[1],
        "confirmation_gate_passed": bool(confirmation_gate["passed"].all()),
        "confirmation_gate": confirmation_gate.to_dict("records"),
        "research_holdout_note": (
            "Model parameters are out-of-time for 2022-2024. Prior project iterations have inspected "
            "this calendar period, so a publication still needs a newly frozen 2025+ researcher holdout."
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    payload["sha256"] = hashlib.sha256(encoded).hexdigest()
    V12_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = V12_OUTPUT_DIR / "frozen_candidate_manifest.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def evaluate_interpolation_grid(
    study: dict[str, Any],
    config: dict[str, Any],
    period_name: str,
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    all_metrics = []
    all_policy = []
    results_by_seed = {}
    for seed, run in study["seed_runs"].items():
        results = backtest_masked_lambda_grid(
            model=run["model"],
            bundle=study["bundle"],
            normalizer=run["dataset"].normalizer,
            config=config,
            start_date=start_date,
            end_date=end_date,
            device=torch.device(run["device"]),
            lambda_values=V12_INTERPOLATION_LAMBDAS,
            family="lambda_dt",
            model_name_prefix="lambda_dt_unseen",
        )
        metrics, policy = results_to_tables(results)
        metrics.insert(0, "seed", int(seed))
        policy.insert(0, "seed", int(seed))
        all_metrics.append(metrics)
        all_policy.append(policy)
        results_by_seed[int(seed)] = results
    metrics = pd.concat(all_metrics, ignore_index=True)
    policy = pd.concat(all_policy, ignore_index=True)
    return {
        "period_name": period_name,
        "start_date": start_date,
        "end_date": end_date,
        "all_metrics": metrics,
        "all_policy_diagnostics": policy,
        "summary_metrics": aggregate_table(metrics),
        "summary_policy_diagnostics": aggregate_table(policy),
        "yearly_metrics": pd.DataFrame(),
        "results_by_seed": results_by_seed,
    }


def plot_v12_frontier(
    evaluation: dict[str, Any],
    ex_ante_summary: pd.DataFrame,
    title: str,
    output_path: str | Path,
    teacher_summary: pd.DataFrame | None = None,
) -> None:
    metrics = evaluation["summary_metrics"].query("family == 'lambda_dt'").sort_values("lambda_value")
    policy = evaluation["summary_policy_diagnostics"].query("family == 'lambda_dt'").sort_values("lambda_value")
    figure, axes = plt.subplots(1, 6, figsize=(31, 4.2))
    axes[0].plot(metrics["annualized_volatility_mean"], metrics["annualized_return_mean"], marker="o", linewidth=2.2)
    for index in [0, len(metrics) // 2, len(metrics) - 1]:
        row = metrics.iloc[index]
        axes[0].annotate(f"lambda={row['lambda_value']:g}", (row["annualized_volatility_mean"], row["annualized_return_mean"]), fontsize=8)
    axes[0].set(xlabel="Realized annual volatility", ylabel="Realized annual return", title="Out-of-time risk-return")

    panels = [
        (metrics, "annualized_return_mean", "Realized return"),
        (metrics, "annualized_volatility_mean", "Realized volatility"),
        (ex_ante_summary, "ex_ante_expected_return_mean", "Ex-ante expected return"),
        (ex_ante_summary, "ex_ante_volatility_mean", "Ex-ante volatility"),
        (ex_ante_summary, "avg_cash_weight_mean", "Cash allocation"),
    ]
    teacher_columns = [
        "annualized_return_mean",
        "annualized_volatility_mean",
        "ex_ante_expected_return_mean",
        "ex_ante_volatility_mean",
        "avg_cash_weight_mean",
    ]
    for axis, (frame, column, panel_title), teacher_column in zip(axes[1:], panels, teacher_columns):
        axis.plot(frame["lambda_value"], frame[column], marker="o", linewidth=2.2, label="lambda-DT")
        std_column = column.replace("_mean", "_std")
        if std_column in frame and frame[std_column].notna().any():
            center = frame[column].to_numpy(dtype=float)
            spread = frame[std_column].fillna(0.0).to_numpy(dtype=float)
            axis.fill_between(frame["lambda_value"], center - spread, center + spread, alpha=0.15)
        if teacher_summary is not None and teacher_column in teacher_summary:
            axis.plot(
                teacher_summary["lambda_value"],
                teacher_summary[teacher_column],
                marker="s",
                linestyle="--",
                alpha=0.70,
                label="teacher",
            )
        axis.set_xscale("log")
        axis.set(xlabel="lambda", title=panel_title)
        axis.legend(fontsize=7)
    for axis in axes:
        axis.grid(alpha=0.25)
    figure.suptitle(title, y=1.03)
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()


def plot_v12_training_diagnostics(
    studies: dict[str, dict[str, Any]],
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, study in studies.items():
        figure, axes = plt.subplots(1, 5, figsize=(27, 4))
        for seed, run in study["seed_runs"].items():
            history = pd.DataFrame(run["history"])
            validation = history[history["val_selection_score"].notna()]
            axes[0].plot(history["epoch"], history["train_selection_score"], alpha=0.75, label=f"seed {seed} train")
            axes[0].plot(validation["epoch"], validation["val_selection_score"], marker="o", linestyle="--", alpha=0.75, label=f"seed {seed} val")
            for axis, metric, title in [
                (axes[1], "active_share_loss", "Active-share imitation"),
                (axes[2], "ex_ante_utility_regret", "Ex-ante utility regret"),
                (axes[3], "lambda_control_action_l1", "Lambda action separation"),
            ]:
                for prefix, linestyle in [("train", "-"), ("val", "--")]:
                    column = f"{prefix}_{metric}"
                    if column in history:
                        frame = history[history[column].notna()]
                        axis.plot(frame["epoch"], frame[column], linestyle=linestyle, alpha=0.75, label=f"seed {seed} {prefix}")
                axis.set_title(title)
            axes[4].plot(history["epoch"], history["learning_rate"], alpha=0.75, label=f"seed {seed}")
        axes[0].set_title(f"{name}: checkpoint objective")
        axes[4].set_title("Learning rate")
        for axis in axes:
            axis.set_xlabel("epoch")
            axis.grid(alpha=0.25)
            handles, _ = axis.get_legend_handles_labels()
            if handles:
                axis.legend(fontsize=6)
        plt.tight_layout()
        figure.savefig(output_dir / f"{name}_training_diagnostics.png", dpi=180, bbox_inches="tight")
        plt.show()


def run_v12_study(config: dict[str, Any], experiment_name: str, model_type: str = "lambda") -> dict[str, Any]:
    return run_masked_full_universe_study(config, experiment_name, model_type)


def standard_baseline_config(selected_config: dict[str, Any], seeds: list[int] | None = None) -> dict[str, Any]:
    config = deepcopy(selected_config)
    config["study"]["run_name"] = "B0_standard_dt_exact_config"
    config["study"]["seeds"] = [42] if seeds is None else list(seeds)
    config["train"]["lambda_control"] = _v12_control(enabled=False)
    config["train"]["checkpoint_selection"]["terms"]["lambda_control_penalty"] = 0.0
    return config


__all__ = [
    "V12_CONFIRMATION_DATES",
    "V12_INTERPOLATION_LAMBDAS",
    "V12_LAMBDAS",
    "V12_OUTPUT_DIR",
    "V12_RISK_SCALE",
    "V12_SCREEN_DATES",
    "V12_TEST_DATES",
    "aggregate_ex_ante_table",
    "audit_chronology",
    "evaluate_interpolation_grid",
    "evaluate_study_period",
    "ex_ante_evaluation_table",
    "freeze_candidate_manifest",
    "frontier_evidence",
    "make_v12_config",
    "model_frontier_gate",
    "paired_endpoint_block_bootstrap",
    "plot_v11_training_diagnostics",
    "plot_v12_frontier",
    "plot_v12_training_diagnostics",
    "prepare_masked_full_universe_data",
    "protocol_manifest",
    "run_v12_study",
    "select_screen_winner",
    "standard_baseline_config",
    "strategy_variant_catalog_summary",
    "teacher_gate",
    "teacher_period_table",
]

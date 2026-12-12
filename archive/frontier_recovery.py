from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from experiment_config import get_default_config
from masked_full_universe import (
    AssetLevelMaskedLambdaDecisionTransformer,
    aggregate_table,
    backtest_masked_lambda_grid,
    backtest_masked_model,
    backtest_reference_strategy,
    build_strategy_variant_catalog,
    lambda_monotonicity,
    masked_action_loss_components,
    results_to_tables,
    yearly_metrics_table,
)


V11_LAMBDAS = [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
V11_OUTPUT_DIR = Path("data/outputs/frontier_recovery_v11")
V11_PROBE_DATES = ("2019-01-02", "2019-12-31")
V11_VALIDATION_DATES = ("2020-01-02", "2021-12-30")
V11_TEST_DATES = ("2022-01-03", "2024-12-31")


def v11_teacher_config() -> dict[str, Any]:
    return {
        "strategies": ["utility_frontier"],
        "expanded_strategy_variants": True,
        "utility_windows": [20, 40],
        "utility_top_ks": [25, 50, 100, 200],
        "utility_lambdas": list(V11_LAMBDAS),
        "utility_risk_measures": ["downside"],
        "utility_temperatures": [1.0, 2.0, 3.0],
        "lambda_label_mode": "variant_risk_aversion",
        "objective_lambda_values": list(V11_LAMBDAS),
        "objective_window": 60,
        "objective_risk_measure": "downside",
        "lambda_teacher_ensemble": {
            "enabled": True,
            "minimum_members": 12,
            "method": "mean",
        },
        "max_trajectories": None,
        "action_storage_dtype": "float16",
        "store_action_masks": False,
        "rtg_segment_end_dates": [
            "2017-09-29",
            "2018-12-31",
            "2019-12-31",
            "2021-12-30",
        ],
    }


def _legacy_loss() -> dict[str, Any]:
    return {
        "surrogate": 0.30,
        "active_share": 0.0,
        "distribution": 0.55,
        "entropy": 0.04,
        "label_smoothing": 0.05,
        "huber_beta": 0.01,
        "portfolio_objective": {
            "enabled": True,
            "annualization": 252.0,
            "return_weight": 0.006,
            "downside_weight": 0.040,
            "second_moment_weight": 0.0,
            "turnover_weight": 0.020,
            "concentration_weight": 0.015,
        },
    }


def _transfer_loss() -> dict[str, Any]:
    return {
        "surrogate": 0.05,
        "active_share": 0.55,
        "distribution": 0.40,
        "entropy": 0.0,
        "label_smoothing": 0.0,
        "huber_beta": 0.01,
        "portfolio_objective": {
            "enabled": True,
            "annualization": 252.0,
            "return_weight": 0.003,
            "downside_weight": 0.080,
            "second_moment_weight": 0.100,
            "turnover_weight": 0.005,
            "concentration_weight": 0.0,
            "lambda_conditioned_risk": True,
            "lambda_mapping": "log_linear",
            "lambda_low": min(V11_LAMBDAS),
            "lambda_high": max(V11_LAMBDAS),
            "lambda_min_multiplier": 0.25,
            "lambda_max_multiplier": 4.0,
            "lambda_weight_concentration": False,
        },
    }


def _legacy_control() -> dict[str, Any]:
    return {
        "enabled": True,
        "low_lambda": min(V11_LAMBDAS),
        "high_lambda": max(V11_LAMBDAS),
        "pair_sampling": "endpoints",
        "lambda_grid": list(V11_LAMBDAS),
        "deterministic_pair": True,
        "normalize_concentration": False,
        "every_batches": 4,
        "scale_sparse_updates": True,
        "evaluate_during_validation": True,
        "weight": 0.08,
        "risk_margin": 0.0,
        "risk_reduction_fraction": 0.0,
        "min_action_l1": 0.05,
        "risk_weights": {
            "downside": 1.0,
            "second_moment": 0.25,
            "concentration": 0.10,
            "turnover": 0.05,
        },
        "risk_order_weight": 1.0,
        "turnover_order_weight": 0.50,
        "concentration_order_weight": 0.50,
        "return_order_weight": 0.05,
        "separation_weight": 0.10,
    }


def _transfer_control() -> dict[str, Any]:
    return {
        "enabled": True,
        "low_lambda": min(V11_LAMBDAS),
        "high_lambda": max(V11_LAMBDAS),
        "pair_sampling": "endpoints",
        "lambda_grid": list(V11_LAMBDAS),
        "deterministic_pair": True,
        "normalize_concentration": False,
        "every_batches": 4,
        "scale_sparse_updates": True,
        "evaluate_during_validation": True,
        "weight": 0.40,
        "risk_margin": 0.0,
        "risk_reduction_fraction": 0.05,
        "min_action_l1": 0.20,
        "risk_weights": {
            "downside": 1.0,
            "second_moment": 1.0,
            "concentration": 0.0,
            "turnover": 0.0,
        },
        "risk_order_weight": 1.0,
        "turnover_order_weight": 0.0,
        "concentration_order_weight": 0.0,
        "return_order_weight": 0.10,
        "separation_weight": 0.50,
    }


def make_v11_config(
    run_name: str,
    design: str,
    *,
    seeds: list[int] | None = None,
) -> dict[str, Any]:
    design = str(design).lower()
    if design not in {"legacy_token", "transfer_token", "monotone_mixture"}:
        raise ValueError(f"Unsupported V11 design: {design}")

    config = get_default_config()
    config["seed"] = 42
    config["data"].update(
        {
            "universe": "wrds_sp500_point_in_time_v11",
            "start_date": "2012-01-01",
            "end_date": V11_TEST_DATES[1],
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
            "asset_subset_selection_end_date": "2017-09-29",
        }
    )
    config["features"] = {
        "return_lags": [1, 20],
        "volatility_window": 20,
        "moving_average_windows": [20],
    }
    config["split"] = {
        "train_end_date": "2021-12-30",
        "test_start_date": V11_TEST_DATES[0],
    }
    config["trajectories"] = v11_teacher_config()

    is_legacy = design == "legacy_token"
    conditioning = {
        "legacy_token": "token",
        "transfer_token": "token_film",
        "monotone_mixture": "monotone_mixture",
    }[design]
    condition_on_rtg = design != "transfer_token"
    config["model"].update(
        {
            "architecture": "asset_level",
            "context_length": 25,
            "hidden_size": 96,
            "n_layer": 2,
            "n_head": 4,
            "ffn_multiplier": 2.0,
            "dropout": 0.08,
            "max_timestep": 4096,
            "condition_on_rtg": condition_on_rtg,
            "lambda_conditioning": conditioning,
            "frontier_lambda_low": min(V11_LAMBDAS),
            "frontier_lambda_high": max(V11_LAMBDAS),
            "frontier_alpha_power": 1.0,
        }
    )
    config["dataset"] = {"sample_stride": 5}

    # Screens share their exact configuration with confirmation, so a passing
    # seed-42 checkpoint is reused rather than trained a second time.
    epochs = 20 if is_legacy else (30 if design == "transfer_token" else 40)
    max_batches = 50 if is_legacy else (70 if design == "transfer_token" else 80)
    config["train"].update(
        {
            "batch_size": 16,
            "validation_batch_size": 32,
            "epochs": epochs,
            "max_train_batches": max_batches,
            "validation_every_epochs": 5,
            "validation_max_batches": 24,
            "learning_rate": 4e-5,
            "weight_decay": 0.0015,
            "adam_eps": 1e-6,
            "grad_clip_norm": 0.5,
            "validation_fraction": 0.2,
            "validation_split": "year_blocked",
            "validation_years": [2018],
            "validation_embargo_steps": 63,
            "state_noise_std": 0.002,
            "prev_action_dropout_probability": 0.0 if is_legacy else 0.75,
            "rtg_dropout_probability": 0.0 if is_legacy else (0.50 if condition_on_rtg else 0.0),
            "num_workers": 0,
            "device": "auto",
            "progress_every_epochs": 5,
            "loss_weights": _legacy_loss() if is_legacy else _transfer_loss(),
            "loss_curriculum": {"enabled": False},
            "lambda_control": _legacy_control() if is_legacy else _transfer_control(),
            "balanced_sampling": {"enabled": False},
            "checkpoint_selection": {"enabled": False},
            "fixed_objective_log": {
                "enabled": True,
                "include_epoch_zero": True,
                "every_epochs": 5,
                "max_train_batches": 12,
            },
            "lr_scheduler": {
                "type": "reduce_on_plateau",
                "factor": 0.5,
                "patience": 2,
                "min_lr": 1e-6,
            },
            "early_stopping": {
                "enabled": True,
                "monitor": "val_loss",
                "patience": 3,
                "min_delta": 5e-5,
                "min_epochs": 10,
            },
            "on_the_fly_test": {"enabled": False, "include_epoch_zero": False},
        }
    )
    config["backtest"].update(
        {
            "target_rtg_mode": "wealth_multiple" if condition_on_rtg else "constant_zero",
            "target_wealth_multiple": 1.3,
            "batch_lambda_grid": True,
            "lambda_values": list(V11_LAMBDAS),
            "benchmark_strategies": ["equal_weight"],
            "evaluation_start_date": V11_PROBE_DATES[0],
            "evaluation_end_date": V11_PROBE_DATES[1],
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
            "output_dir": str(V11_OUTPUT_DIR),
            "run_name": run_name,
        }
    )
    return config


def teacher_source_count(config: dict[str, Any]) -> int:
    return len(build_strategy_variant_catalog(config["trajectories"]))


def teacher_frontier_table(
    prepared_data: dict[str, Any],
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    trajectories = prepared_data["trajectories"]
    bundle = prepared_data["train_bundle"]
    dates = pd.DatetimeIndex(bundle["dates"])
    selected = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    rows = []
    for trajectory in trajectories:
        labels = np.asarray(trajectory["lambdas"], dtype=np.float32)
        lambda_value = float(np.nanmedian(labels))
        returns = pd.Series(np.asarray(trajectory["rewards"], dtype=float)[selected], index=dates[selected])
        weights = pd.DataFrame(
            np.asarray(trajectory["actions"], dtype=np.float32)[selected],
            index=dates[selected],
            columns=bundle["permnos"],
        )
        from metrics import compute_performance_metrics, compute_policy_diagnostics

        rows.append(
            {
                "lambda_value": lambda_value,
                "source_teacher_count": int(trajectory.get("source_teacher_count", 1)),
                **compute_performance_metrics(returns),
                **compute_policy_diagnostics(weights),
            }
        )
    return pd.DataFrame(rows).sort_values("lambda_value").reset_index(drop=True)


def teacher_endpoint_action_l1(
    prepared_data: dict[str, Any],
    start_date: str | None = None,
    end_date: str | None = None,
) -> float:
    trajectories = sorted(
        prepared_data["trajectories"],
        key=lambda trajectory: float(np.nanmedian(trajectory["lambdas"])),
    )
    low = np.asarray(trajectories[0]["actions"], dtype=np.float32)
    high = np.asarray(trajectories[-1]["actions"], dtype=np.float32)
    if start_date is not None or end_date is not None:
        dates = pd.DatetimeIndex(prepared_data["train_bundle"]["dates"])
        selected = np.ones(len(dates), dtype=bool)
        if start_date is not None:
            selected &= dates >= pd.Timestamp(start_date)
        if end_date is not None:
            selected &= dates <= pd.Timestamp(end_date)
        low = low[selected]
        high = high[selected]
    if len(low) == 0:
        raise ValueError("Teacher action-separation period contains no observations.")
    return float(np.abs(low - high).sum(axis=1).mean())


def evaluate_study_period(
    study: dict[str, Any],
    config: dict[str, Any],
    period_name: str,
    start_date: str,
    end_date: str,
    output_dir: str | Path,
) -> dict[str, Any]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    all_metrics = []
    all_policy = []
    all_yearly = []
    results_by_seed = {}
    bundle = study["bundle"]

    for seed, run in study["seed_runs"].items():
        required = ["model", "dataset"]
        missing = [key for key in required if key not in run]
        if missing:
            raise RuntimeError(
                f"Seed {seed} was compacted and cannot be reevaluated; missing {missing}. "
                "Set retain_training_artifacts=True."
            )
        device = torch.device(run["device"])
        model = run["model"]
        normalizer = run["dataset"].normalizer
        if bool(config["backtest"].get("batch_lambda_grid", False)):
            results = backtest_masked_lambda_grid(
                model=model,
                bundle=bundle,
                normalizer=normalizer,
                config=config,
                start_date=start_date,
                end_date=end_date,
                device=device,
                lambda_values=V11_LAMBDAS,
                family="lambda_dt",
                model_name_prefix="lambda_dt",
            )
        else:
            results = [
                backtest_masked_model(
                    model=model,
                    bundle=bundle,
                    normalizer=normalizer,
                    config=config,
                    start_date=start_date,
                    end_date=end_date,
                    device=device,
                    model_name=f"lambda_dt_{lambda_value}",
                    family="lambda_dt",
                    lambda_value=float(lambda_value),
                )
                for lambda_value in V11_LAMBDAS
            ]
        results.append(
            backtest_reference_strategy(
                strategy_name="equal_weight",
                variant={},
                bundle=bundle,
                config=config,
                start_date=start_date,
                end_date=end_date,
            )
        )
        metrics, policy = results_to_tables(results)
        yearly = yearly_metrics_table(results)
        metrics.insert(0, "seed", int(seed))
        policy.insert(0, "seed", int(seed))
        yearly.insert(0, "seed", int(seed))
        all_metrics.append(metrics)
        all_policy.append(policy)
        all_yearly.append(yearly)
        results_by_seed[int(seed)] = results

        seed_dir = output_dir / f"seed_{int(seed)}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        pd.concat(
            [result["daily_returns"].rename(result["model_name"]) for result in results],
            axis=1,
        ).to_csv(seed_dir / "backtest_returns.csv")
        lambda_results = [result for result in results if result["family"] == "lambda_dt"]
        weight_results = (
            lambda_results
            if bool(config["backtest"].get("save_all_lambda_weights", False))
            else (lambda_results[0], lambda_results[-1])
        )
        for result in weight_results:
            lambda_text = str(result["lambda_value"]).replace(".", "p")
            result["weights"].rename_axis("date").to_csv(
                seed_dir / f"weights_lambda_{lambda_text}.csv.gz",
                compression="gzip",
            )

    metrics_frame = pd.concat(all_metrics, ignore_index=True)
    policy_frame = pd.concat(all_policy, ignore_index=True)
    yearly_frame = pd.concat(all_yearly, ignore_index=True)
    summary_metrics = aggregate_table(metrics_frame)
    summary_policy = aggregate_table(policy_frame)
    monotonicity = lambda_monotonicity(summary_metrics, summary_policy)
    metrics_frame.to_csv(output_dir / "all_metrics.csv", index=False)
    policy_frame.to_csv(output_dir / "all_policy_diagnostics.csv", index=False)
    yearly_frame.to_csv(output_dir / "yearly_metrics.csv", index=False)
    summary_metrics.to_csv(output_dir / "summary_metrics.csv", index=False)
    summary_policy.to_csv(output_dir / "summary_policy_diagnostics.csv", index=False)
    monotonicity.to_csv(output_dir / "lambda_monotonicity.csv", index=False)
    return {
        "period_name": period_name,
        "start_date": start_date,
        "end_date": end_date,
        "all_metrics": metrics_frame,
        "all_policy_diagnostics": policy_frame,
        "yearly_metrics": yearly_frame,
        "summary_metrics": summary_metrics,
        "summary_policy_diagnostics": summary_policy,
        "lambda_monotonicity": monotonicity,
        "results_by_seed": results_by_seed,
        "output_dir": output_dir,
    }


def endpoint_summary(name: str, evaluation: dict[str, Any]) -> dict[str, Any]:
    metrics = evaluation["summary_metrics"].query("family == 'lambda_dt'").sort_values("lambda_value")
    policy = evaluation["summary_policy_diagnostics"].query("family == 'lambda_dt'").sort_values("lambda_value")
    low_metrics, high_metrics = metrics.iloc[0], metrics.iloc[-1]
    low_policy, high_policy = policy.iloc[0], policy.iloc[-1]
    action_l1 = []
    for results in evaluation["results_by_seed"].values():
        lambda_results = sorted(
            [result for result in results if result["family"] == "lambda_dt"],
            key=lambda result: float(result["lambda_value"]),
        )
        low_weights, high_weights = lambda_results[0]["weights"].align(lambda_results[-1]["weights"], join="inner")
        action_l1.append(float(np.abs(low_weights.to_numpy() - high_weights.to_numpy()).sum(axis=1).mean()))

    seed_metrics = evaluation["all_metrics"].query("family == 'lambda_dt'")
    seed_directions = []
    for _, frame in seed_metrics.groupby("seed"):
        frame = frame.sort_values("lambda_value")
        seed_directions.append(
            {
                "return": float(frame.iloc[-1]["annualized_return"] - frame.iloc[0]["annualized_return"]),
                "volatility": float(frame.iloc[-1]["annualized_volatility"] - frame.iloc[0]["annualized_volatility"]),
                "downside": float(frame.iloc[-1]["downside_deviation"] - frame.iloc[0]["downside_deviation"]),
            }
        )
    return {
        "run": name,
        "period": evaluation["period_name"],
        "seeds": len(seed_directions),
        "return_delta": float(high_metrics["annualized_return_mean"] - low_metrics["annualized_return_mean"]),
        "volatility_delta": float(
            high_metrics["annualized_volatility_mean"] - low_metrics["annualized_volatility_mean"]
        ),
        "downside_delta": float(high_metrics["downside_deviation_mean"] - low_metrics["downside_deviation_mean"]),
        "drawdown_delta": float(high_metrics["max_drawdown_mean"] - low_metrics["max_drawdown_mean"]),
        "effective_assets_delta": float(
            high_policy["avg_effective_assets_mean"] - low_policy["avg_effective_assets_mean"]
        ),
        "turnover_delta": float(high_policy["avg_turnover_mean"] - low_policy["avg_turnover_mean"]),
        "endpoint_action_l1": float(np.mean(action_l1)),
        "return_spearman": float(metrics["lambda_value"].corr(metrics["annualized_return_mean"], method="spearman")),
        "volatility_spearman": float(
            metrics["lambda_value"].corr(metrics["annualized_volatility_mean"], method="spearman")
        ),
        "downside_spearman": float(
            metrics["lambda_value"].corr(metrics["downside_deviation_mean"], method="spearman")
        ),
        "return_direction_seed_fraction": float(np.mean([row["return"] < 0.0 for row in seed_directions])),
        "volatility_direction_seed_fraction": float(np.mean([row["volatility"] < 0.0 for row in seed_directions])),
        "downside_direction_seed_fraction": float(np.mean([row["downside"] < 0.0 for row in seed_directions])),
    }


def frontier_gate(endpoint: dict[str, Any], stage: str) -> tuple[bool, pd.DataFrame]:
    stage = str(stage).lower()
    if stage == "screen":
        thresholds = {
            "return_delta_max": 0.0100,
            "volatility_delta": -0.0010,
            "downside_delta": -0.0005,
            "volatility_spearman": -0.70,
            "endpoint_action_l1": 0.05,
            "seed_fraction": 1.0,
        }
    else:
        thresholds = {
            "return_delta_max": -0.0010,
            "volatility_delta": -0.0030,
            "downside_delta": -0.0020,
            "volatility_spearman": -0.80,
            "endpoint_action_l1": 0.08,
            "seed_fraction": 2.0 / 3.0,
        }
    checks = {
        "acceptable_return_order": endpoint["return_delta"] <= thresholds["return_delta_max"],
        "lower_volatility_at_high_lambda": endpoint["volatility_delta"] <= thresholds["volatility_delta"],
        "lower_downside_at_high_lambda": endpoint["downside_delta"] <= thresholds["downside_delta"],
        "monotone_volatility_rank": endpoint["volatility_spearman"] <= thresholds["volatility_spearman"],
        "material_policy_separation": endpoint["endpoint_action_l1"] >= thresholds["endpoint_action_l1"],
        "seed_consistent_volatility": (
            endpoint["volatility_direction_seed_fraction"] >= thresholds["seed_fraction"]
        ),
        "seed_consistent_downside": endpoint["downside_direction_seed_fraction"] >= thresholds["seed_fraction"],
    }
    table = pd.DataFrame(
        [{"stage": stage, "check": key, "passed": bool(value)} for key, value in checks.items()]
    )
    return bool(all(checks.values())), table


def plot_evaluation_frontier(
    evaluation: dict[str, Any],
    title: str,
    output_path: str | Path,
    teacher: pd.DataFrame | None = None,
) -> None:
    metrics = evaluation["summary_metrics"].query("family == 'lambda_dt'").sort_values("lambda_value")
    policy = evaluation["summary_policy_diagnostics"].query("family == 'lambda_dt'").sort_values("lambda_value")
    figure, axes = plt.subplots(1, 5, figsize=(27, 4))
    axes[0].plot(
        metrics["annualized_volatility_mean"],
        metrics["annualized_return_mean"],
        marker="o",
        linewidth=2.2,
        label="learned",
    )
    if {
        "annualized_volatility_std",
        "annualized_return_std",
    }.issubset(metrics.columns):
        axes[0].errorbar(
            metrics["annualized_volatility_mean"],
            metrics["annualized_return_mean"],
            xerr=metrics["annualized_volatility_std"].fillna(0.0),
            yerr=metrics["annualized_return_std"].fillna(0.0),
            fmt="none",
            alpha=0.25,
            capsize=2,
        )
    if teacher is not None:
        axes[0].plot(
            teacher["annualized_volatility"],
            teacher["annualized_return"],
            marker="s",
            linestyle="--",
            alpha=0.75,
            label="teacher",
        )
    benchmarks = evaluation["summary_metrics"].query("family == 'benchmark'")
    if not benchmarks.empty:
        axes[0].scatter(
            benchmarks["annualized_volatility_mean"],
            benchmarks["annualized_return_mean"],
            marker="x",
            s=70,
            color="black",
            label="benchmark",
        )
        for _, row in benchmarks.iterrows():
            axes[0].annotate(
                str(row["model_name"]),
                (row["annualized_volatility_mean"], row["annualized_return_mean"]),
                xytext=(4, -10),
                textcoords="offset points",
                fontsize=8,
            )
    for index in sorted({0, len(metrics) // 2, len(metrics) - 1}):
        row = metrics.iloc[index]
        axes[0].annotate(
            f"lambda={row['lambda_value']:g}",
            (row["annualized_volatility_mean"], row["annualized_return_mean"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    axes[0].set_xlabel("Annualized volatility")
    axes[0].set_ylabel("Annualized return")
    axes[0].set_title("Risk-return plane")
    axes[0].grid(alpha=0.25)
    axes[0].legend()

    panels = [
        (metrics, "annualized_return_mean", "Annualized return"),
        (metrics, "annualized_volatility_mean", "Annualized volatility"),
        (metrics, "downside_deviation_mean", "Downside deviation"),
        (policy, "avg_effective_assets_mean", "Effective assets"),
    ]
    teacher_columns = [
        "annualized_return",
        "annualized_volatility",
        "downside_deviation",
        "avg_effective_assets",
    ]
    for axis, (frame, column, panel_title), teacher_column in zip(axes[1:], panels, teacher_columns):
        axis.plot(frame["lambda_value"], frame[column], marker="o", linewidth=2.2, label="learned")
        std_column = column.replace("_mean", "_std")
        if std_column in frame and frame[std_column].notna().any():
            mean = frame[column].to_numpy(dtype=float)
            std = frame[std_column].fillna(0.0).to_numpy(dtype=float)
            axis.fill_between(frame["lambda_value"], mean - std, mean + std, alpha=0.15)
        if teacher is not None and teacher_column in teacher:
            axis.plot(
                teacher["lambda_value"],
                teacher[teacher_column],
                marker="s",
                linestyle="--",
                alpha=0.75,
                label="teacher",
            )
        axis.set_xscale("log")
        axis.set_xlabel("lambda")
        axis.set_title(panel_title)
        axis.grid(alpha=0.25)
    axes[1].legend()
    figure.suptitle(title, y=1.04)
    plt.tight_layout()
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.show()


def plot_v11_training_diagnostics(
    studies: dict[str, dict[str, Any]],
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, study in studies.items():
        figure, axes = plt.subplots(1, 5, figsize=(27, 4))
        for run_seed, run in study["seed_runs"].items():
            history = pd.DataFrame(run["history"])
            validation = history[history["val_loss"].notna()]
            axes[0].plot(history["epoch"], history["train_loss"], alpha=0.75, label=f"seed {run_seed} train")
            axes[0].plot(
                validation["epoch"],
                validation["val_loss"],
                marker="o",
                linestyle="--",
                alpha=0.75,
                label=f"seed {run_seed} validation",
            )

            for prefix, linestyle in [("train", "-"), ("val", "--")]:
                column = f"{prefix}_active_share_loss"
                if column in history:
                    frame = history[history[column].notna()]
                    axes[1].plot(
                        frame["epoch"],
                        frame[column],
                        linestyle=linestyle,
                        alpha=0.75,
                        label=f"seed {run_seed} {prefix}",
                    )
                column = f"{prefix}_portfolio_objective_loss"
                if column in history:
                    frame = history[history[column].notna()]
                    axes[2].plot(
                        frame["epoch"],
                        frame[column],
                        linestyle=linestyle,
                        alpha=0.75,
                        label=f"seed {run_seed} {prefix}",
                    )

            if "val_lambda_control_action_l1" in history:
                frame = history[history["val_lambda_control_action_l1"].notna()]
                axes[3].plot(
                    frame["epoch"],
                    frame["val_lambda_control_action_l1"],
                    marker="o",
                    alpha=0.75,
                    label=f"seed {run_seed} action L1",
                )
            if "val_lambda_control_risk_gap" in history:
                frame = history[history["val_lambda_control_risk_gap"].notna()]
                axes[3].plot(
                    frame["epoch"],
                    frame["val_lambda_control_risk_gap"],
                    linestyle="--",
                    alpha=0.75,
                    label=f"seed {run_seed} risk gap",
                )
            axes[4].plot(
                history["epoch"],
                history["learning_rate"],
                alpha=0.75,
                label=f"seed {run_seed}",
            )

        axes[0].set_title(f"{name}: fixed combined loss")
        axes[1].set_title("Portfolio imitation (active share)")
        axes[2].set_title("Portfolio objective loss")
        axes[3].set_title("Lambda separation / risk gap")
        axes[4].set_title("Learning rate")
        for axis in axes:
            axis.set_xlabel("epoch")
            axis.grid(alpha=0.25)
            handles, labels = axis.get_legend_handles_labels()
            if handles:
                axis.legend(fontsize=6)
        plt.tight_layout()
        figure.savefig(output_dir / f"{name}_training_diagnostics.png", dpi=180, bbox_inches="tight")
        plt.show()


def paired_endpoint_block_bootstrap(
    evaluation: dict[str, Any],
    *,
    resamples: int = 500,
    block_length: int = 21,
    seed: int = 314159,
) -> pd.DataFrame:
    def portfolio_metrics(values: np.ndarray) -> dict[str, float]:
        values = np.asarray(values, dtype=float)
        wealth = np.cumprod(1.0 + np.clip(values, -0.999999, None))
        annualized_return = float(wealth[-1] ** (252.0 / len(values)) - 1.0)
        return {
            "annualized_return": annualized_return,
            "annualized_volatility": float(values.std(ddof=0) * np.sqrt(252.0)),
            "downside_deviation": float(
                np.sqrt(np.mean(np.square(np.minimum(values, 0.0)))) * np.sqrt(252.0)
            ),
        }

    rows = []
    for run_seed, results in evaluation["results_by_seed"].items():
        lambda_results = sorted(
            [result for result in results if result["family"] == "lambda_dt"],
            key=lambda result: float(result["lambda_value"]),
        )
        aligned = pd.concat(
            [
                lambda_results[0]["daily_returns"].rename("low"),
                lambda_results[-1]["daily_returns"].rename("high"),
            ],
            axis=1,
        ).dropna()
        low = aligned["low"].to_numpy(dtype=float)
        high = aligned["high"].to_numpy(dtype=float)
        length = len(aligned)
        current_block = min(max(1, int(block_length)), length)
        blocks = int(np.ceil(length / current_block))
        rng = np.random.default_rng(int(seed) + int(run_seed))
        bootstrap = {metric: [] for metric in portfolio_metrics(low)}
        for _ in range(int(resamples)):
            starts = rng.integers(0, length - current_block + 1, size=blocks)
            indices = np.concatenate(
                [np.arange(start, start + current_block) for start in starts]
            )[:length]
            low_metrics = portfolio_metrics(low[indices])
            high_metrics = portfolio_metrics(high[indices])
            for metric in bootstrap:
                bootstrap[metric].append(high_metrics[metric] - low_metrics[metric])
        low_point = portfolio_metrics(low)
        high_point = portfolio_metrics(high)
        for metric, values in bootstrap.items():
            values = np.asarray(values, dtype=float)
            rows.append(
                {
                    "seed": int(run_seed),
                    "metric": metric,
                    "point_delta_high_minus_low": high_point[metric] - low_point[metric],
                    "bootstrap_mean_delta": float(values.mean()),
                    "ci95_lower": float(np.quantile(values, 0.025)),
                    "ci95_upper": float(np.quantile(values, 0.975)),
                    "resamples": int(resamples),
                    "block_length": current_block,
                }
            )
    return pd.DataFrame(rows)


def run_monotone_mixture_unit_test(steps: int = 120) -> pd.DataFrame:
    torch.manual_seed(2026)
    action_dim = 12
    context_length = 4
    config = {
        "context_length": context_length,
        "hidden_size": 24,
        "n_layer": 1,
        "n_head": 2,
        "ffn_multiplier": 2.0,
        "dropout": 0.0,
        "max_timestep": 32,
        "condition_on_rtg": False,
        "frontier_lambda_low": min(V11_LAMBDAS),
        "frontier_lambda_high": max(V11_LAMBDAS),
        "frontier_alpha_power": 1.0,
    }
    model = AssetLevelMaskedLambdaDecisionTransformer(
        state_dim=action_dim * 5,
        action_dim=action_dim,
        config=config,
        conditioning="monotone_mixture",
    )
    state = torch.randn(1, context_length, action_dim * 5).repeat(2, 1, 1)
    mask = torch.ones(2, context_length, action_dim)
    batch = {
        "states": state,
        "prev_actions": torch.full_like(mask, 1.0 / action_dim),
        "returns_to_go": torch.zeros(2, context_length, 1),
        "timesteps": torch.arange(context_length).repeat(2, 1),
        "attention_mask": torch.ones(2, context_length),
        "action_mask": mask,
        "lambdas": torch.tensor([[[-1.0]] * context_length, [[1.0]] * context_length]),
        "raw_lambdas": torch.tensor(
            [[[min(V11_LAMBDAS)]] * context_length, [[max(V11_LAMBDAS)]] * context_length]
        ),
    }
    targets = torch.zeros_like(mask)
    targets[0, :, :3] = 1.0 / 3.0
    targets[1, :, 3:] = 1.0 / (action_dim - 3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3)
    rows = []
    for step in range(int(steps) + 1):
        predictions = model(**batch)
        components = masked_action_loss_components(
            predictions,
            targets,
            batch["attention_mask"],
            batch["action_mask"],
            {"surrogate": 0.0, "active_share": 1.0, "distribution": 0.25, "entropy": 0.0},
        )
        if step in {0, int(steps)}:
            endpoint_l1 = torch.abs(predictions[0, -1] - predictions[1, -1]).sum()
            rows.append(
                {
                    "step": step,
                    "loss": float(components["loss"].detach()),
                    "active_share_loss": float(components["active_share_loss"].detach()),
                    "endpoint_action_l1": float(endpoint_l1.detach()),
                }
            )
        if step == int(steps):
            break
        optimizer.zero_grad(set_to_none=True)
        components["loss"].backward()
        optimizer.step()
    result = pd.DataFrame(rows)
    if result.iloc[-1]["loss"] >= 0.60 * result.iloc[0]["loss"]:
        raise AssertionError("The monotone-mixture architecture failed its conditional overfit test.")
    if result.iloc[-1]["endpoint_action_l1"] <= 0.50:
        raise AssertionError("The direct lambda path did not create material endpoint separation.")
    return result

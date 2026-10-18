from __future__ import annotations

from copy import deepcopy
import gc
import json
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import heldout_frontier_v18 as v18
import lambda_mechanism_v19 as v19
import lambda_mechanism_v20 as v20
from masked_full_universe import prepare_masked_full_universe_data
from metrics import compute_performance_metrics


V21_SCHEMA_VERSION = 1
V21_OUTPUT_DIR = Path("data/outputs/lambda_mechanism_v21")
V21_TEACHER_CACHE_DIR = Path("data/processed/v21_variant_teacher_cache")
V21_SUMMARY_DIR = V21_OUTPUT_DIR / "summary"
V21_TEACHER_AUDIT_DIR = V21_OUTPUT_DIR / "teacher_audit"

V21_MAIN_SEEDS = [42, 84]
V21_SCREEN_SEEDS = [42]
V21_EPOCHS = 84
V21_BATCHES_PER_EPOCH = 24
V21_TRAIN_LAMBDAS = [0.05, 0.2, 1.0, 5.0, 20.0]
V21_EVAL_LAMBDAS = [float(value) for value in v18.V18_LAMBDAS]
V21_DENSE_LAMBDAS = sorted(
    {
        *V21_EVAL_LAMBDAS,
        *(float(value) for value in np.geomspace(0.05, 20.0, 21)),
    }
)
V21_VALIDATION_STAGE = "mechanism_validation_2021"
V21_TEST_STAGE = "gated_test_2022_2024"
V21_VALIDATION_DATES = tuple(v19.V19_VALIDATION_DATES)
V21_TEST_DATES = tuple(v19.V19_TEST_DATES)

MAIN_STUDY_ID = "Q0_two_axis_positive_control"


def _base_config() -> dict[str, Any]:
    """Keep the successful V18 architecture while exposing teacher variants."""
    config = v20._base_config()
    config["study"].update(
        {
            "output_dir": str(V21_OUTPUT_DIR),
            "save_outputs": True,
            "save_checkpoints": True,
            "resume_checkpoints": True,
            "retain_training_artifacts": True,
            "checkpoint_every_epochs": 4,
            "v21_schema_version": V21_SCHEMA_VERSION,
        }
    )
    config["trajectories"].update(
        {
            # Preserve the nine cap/rebalance teachers instead of averaging
            # them into one path. Five training lambdas therefore yield 45
            # behavior trajectories and within-lambda RTG support.
            "lambda_teacher_ensemble": {"enabled": False},
            "teacher_disk_cache_enabled": True,
            "teacher_disk_cache_dir": str(V21_TEACHER_CACHE_DIR),
            "fixed_cash_weight_relabel": float(v18.V18_FIXED_CASH_WEIGHT),
            "training_lambda_values": list(V21_TRAIN_LAMBDAS),
            "lambda_label_ablation": "none",
            "lambda_label_ablation_seed": 90210,
            "rtg_label_ablation": "none",
            "rtg_label_ablation_seed": 90210,
            "store_action_masks": False,
            "action_storage_dtype": "float16",
        }
    )
    config["model"].update(
        {
            "condition_on_rtg": True,
            "lambda_conditioning": "token_film",
            "zero_init_lambda_conditioning": False,
        }
    )
    config["dataset"]["sample_stride"] = 2
    config["train"].update(
        {
            "batch_size": 12,
            "validation_batch_size": 16,
            "epochs": V21_EPOCHS,
            "max_train_batches": V21_BATCHES_PER_EPOCH,
            "validation_every_epochs": 4,
            "validation_max_batches": 16,
            "progress_every_epochs": 4,
            "rtg_dropout_probability": 0.05,
        }
    )
    config["train"]["paired_state_sampling"] = {
        "enabled": False,
        "groups_per_batch": 1,
        "minimum_group_size": 2,
        "require_complete_groups": True,
        "shuffle": True,
    }
    config["train"]["balanced_sampling"] = {
        "enabled": True,
        "strategy_power": 0.0,
        "lambda_power": 0.0,
        "quality_power": 0.0,
        "max_weight_ratio": 2.0,
        "endpoint_lambda_values": [min(V21_TRAIN_LAMBDAS), max(V21_TRAIN_LAMBDAS)],
        "endpoint_lambda_boost": 1.25,
    }
    config["train"]["lambda_control"]["enabled"] = False
    config["train"]["paired_lambda_supervision"]["enabled"] = False
    config["train"]["fixed_objective_log"].update(
        {"enabled": True, "include_epoch_zero": True, "every_epochs": 4, "max_train_batches": 8}
    )
    config["train"]["early_stopping"].update(
        {
            "enabled": True,
            "monitor": "val_selection_score",
            "patience": 8,
            "min_delta": 1e-5,
            "min_epochs": 40,
            "increase_patience": None,
        }
    )
    config["train"]["lr_scheduler"].update(
        {"type": "reduce_on_plateau", "factor": 0.5, "patience": 4, "min_lr": 1e-6}
    )
    config["train"]["on_the_fly_test"] = {"enabled": False, "include_epoch_zero": False}
    config["backtest"].update(
        {
            "lambda_values": list(V21_EVAL_LAMBDAS),
            "batch_lambda_grid": True,
            "evaluation_start_date": V21_VALIDATION_DATES[0],
            "evaluation_end_date": V21_VALIDATION_DATES[1],
        }
    )
    return config


def _lambda_spec(
    study_id: str,
    question: str,
    *,
    group: str,
    seeds: list[int],
    lambda_ablation: str = "none",
    rtg_ablation: str = "none",
    condition_on_rtg: bool = True,
    dense_evaluation: bool = False,
) -> dict[str, Any]:
    config = _base_config()
    config["study"]["run_name"] = study_id
    config["model"]["condition_on_rtg"] = bool(condition_on_rtg)
    config["train"]["rtg_dropout_probability"] = 0.05 if condition_on_rtg else 0.0
    config["trajectories"].update(
        {
            "lambda_label_ablation": str(lambda_ablation),
            "rtg_label_ablation": str(rtg_ablation),
        }
    )
    if dense_evaluation:
        config["backtest"]["lambda_values"] = list(V21_DENSE_LAMBDAS)
    return {
        "id": study_id,
        "group": group,
        "model_type": "lambda",
        "question": question,
        "seeds": [int(seed) for seed in seeds],
        # V19's transfer diagnostic is tied to the old consensus cache. V21
        # computes transfer against its own variant teachers instead.
        "skip_legacy_teacher_transfer": True,
        "config": config,
    }


def _standard_spec(
    study_id: str,
    question: str,
    *,
    condition_on_rtg: bool,
    seeds: list[int],
) -> dict[str, Any]:
    config = _base_config()
    config["study"]["run_name"] = study_id
    config["model"]["condition_on_rtg"] = bool(condition_on_rtg)
    config["train"]["rtg_dropout_probability"] = 0.05 if condition_on_rtg else 0.0
    return {
        "id": study_id,
        "group": "rtg_mechanism",
        "model_type": "standard",
        "question": question,
        "seeds": [int(seed) for seed in seeds],
        "skip_legacy_teacher_transfer": True,
        "config": config,
    }


def positive_control_spec() -> dict[str, Any]:
    return _lambda_spec(
        MAIN_STUDY_ID,
        "Can real lambda and RTG jointly learn the 45-trajectory teacher support?",
        group="positive_control",
        seeds=V21_MAIN_SEEDS,
        dense_evaluation=True,
    )


def lambda_mechanism_specs() -> list[dict[str, Any]]:
    return [
        _lambda_spec(
            "Q1_shuffled_lambda_labels",
            "Does lambda control disappear when labels are shuffled over matched teacher actions?",
            group="lambda_mechanism",
            seeds=V21_SCREEN_SEEDS,
            lambda_ablation="shuffle",
        ),
        _lambda_spec(
            "Q1_reversed_lambda_labels",
            "Does reversing labels reverse the forecast-risk direction?",
            group="lambda_mechanism",
            seeds=V21_SCREEN_SEEDS,
            lambda_ablation="reverse",
        ),
    ]


def rtg_mechanism_specs() -> list[dict[str, Any]]:
    return [
        _lambda_spec(
            "Q2_no_rtg",
            "How much lambda control and imitation quality remain without RTG?",
            group="rtg_mechanism",
            seeds=V21_SCREEN_SEEDS,
            condition_on_rtg=False,
        ),
        _lambda_spec(
            "Q2_within_lambda_shuffled_rtg",
            "Does breaking RTG/action alignment within each lambda remove RTG control?",
            group="rtg_mechanism",
            seeds=V21_SCREEN_SEEDS,
            rtg_ablation="within_lambda_shuffle",
        ),
        _standard_spec(
            "Q2_standard_dt_real_rtg",
            "Can RTG distinguish teacher quality when lambda is absent?",
            condition_on_rtg=True,
            seeds=V21_SCREEN_SEEDS,
        ),
    ]


def secondary_control_specs() -> list[dict[str, Any]]:
    return [
        _lambda_spec(
            "Q1_constant_lambda_labels",
            "Does removing all lambda variation collapse conditional risk control?",
            group="lambda_mechanism_secondary",
            seeds=V21_SCREEN_SEEDS,
            lambda_ablation="constant",
        ),
        _lambda_spec(
            "Q2_constant_rtg",
            "Does replacing RTG with a constant match the no-RTG result?",
            group="rtg_mechanism_secondary",
            seeds=V21_SCREEN_SEEDS,
            rtg_ablation="constant",
        ),
        _standard_spec(
            "Q2_state_only_behavior_cloning",
            "Does a state-only policy match the standard DT?",
            condition_on_rtg=False,
            seeds=V21_SCREEN_SEEDS,
        ),
    ]


def core_specs() -> list[dict[str, Any]]:
    return [positive_control_spec(), *lambda_mechanism_specs(), *rtg_mechanism_specs()]


def all_specs() -> list[dict[str, Any]]:
    return [*core_specs(), *secondary_control_specs()]


def specification_table(specs: Iterable[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        config = spec["config"]
        rows.append(
            {
                "study": spec["id"],
                "group": spec["group"],
                "model": spec["model_type"],
                "seeds": ",".join(str(seed) for seed in spec["seeds"]),
                "fits": len(spec["seeds"]),
                "teacher_trajectories_expected": 45,
                "lambda_labels": config["trajectories"].get("lambda_label_ablation", "none"),
                "rtg_labels": config["trajectories"].get("rtg_label_ablation", "none"),
                "uses_rtg": bool(config["model"].get("condition_on_rtg", True)),
                "epochs": int(config["train"]["epochs"]),
                "batches_per_epoch": int(config["train"]["max_train_batches"]),
                "maximum_updates_per_fit": int(config["train"]["epochs"])
                * int(config["train"]["max_train_batches"]),
                "question": spec["question"],
            }
        )
    return pd.DataFrame(rows)


def protocol_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "component": "Teacher support",
                "design": "9 cap/rebalance variants x 5 training lambdas = 45 trajectories",
                "purpose": "Create return-quality variation within lambda",
            },
            {
                "component": "Lambda evaluation",
                "design": "5 seen lambdas; 4 unseen plus a dense grid at inference",
                "purpose": "Test interpolation, monotonicity, and local sensitivity",
            },
            {
                "component": "Model selection",
                "design": "2012-2020 gradient data, 63-session embargo, 2021 validation",
                "purpose": "Select checkpoints without test feedback",
            },
            {
                "component": "Gated evidence",
                "design": "2022-2024 evaluated only after the two-seed positive control passes",
                "purpose": "Measure out-of-sample economic behavior",
            },
            {
                "component": "Core compute",
                "design": "7 fits, at most 2,016 updates each; checkpoints resume automatically",
                "purpose": "Answer mechanism questions without another V20-scale sweep",
            },
        ]
    )


def _trajectory_lambda(trajectory: dict[str, Any]) -> float:
    labels = np.asarray(trajectory.get("lambdas", []), dtype=np.float64)
    if labels.size == 0 or not np.allclose(labels, labels.reshape(-1)[0]):
        raise ValueError("V21 teacher diagnostics require trajectory-wise lambda labels.")
    raw_value = float(labels.reshape(-1)[0])
    nearest = min(V21_EVAL_LAMBDAS, key=lambda value: abs(value - raw_value))
    if np.isclose(raw_value, nearest, rtol=1e-5, atol=1e-7):
        return float(nearest)
    return raw_value


def _variant_key(trajectory: dict[str, Any]) -> str:
    variant = dict(trajectory.get("variant", {}))
    for key in ["risk_aversion", "teacher_lambda", "lambda_grid", "risk_scale"]:
        variant.pop(key, None)
    return json.dumps(variant, sort_keys=True, default=str)


def _annual_start_indices(dates: pd.DatetimeIndex, limit: int) -> np.ndarray:
    frame = pd.DataFrame({"position": np.arange(limit), "year": dates[:limit].year})
    return frame.groupby("year", sort=True)["position"].min().to_numpy(dtype=int)


def _safe_spearman(left: pd.Series, right: pd.Series) -> float:
    valid = pd.concat([left, right], axis=1).dropna()
    if len(valid) < 2 or valid.iloc[:, 0].nunique() < 2 or valid.iloc[:, 1].nunique() < 2:
        return np.nan
    return float(valid.iloc[:, 0].corr(valid.iloc[:, 1], method="spearman"))


def _finite_mean(values: Iterable[float]) -> float:
    array = np.asarray(list(values), dtype=float)
    finite = array[np.isfinite(array)]
    return float(finite.mean()) if finite.size else np.nan


def _factor_values(
    actions: np.ndarray,
    indices: np.ndarray,
    bundle: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    expected = np.asarray(bundle["ex_ante_expected_returns"], dtype=np.float64)[indices]
    idio = np.asarray(bundle["ex_ante_idiosyncratic_variance"], dtype=np.float64)[indices]
    beta = np.asarray(bundle["ex_ante_factor_beta"], dtype=np.float64)[indices]
    factor_variance = np.asarray(
        bundle["ex_ante_factor_variance"], dtype=np.float64
    )[indices].reshape(-1)
    selected = np.asarray(actions, dtype=np.float64)[indices]
    forecast_return = np.sum(selected * expected, axis=1)
    forecast_risk = np.sum(np.square(selected) * idio, axis=1)
    forecast_risk += factor_variance * np.square(np.sum(selected * beta, axis=1))
    return forecast_return, np.clip(forecast_risk, 0.0, None)


def _teacher_inventory(trajectories: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for trajectory in trajectories:
        variant = dict(trajectory.get("variant", {}))
        rewards = np.asarray(trajectory["rewards"], dtype=np.float64)
        rows.append(
            {
                "trajectory_id": trajectory.get("id"),
                "lambda_value": _trajectory_lambda(trajectory),
                "variant_key": _variant_key(trajectory),
                "max_equity_weight": variant.get("max_equity_weight"),
                "rebalance_days": variant.get("rebalance"),
                "observations": len(rewards),
                "annualized_full_sample_return": float(np.nanmean(rewards) * 252.0),
            }
        )
    return pd.DataFrame(rows).sort_values(["lambda_value", "variant_key"])


def _rtg_support_tables(
    prepared: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    trajectories = [
        trajectory
        for trajectory in prepared["trajectories"]
        if any(np.isclose(_trajectory_lambda(trajectory), value) for value in V21_TRAIN_LAMBDAS)
    ]
    bundle = prepared["train_bundle"]
    dates = pd.DatetimeIndex(bundle["dates"])
    fit_length = int(prepared["dataset"].normalizer_fit_length)
    starts = _annual_start_indices(dates, fit_length)
    rows = []
    for trajectory in trajectories:
        lambda_value = _trajectory_lambda(trajectory)
        actions = np.asarray(trajectory["actions"], dtype=np.float64)
        rtg = np.asarray(trajectory["returns_to_go"], dtype=np.float64)
        forecast_return, forecast_risk = _factor_values(actions, starts, bundle)
        for position, step in enumerate(starts):
            rows.append(
                {
                    "date": dates[step],
                    "year": int(dates[step].year),
                    "lambda_value": lambda_value,
                    "variant_key": _variant_key(trajectory),
                    "rtg": float(rtg[step]),
                    "forecast_return": float(forecast_return[position]),
                    "forecast_risk": float(forecast_risk[position]),
                    "concentration": float(np.square(actions[step]).sum()),
                }
            )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby("lambda_value", as_index=False)
        .agg(
            trajectories=("variant_key", "nunique"),
            observations=("rtg", "size"),
            rtg_mean=("rtg", "mean"),
            rtg_std=("rtg", "std"),
            rtg_q10=("rtg", lambda values: float(values.quantile(0.10))),
            rtg_q50=("rtg", "median"),
            rtg_q90=("rtg", lambda values: float(values.quantile(0.90))),
        )
        .sort_values("lambda_value")
    )
    conditional_rows = []
    for (date, lambda_value), block in detail.groupby(["date", "lambda_value"]):
        conditional_rows.append(
            {
                "date": date,
                "lambda_value": float(lambda_value),
                "within_lambda_rtg_std": float(block["rtg"].std(ddof=0)),
                "rtg_forecast_return_spearman": _safe_spearman(
                    block["rtg"], block["forecast_return"]
                ),
                "rtg_forecast_risk_spearman": _safe_spearman(
                    block["rtg"], block["forecast_risk"]
                ),
                "rtg_concentration_spearman": _safe_spearman(
                    block["rtg"], block["concentration"]
                ),
            }
        )
    conditional = pd.DataFrame(conditional_rows)
    overlap_low = float(summary["rtg_q10"].max())
    overlap_high = float(summary["rtg_q90"].min())
    support_low = float(summary["rtg_q10"].min())
    support_high = float(summary["rtg_q90"].max())
    overlap_ratio = max(0.0, overlap_high - overlap_low) / max(
        support_high - support_low, 1e-8
    )
    global_summary = pd.DataFrame(
        [
            {
                "training_lambdas": len(summary),
                "minimum_trajectories_per_lambda": int(summary["trajectories"].min()),
                "median_within_lambda_rtg_std": float(
                    conditional["within_lambda_rtg_std"].median()
                ),
                "rtg_common_support_ratio": overlap_ratio,
                "rtg_log_lambda_spearman": _safe_spearman(
                    detail["rtg"], np.log(detail["lambda_value"])
                ),
                "mean_rtg_forecast_return_spearman": float(
                    conditional["rtg_forecast_return_spearman"].mean()
                ),
            }
        ]
    )
    return detail, summary, conditional, global_summary


def _teacher_monotonicity_tables(
    prepared: dict[str, Any],
    *,
    stride: int = 3,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    trajectories = prepared["trajectories"]
    bundle = prepared["train_bundle"]
    dates = pd.DatetimeIndex(bundle["dates"])
    fit_length = int(prepared["dataset"].normalizer_fit_length)
    periods = {
        "gradient_train": np.arange(0, fit_length, max(1, int(stride)), dtype=int),
        "validation_2021": np.flatnonzero(dates.year == 2021)[:: max(1, int(stride))],
    }
    grouped: dict[str, dict[float, dict[str, Any]]] = {}
    for trajectory in trajectories:
        grouped.setdefault(_variant_key(trajectory), {})[
            _trajectory_lambda(trajectory)
        ] = trajectory

    rows = []
    for variant_key, members in sorted(grouped.items()):
        ordered = sorted(members)
        pairs = [(low, high, "adjacent") for low, high in zip(ordered[:-1], ordered[1:])]
        pairs.append((ordered[0], ordered[-1], "endpoint"))
        for low_lambda, high_lambda, pair_type in pairs:
            low_actions = np.asarray(members[low_lambda]["actions"], dtype=np.float64)
            high_actions = np.asarray(members[high_lambda]["actions"], dtype=np.float64)
            for period, indices in periods.items():
                if len(indices) == 0:
                    continue
                low_return, low_risk = _factor_values(low_actions, indices, bundle)
                high_return, high_risk = _factor_values(high_actions, indices, bundle)
                return_gap = low_return - high_return
                risk_gap = low_risk - high_risk
                action_l1 = np.abs(low_actions[indices] - high_actions[indices]).sum(axis=1)
                lower = 6.0 * low_lambda * risk_gap
                upper = 6.0 * high_lambda * risk_gap
                tolerance = 1e-5
                rows.append(
                    {
                        "period": period,
                        "variant_key": variant_key,
                        "pair_type": pair_type,
                        "lambda_low": low_lambda,
                        "lambda_high": high_lambda,
                        "observations": len(indices),
                        "mean_return_gap": float(return_gap.mean()),
                        "mean_risk_gap": float(risk_gap.mean()),
                        "mean_action_l1": float(action_l1.mean()),
                        "risk_order_fraction": float((risk_gap >= -tolerance).mean()),
                        "return_order_fraction": float((return_gap >= -tolerance).mean()),
                        "utility_inequality_fraction": float(
                            ((return_gap >= lower - tolerance) & (return_gap <= upper + tolerance)).mean()
                        ),
                        "risk_slope_per_log_lambda": float(
                            (high_risk.mean() - low_risk.mean())
                            / (math.log(high_lambda) - math.log(low_lambda))
                        ),
                    }
                )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(
            ["period", "pair_type", "lambda_low", "lambda_high"], as_index=False
        )
        .agg(
            variants=("variant_key", "nunique"),
            mean_return_gap=("mean_return_gap", "mean"),
            mean_risk_gap=("mean_risk_gap", "mean"),
            mean_action_l1=("mean_action_l1", "mean"),
            risk_order_fraction=("risk_order_fraction", "mean"),
            return_order_fraction=("return_order_fraction", "mean"),
            utility_inequality_fraction=("utility_inequality_fraction", "mean"),
            risk_slope_per_log_lambda=("risk_slope_per_log_lambda", "mean"),
        )
        .sort_values(["period", "pair_type", "lambda_low"])
    )
    return detail, summary


def _teacher_realized_frontier(prepared: dict[str, Any]) -> pd.DataFrame:
    trajectories = prepared["trajectories"]
    dates = pd.DatetimeIndex(prepared["train_bundle"]["dates"])
    fit_length = int(prepared["dataset"].normalizer_fit_length)
    periods = {
        "gradient_train": np.arange(fit_length, dtype=int),
        "validation_2021": np.flatnonzero(dates.year == 2021),
    }
    rows = []
    for trajectory in trajectories:
        rewards = np.asarray(trajectory["rewards"], dtype=np.float64)
        for period, indices in periods.items():
            if len(indices) == 0:
                continue
            metrics = compute_performance_metrics(
                pd.Series(rewards[indices], index=dates[indices])
            )
            rows.append(
                {
                    "period": period,
                    "lambda_value": _trajectory_lambda(trajectory),
                    "variant_key": _variant_key(trajectory),
                    **metrics,
                }
            )
    return pd.DataFrame(rows)


def _rtg_target_table(detail: pd.DataFrame) -> pd.DataFrame:
    quantiles = np.asarray([0.10, 0.30, 0.50, 0.70, 0.90], dtype=float)
    values = detail["rtg"].to_numpy(dtype=float)
    raw = np.quantile(values, quantiles)
    targets = np.round(np.clip(raw, -0.25, 0.75), 4)
    return pd.DataFrame(
        {"quantile": quantiles, "raw_annual_start_rtg": raw, "target_rtg": targets}
    )


def _teacher_gate_table(
    inventory: pd.DataFrame,
    rtg_global: pd.DataFrame,
    monotonicity: pd.DataFrame,
) -> pd.DataFrame:
    validation_endpoint = monotonicity.query(
        "period == 'validation_2021' and pair_type == 'endpoint'"
    )
    checks = [
        (
            "Nine quality trajectories exist at every training lambda",
            float(
                inventory[inventory["lambda_value"].isin(V21_TRAIN_LAMBDAS)]
                .groupby("lambda_value")["variant_key"]
                .nunique()
                .min()
            ),
            9.0,
            ">=",
        ),
        (
            "RTG varies within lambda",
            float(rtg_global.iloc[0]["median_within_lambda_rtg_std"]),
            0.001,
            ">=",
        ),
        (
            "RTG support overlaps across lambdas",
            float(rtg_global.iloc[0]["rtg_common_support_ratio"]),
            0.10,
            ">=",
        ),
        (
            "Teacher endpoint forecast risk is ordered",
            float(validation_endpoint["risk_order_fraction"].mean()),
            0.95,
            ">=",
        ),
        (
            "Teacher endpoints have nontrivial action separation",
            float(validation_endpoint["mean_action_l1"].mean()),
            0.10,
            ">=",
        ),
    ]
    rows = []
    for check, value, threshold, direction in checks:
        passed = value >= threshold if direction == ">=" else value <= threshold
        rows.append(
            {
                "check": check,
                "value": value,
                "threshold": threshold,
                "direction": direction,
                "passed": bool(passed),
            }
        )
    return pd.DataFrame(rows)


def teacher_audit_config() -> dict[str, Any]:
    config = _base_config()
    config["study"]["run_name"] = "teacher_audit_only"
    config["study"]["seeds"] = [42]
    config["trajectories"]["training_lambda_values"] = None
    return config


def run_teacher_audit(force: bool = False) -> dict[str, pd.DataFrame]:
    paths = {
        "inventory": V21_TEACHER_AUDIT_DIR / "teacher_inventory.csv",
        "rtg_detail": V21_TEACHER_AUDIT_DIR / "rtg_support_detail.csv",
        "rtg_summary": V21_TEACHER_AUDIT_DIR / "rtg_support_by_lambda.csv",
        "rtg_conditional": V21_TEACHER_AUDIT_DIR / "rtg_conditional_diagnostics.csv",
        "rtg_global": V21_TEACHER_AUDIT_DIR / "rtg_support_global.csv",
        "rtg_targets": V21_TEACHER_AUDIT_DIR / "rtg_targets.csv",
        "teacher_monotonicity_detail": V21_TEACHER_AUDIT_DIR / "teacher_monotonicity_detail.csv",
        "teacher_monotonicity": V21_TEACHER_AUDIT_DIR / "teacher_monotonicity_summary.csv",
        "teacher_realized": V21_TEACHER_AUDIT_DIR / "teacher_realized_frontier.csv",
        "teacher_gates": V21_TEACHER_AUDIT_DIR / "teacher_gates.csv",
    }
    if not force and all(path.exists() for path in paths.values()):
        print("Loading cached V21 teacher audit.")
        return {name: pd.read_csv(path) for name, path in paths.items()}

    V21_TEACHER_AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    prepared = prepare_masked_full_universe_data(teacher_audit_config())
    inventory = _teacher_inventory(prepared["trajectories"])
    rtg_detail, rtg_summary, rtg_conditional, rtg_global = _rtg_support_tables(prepared)
    rtg_targets = _rtg_target_table(rtg_detail)
    monotonicity_detail, monotonicity = _teacher_monotonicity_tables(prepared)
    realized = _teacher_realized_frontier(prepared)
    gates = _teacher_gate_table(inventory, rtg_global, monotonicity)
    frames = {
        "inventory": inventory,
        "rtg_detail": rtg_detail,
        "rtg_summary": rtg_summary,
        "rtg_conditional": rtg_conditional,
        "rtg_global": rtg_global,
        "rtg_targets": rtg_targets,
        "teacher_monotonicity_detail": monotonicity_detail,
        "teacher_monotonicity": monotonicity,
        "teacher_realized": realized,
        "teacher_gates": gates,
    }
    for name, frame in frames.items():
        frame.to_csv(paths[name], index=False)
    del prepared
    gc.collect()
    return frames


def teacher_gate_passed(audit: dict[str, pd.DataFrame] | None = None) -> bool:
    audit = run_teacher_audit(force=False) if audit is None else audit
    gates = audit["teacher_gates"]
    return bool(not gates.empty and gates["passed"].all())


def load_rtg_targets() -> list[float]:
    path = V21_TEACHER_AUDIT_DIR / "rtg_targets.csv"
    if not path.exists():
        run_teacher_audit(force=False)
    frame = pd.read_csv(path)
    return sorted(float(value) for value in frame["target_rtg"].dropna().unique())


def run_specs(
    specs: Iterable[dict[str, Any]],
    *,
    stage: str = V21_VALIDATION_STAGE,
    dates: tuple[str, str] = V21_VALIDATION_DATES,
    force: bool = False,
    require_teacher_gate: bool = True,
) -> pd.DataFrame:
    specs = list(specs)
    if require_teacher_gate and not teacher_gate_passed():
        raise RuntimeError(
            "The V21 teacher/RTG support gate failed. Inspect teacher_gates.csv before training."
        )
    targets = load_rtg_targets()
    frames = []
    for spec in specs:
        frames.append(
            v19.run_suite(
                [spec],
                seeds=list(spec["seeds"]),
                stage=stage,
                dates=dates,
                rtg_targets=targets,
                force=force,
                output_root=V21_OUTPUT_DIR,
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_evidence(stage: str = V21_VALIDATION_STAGE) -> pd.DataFrame:
    return v19.load_evidence(stage, latest_only=True, output_root=V21_OUTPUT_DIR)


def optimization_gate_table(specs: Iterable[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        for seed in spec["seeds"]:
            path = V21_OUTPUT_DIR / spec["id"] / f"seed_{seed}" / "training_history.csv"
            if not path.exists():
                rows.append(
                    {
                        "study": spec["id"],
                        "seed": int(seed),
                        "history_exists": False,
                        "selection_improvement": np.nan,
                        "best_epoch": np.nan,
                        "passed": False,
                    }
                )
                continue
            history = pd.read_csv(path)
            valid = history.dropna(subset=["val_selection_score"])
            if valid.empty:
                rows.append(
                    {
                        "study": spec["id"],
                        "seed": int(seed),
                        "history_exists": True,
                        "initial_selection": np.nan,
                        "best_selection": np.nan,
                        "selection_improvement": np.nan,
                        "best_epoch": np.nan,
                        "required_improvement": 0.005,
                        "passed": False,
                    }
                )
                continue
            initial = float(valid.iloc[0]["val_selection_score"])
            best_position = valid["val_selection_score"].idxmin()
            best = float(history.loc[best_position, "val_selection_score"])
            improvement = initial - best
            rows.append(
                {
                    "study": spec["id"],
                    "seed": int(seed),
                    "history_exists": True,
                    "initial_selection": initial,
                    "best_selection": best,
                    "selection_improvement": improvement,
                    "best_epoch": int(history.loc[best_position, "epoch"]),
                    "required_improvement": 0.005,
                    "passed": bool(improvement >= 0.005),
                }
            )
    return pd.DataFrame(rows)


def positive_control_gate_table() -> pd.DataFrame:
    spec = positive_control_spec()
    optimization = optimization_gate_table([spec]).set_index("seed")
    stage_dir = V21_OUTPUT_DIR / MAIN_STUDY_ID / V21_VALIDATION_STAGE
    metrics_path = stage_dir / "lambda_metrics.csv"
    statewise_path = stage_dir / "statewise_lambda_summary.csv"
    surface_path = stage_dir / "lambda_rtg_surface_effects.csv"
    if not all(path.exists() for path in [metrics_path, statewise_path, surface_path]):
        return pd.DataFrame(
            [
                {
                    "seed": seed,
                    "passed": False,
                    "reason": "positive-control evaluation files are not available",
                }
                for seed in V21_MAIN_SEEDS
            ]
        )
    metrics = pd.read_csv(metrics_path)
    statewise = pd.read_csv(statewise_path)
    surface = pd.read_csv(surface_path).set_index("seed")
    rows = []
    for seed in V21_MAIN_SEEDS:
        seed_metrics = metrics[metrics["seed"] == seed].sort_values("lambda_value")
        seed_statewise = statewise[statewise["seed"] == seed]
        has_required_rows = (
            not seed_metrics.empty
            and not seed_statewise.empty
            and seed in surface.index
            and seed in optimization.index
        )
        if not has_required_rows:
            rows.append(
                {
                    "seed": int(seed),
                    "passed": False,
                    "reason": "one or more positive-control seed artifacts are incomplete",
                }
            )
            continue
        low = seed_metrics.iloc[0]
        high = seed_metrics.iloc[-1]
        risk_order = float(seed_statewise["risk_order_fraction"].mean())
        action_l1 = float(surface.loc[seed, "lambda_action_l1_mean"])
        volatility_delta = float(
            high["annualized_volatility"] - low["annualized_volatility"]
        )
        selection_improvement = float(
            optimization.loc[seed, "selection_improvement"]
        )
        checks = {
            "optimization": selection_improvement >= 0.005,
            "action_separation": action_l1 >= 0.20,
            "statewise_risk_order": risk_order >= 0.80,
            "validation_volatility_direction": volatility_delta <= -0.002,
        }
        rows.append(
            {
                "seed": int(seed),
                "selection_improvement": selection_improvement,
                "lambda_action_l1": action_l1,
                "statewise_risk_order_fraction": risk_order,
                "high_minus_low_volatility": volatility_delta,
                **{f"pass_{name}": value for name, value in checks.items()},
                "passed": bool(all(checks.values())),
            }
        )
    return pd.DataFrame(rows)


def positive_control_passed() -> bool:
    table = positive_control_gate_table()
    return bool(len(table) == len(V21_MAIN_SEEDS) and table["passed"].all())


def run_controls_if_ready(
    *,
    include_secondary: bool = False,
    force: bool = False,
) -> pd.DataFrame:
    if not positive_control_passed():
        print("Skipping causal controls: the two-seed positive-control gate did not pass.")
        return pd.DataFrame()
    specs = [*lambda_mechanism_specs(), *rtg_mechanism_specs()]
    if include_secondary:
        specs.extend(secondary_control_specs())
    return run_specs(specs, force=force)


def run_gated_test_if_ready(force: bool = False) -> pd.DataFrame:
    if not positive_control_passed():
        print("Skipping 2022-2024 evaluation: the validation gate did not pass.")
        return pd.DataFrame()
    requested = [
        positive_control_spec(),
        rtg_mechanism_specs()[0],
        rtg_mechanism_specs()[1],
        rtg_mechanism_specs()[2],
    ]
    validation = load_evidence()
    completed = set(validation.get("study", pd.Series(dtype=str)).astype(str))
    requested = [spec for spec in requested if spec["id"] in completed]
    return run_specs(
        requested,
        stage=V21_TEST_STAGE,
        dates=V21_TEST_DATES,
        force=force,
    )


def lambda_sensitivity_tables(
    study_id: str = MAIN_STUDY_ID,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics_path = V21_OUTPUT_DIR / study_id / "summary_metrics.csv"
    policy_path = V21_OUTPUT_DIR / study_id / "summary_policy_diagnostics.csv"
    if not metrics_path.exists() or not policy_path.exists():
        return pd.DataFrame(), pd.DataFrame()
    metrics = pd.read_csv(metrics_path).query("family == 'lambda_dt'")
    policy = pd.read_csv(policy_path).query("family == 'lambda_dt'")
    frame = metrics.merge(
        policy,
        on=["model_name", "family", "lambda_value"],
        how="inner",
    ).sort_values("lambda_value")
    if len(frame) < 2:
        return pd.DataFrame(), pd.DataFrame()
    metric_directions = {
        "annualized_return_mean": -1,
        "annualized_volatility_mean": -1,
        "downside_deviation_mean": -1,
        "max_drawdown_mean": 1,
        "avg_effective_assets_mean": 1,
        "avg_turnover_mean": -1,
    }
    local_rows = []
    for left_index in range(len(frame) - 1):
        low = frame.iloc[left_index]
        high = frame.iloc[left_index + 1]
        log_width = math.log(float(high["lambda_value"])) - math.log(
            float(low["lambda_value"])
        )
        for metric, expected_sign in metric_directions.items():
            delta = float(high[metric] - low[metric])
            local_rows.append(
                {
                    "metric": metric,
                    "lambda_low": float(low["lambda_value"]),
                    "lambda_high": float(high["lambda_value"]),
                    "metric_low": float(low[metric]),
                    "metric_high": float(high[metric]),
                    "delta": delta,
                    "slope_per_log_lambda": delta / log_width,
                    "expected_sign": expected_sign,
                    "ordered": bool(delta * expected_sign >= -1e-10),
                }
            )
    local = pd.DataFrame(local_rows)
    global_rows = []
    for metric, expected_sign in metric_directions.items():
        values = frame[metric].to_numpy(dtype=float)
        deltas = np.diff(values)
        violation = np.maximum(0.0, -expected_sign * deltas)
        endpoint = float(values[-1] - values[0])
        global_rows.append(
            {
                "metric": metric,
                "lambda_points": len(values),
                "endpoint_delta": endpoint,
                "spearman_with_lambda": float(
                    frame["lambda_value"].corr(frame[metric], method="spearman")
                ),
                "adjacent_order_fraction": float((deltas * expected_sign >= -1e-10).mean()),
                "normalized_violation_magnitude": float(violation.sum())
                / max(abs(endpoint), 1e-8),
                "largest_absolute_local_slope": float(
                    local[local["metric"] == metric]["slope_per_log_lambda"].abs().max()
                ),
            }
        )
    return local, pd.DataFrame(global_rows)


def mechanism_contrast_table() -> pd.DataFrame:
    evidence = load_evidence()
    if evidence.empty:
        return evidence
    ids = [spec["id"] for spec in all_specs()]
    columns = [
        "study",
        "group",
        "seed_count",
        "best_val_selection_score",
        "endpoint_action_l1",
        "statewise_risk_order_fraction",
        "policy_volatility_high_minus_low",
        "policy_expected_return_high_minus_low",
        "surface_lambda_action_l1_mean",
        "surface_rtg_action_l1_mean",
        "surface_rtg_return_effect",
        "surface_rtg_volatility_effect",
    ]
    available = [column for column in columns if column in evidence.columns]
    return evidence[evidence["study"].isin(ids)][available].sort_values("study")


def rtg_contrast_table(
    stage: str = V21_VALIDATION_STAGE,
) -> pd.DataFrame:
    rows = []
    spec_lookup = {spec["id"]: spec for spec in all_specs()}
    for study_id, spec in spec_lookup.items():
        output_dir = V21_OUTPUT_DIR / study_id / stage
        if spec["model_type"] == "lambda":
            path = output_dir / "lambda_rtg_surface_effects.csv"
            metrics_path = output_dir / "lambda_rtg_surface_metrics.csv"
        else:
            path = output_dir / "rtg_response.csv"
            metrics_path = output_dir / "rtg_metrics.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path)
        metrics = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
        for _, row in frame.iterrows():
            seed = int(row["seed"])
            seed_metrics = metrics[metrics["seed"] == seed] if not metrics.empty else metrics
            if spec["model_type"] == "lambda":
                lambda_action_l1 = float(row["lambda_action_l1_mean"])
                rtg_action_l1 = float(row["rtg_action_l1_mean"])
                rtg_return_effect = float(row["rtg_return_effect"])
                rtg_volatility_effect = float(row["rtg_volatility_effect"])
                return_correlations = []
                volatility_correlations = []
                return_ordering = []
                volatility_ordering = []
                for _, block in seed_metrics.groupby("lambda_value"):
                    block = block.sort_values("target_rtg")
                    return_correlations.append(
                        _safe_spearman(block["target_rtg"], block["annualized_return"])
                    )
                    volatility_correlations.append(
                        _safe_spearman(
                            block["target_rtg"], block["annualized_volatility"]
                        )
                    )
                    return_ordering.extend(
                        np.diff(block["annualized_return"].to_numpy(dtype=float)) >= -1e-10
                    )
                    volatility_ordering.extend(
                        np.diff(block["annualized_volatility"].to_numpy(dtype=float)) >= -1e-10
                    )
                rtg_return_spearman = _finite_mean(return_correlations)
                rtg_volatility_spearman = _finite_mean(volatility_correlations)
            else:
                lambda_action_l1 = np.nan
                rtg_action_l1 = float(row["rtg_endpoint_action_l1"])
                rtg_return_effect = float(row["rtg_return_delta"])
                rtg_volatility_effect = float(row["rtg_volatility_delta"])
                rtg_return_spearman = float(row["rtg_return_spearman"])
                rtg_volatility_spearman = float(row["rtg_volatility_spearman"])
                seed_metrics = seed_metrics.sort_values("target_rtg")
                return_ordering = list(
                    np.diff(seed_metrics["annualized_return"].to_numpy(dtype=float)) >= -1e-10
                )
                volatility_ordering = list(
                    np.diff(seed_metrics["annualized_volatility"].to_numpy(dtype=float)) >= -1e-10
                )
            rows.append(
                {
                    "study": study_id,
                    "model_type": spec["model_type"],
                    "stage": stage,
                    "seed": seed,
                    "rtg_condition": spec["config"]["trajectories"].get(
                        "rtg_label_ablation", "none"
                    ),
                    "uses_rtg": bool(spec["config"]["model"].get("condition_on_rtg", True)),
                    "lambda_action_l1": lambda_action_l1,
                    "rtg_action_l1": rtg_action_l1,
                    "rtg_return_effect": rtg_return_effect,
                    "rtg_volatility_effect": rtg_volatility_effect,
                    "rtg_return_spearman": rtg_return_spearman,
                    "rtg_volatility_spearman": rtg_volatility_spearman,
                    "rtg_return_order_fraction": float(np.mean(return_ordering))
                    if return_ordering
                    else np.nan,
                    "rtg_volatility_order_fraction": float(
                        np.mean(volatility_ordering)
                    )
                    if volatility_ordering
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def mechanism_scorecard() -> pd.DataFrame:
    gate = positive_control_gate_table()
    contrasts = mechanism_contrast_table()
    rtg = rtg_contrast_table()
    rows = [
        {
            "question": "Did both positive-control seeds learn?",
            "evidence": float(gate["passed"].mean()) if not gate.empty else np.nan,
            "criterion": "2/2 seeds pass optimization, action, ordering, and volatility gates",
            "passed": bool(not gate.empty and gate["passed"].all()),
        }
    ]

    def first_value(study: str, column: str) -> float:
        if "study" not in contrasts.columns:
            return np.nan
        selected = contrasts[contrasts["study"] == study]
        if selected.empty or column not in selected:
            return np.nan
        return float(selected.iloc[-1][column])

    real_action = first_value(MAIN_STUDY_ID, "surface_lambda_action_l1_mean")
    shuffled_action = first_value("Q1_shuffled_lambda_labels", "surface_lambda_action_l1_mean")
    reversed_risk = first_value(
        "Q1_reversed_lambda_labels", "policy_volatility_high_minus_low"
    )
    shuffled_ratio = (
        shuffled_action / max(real_action, 1e-8)
        if np.isfinite(real_action) and np.isfinite(shuffled_action)
        else np.nan
    )
    rows.extend(
        [
            {
                "question": "Do meaningful lambda labels dominate shuffled labels?",
                "evidence": shuffled_ratio,
                "criterion": "shuffled/real lambda action response <= 0.50",
                "passed": bool(np.isfinite(shuffled_ratio) and shuffled_ratio <= 0.50),
            },
            {
                "question": "Does reversing lambda labels reverse risk direction?",
                "evidence": reversed_risk,
                "criterion": "high-minus-low forecast volatility > 0",
                "passed": bool(np.isfinite(reversed_risk) and reversed_risk > 0.0),
            },
        ]
    )
    if not rtg.empty:
        real = rtg[rtg["study"] == MAIN_STUDY_ID]
        shuffled = rtg[rtg["study"] == "Q2_within_lambda_shuffled_rtg"]
        no_rtg = rtg[rtg["study"] == "Q2_no_rtg"]
        standard = rtg[rtg["study"] == "Q2_standard_dt_real_rtg"]
        real_response = float(real["rtg_action_l1"].mean()) if not real.empty else np.nan
        no_response = float(no_rtg["rtg_action_l1"].mean()) if not no_rtg.empty else np.nan
        real_order = (
            float(real["rtg_return_order_fraction"].mean()) if not real.empty else np.nan
        )
        shuffled_order = (
            float(shuffled["rtg_return_order_fraction"].mean())
            if not shuffled.empty
            else np.nan
        )
        real_spearman = (
            float(real["rtg_return_spearman"].mean()) if not real.empty else np.nan
        )
        standard_response = (
            float(standard["rtg_action_l1"].mean()) if not standard.empty else np.nan
        )
        standard_spearman = (
            float(standard["rtg_return_spearman"].mean())
            if not standard.empty
            else np.nan
        )
        rows.extend(
            [
                {
                    "question": "Does RTG change lambda-DT actions?",
                    "evidence": real_response - no_response,
                    "criterion": "real RTG action response >= 0.02 and exceeds no-RTG by >= 0.01 L1",
                    "passed": bool(
                        np.isfinite(real_response)
                        and np.isfinite(no_response)
                        and real_response >= 0.02
                        and real_response - no_response >= 0.01
                    ),
                },
                {
                    "question": "Is correctly aligned RTG useful rather than an arbitrary code?",
                    "evidence": real_order - shuffled_order,
                    "criterion": "real return ordering >= 0.67, Spearman >= 0.50, and ordering exceeds shuffled by >= 0.20",
                    "passed": bool(
                        np.isfinite(real_order)
                        and np.isfinite(shuffled_order)
                        and np.isfinite(real_spearman)
                        and real_order >= 0.67
                        and real_spearman >= 0.50
                        and real_order - shuffled_order >= 0.20
                    ),
                },
                {
                    "question": "Can standard DT use RTG without lambda?",
                    "evidence": standard_spearman,
                    "criterion": "standard-DT RTG action response >= 0.02 and return Spearman >= 0.50",
                    "passed": bool(
                        np.isfinite(standard_response)
                        and np.isfinite(standard_spearman)
                        and standard_response >= 0.02
                        and standard_spearman >= 0.50
                    ),
                },
            ]
        )
    return pd.DataFrame(rows)


def plot_teacher_audit(audit: dict[str, pd.DataFrame]) -> plt.Figure:
    realized = audit["teacher_realized"]
    monotonicity = audit["teacher_monotonicity"]
    rtg_summary = audit["rtg_summary"]
    figure, axes = plt.subplots(1, 3, figsize=(16, 4))
    selected = realized.query("period == 'validation_2021'")
    aggregate = selected.groupby("lambda_value", as_index=False).mean(numeric_only=True)
    axes[0].plot(aggregate["lambda_value"], aggregate["annualized_return"], marker="o")
    axes[0].set_xscale("log")
    axes[0].set_title("Teacher Realized Return")
    axes[0].set_xlabel("lambda")
    axes[0].set_ylabel("annualized return")

    selected_mono = monotonicity.query(
        "period == 'validation_2021' and pair_type == 'adjacent'"
    )
    midpoint = np.sqrt(
        selected_mono["lambda_low"].to_numpy()
        * selected_mono["lambda_high"].to_numpy()
    )
    axes[1].plot(midpoint, selected_mono["risk_order_fraction"], marker="o")
    axes[1].set_xscale("log")
    axes[1].set_ylim(0.0, 1.02)
    axes[1].set_title("Teacher Forecast-Risk Ordering")
    axes[1].set_xlabel("lambda-pair midpoint")
    axes[1].set_ylabel("ordered fraction")

    axes[2].fill_between(
        rtg_summary["lambda_value"],
        rtg_summary["rtg_q10"],
        rtg_summary["rtg_q90"],
        alpha=0.20,
        label="10%-90% support",
    )
    axes[2].plot(rtg_summary["lambda_value"], rtg_summary["rtg_q50"], marker="o")
    axes[2].set_xscale("log")
    axes[2].set_title("Annual-Start RTG Support")
    axes[2].set_xlabel("lambda")
    axes[2].set_ylabel("RTG")
    axes[2].legend()
    figure.tight_layout()
    return figure


def plot_dense_lambda_frontier(study_id: str = MAIN_STUDY_ID) -> plt.Figure:
    metrics_path = V21_OUTPUT_DIR / study_id / "summary_metrics.csv"
    policy_path = V21_OUTPUT_DIR / study_id / "summary_policy_diagnostics.csv"
    metrics = pd.read_csv(metrics_path).query("family == 'lambda_dt'").sort_values(
        "lambda_value"
    )
    policy = pd.read_csv(policy_path).query("family == 'lambda_dt'").sort_values(
        "lambda_value"
    )
    figure, axes = plt.subplots(1, 4, figsize=(20, 4))
    panels = [
        (metrics, "annualized_return_mean", "Return"),
        (metrics, "annualized_volatility_mean", "Volatility"),
        (metrics, "max_drawdown_mean", "Maximum Drawdown"),
        (policy, "avg_effective_assets_mean", "Effective Assets"),
    ]
    for axis, (frame, column, title) in zip(axes, panels):
        axis.plot(frame["lambda_value"], frame[column], marker="o")
        axis.set_xscale("log")
        axis.set_xlabel("lambda")
        axis.set_title(title)
        for trained_lambda in V21_TRAIN_LAMBDAS:
            axis.axvline(trained_lambda, color="black", alpha=0.05, linewidth=0.8)
    figure.suptitle("V21 validation sensitivity: one model, dense inference-time lambda grid")
    figure.tight_layout()
    return figure


def plot_training_convergence(specs: Iterable[dict[str, Any]]) -> plt.Figure:
    specs = list(specs)
    figure, axes = plt.subplots(len(specs), 2, figsize=(13, 3.3 * len(specs)), squeeze=False)
    for row, spec in enumerate(specs):
        for seed in spec["seeds"]:
            path = V21_OUTPUT_DIR / spec["id"] / f"seed_{seed}" / "training_history.csv"
            if not path.exists():
                continue
            history = pd.read_csv(path)
            axes[row, 0].plot(history["epoch"], history["train_fixed_loss"], label=f"seed {seed} train")
            axes[row, 0].plot(history["epoch"], history["val_fixed_loss"], linestyle="--", label=f"seed {seed} val")
            axes[row, 1].plot(history["epoch"], history["val_selection_score"], label=f"seed {seed}")
            valid = history.dropna(subset=["val_selection_score"])
            if not valid.empty:
                best = valid.loc[valid["val_selection_score"].idxmin()]
                axes[row, 1].axvline(float(best["epoch"]), alpha=0.25, linestyle=":")
        axes[row, 0].set_title(f"{spec['id']}: fixed objective")
        axes[row, 1].set_title(f"{spec['id']}: validation selection")
        axes[row, 0].set_xlabel("epoch")
        axes[row, 1].set_xlabel("epoch")
        axes[row, 0].legend(fontsize=8)
        axes[row, 1].legend(fontsize=8)
    figure.tight_layout()
    return figure


def plot_rtg_evidence() -> plt.Figure:
    table = rtg_contrast_table()
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    if table.empty:
        for axis in axes:
            axis.axis("off")
        return figure
    aggregate = table.groupby("study", as_index=False).mean(numeric_only=True)
    labels = [value.replace("Q2_", "").replace("Q0_", "") for value in aggregate["study"]]
    for axis, column, title in [
        (axes[0], "rtg_action_l1", "RTG Action Response"),
        (axes[1], "rtg_return_effect", "RTG Return Effect"),
        (axes[2], "rtg_volatility_effect", "RTG Volatility Effect"),
    ]:
        axis.bar(np.arange(len(aggregate)), aggregate[column])
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xticks(np.arange(len(aggregate)), labels, rotation=25, ha="right")
        axis.set_title(title)
    figure.tight_layout()
    return figure


def save_summary_artifacts() -> dict[str, Path]:
    V21_SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}
    tables = {
        "experiment_inventory": specification_table(all_specs()),
        "optimization_gates": optimization_gate_table(all_specs()),
        "positive_control_gates": positive_control_gate_table(),
        "mechanism_contrasts": mechanism_contrast_table(),
        "rtg_contrasts": rtg_contrast_table(),
        "mechanism_scorecard": mechanism_scorecard(),
    }
    local, global_summary = lambda_sensitivity_tables()
    tables["lambda_local_sensitivity"] = local
    tables["lambda_sensitivity_summary"] = global_summary
    for name, frame in tables.items():
        path = V21_SUMMARY_DIR / f"{name}.csv"
        frame.to_csv(path, index=False)
        outputs[name] = path
    if (V21_OUTPUT_DIR / MAIN_STUDY_ID / "summary_metrics.csv").exists():
        figure = plot_dense_lambda_frontier()
        path = V21_SUMMARY_DIR / "dense_lambda_frontier.png"
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        outputs["dense_lambda_frontier"] = path
    rtg = rtg_contrast_table()
    if not rtg.empty:
        figure = plot_rtg_evidence()
        path = V21_SUMMARY_DIR / "rtg_evidence.png"
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        outputs["rtg_evidence"] = path
    return outputs


__all__ = [
    "MAIN_STUDY_ID",
    "V21_DENSE_LAMBDAS",
    "V21_EVAL_LAMBDAS",
    "V21_MAIN_SEEDS",
    "V21_OUTPUT_DIR",
    "V21_SCREEN_SEEDS",
    "V21_TEST_STAGE",
    "V21_TRAIN_LAMBDAS",
    "V21_VALIDATION_STAGE",
    "all_specs",
    "core_specs",
    "lambda_mechanism_specs",
    "lambda_sensitivity_tables",
    "load_evidence",
    "load_rtg_targets",
    "mechanism_contrast_table",
    "mechanism_scorecard",
    "optimization_gate_table",
    "plot_dense_lambda_frontier",
    "plot_rtg_evidence",
    "plot_teacher_audit",
    "plot_training_convergence",
    "positive_control_gate_table",
    "positive_control_passed",
    "positive_control_spec",
    "protocol_table",
    "rtg_contrast_table",
    "rtg_mechanism_specs",
    "run_controls_if_ready",
    "run_gated_test_if_ready",
    "run_specs",
    "run_teacher_audit",
    "save_summary_artifacts",
    "secondary_control_specs",
    "specification_table",
    "teacher_gate_passed",
]

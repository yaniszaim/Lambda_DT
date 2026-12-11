from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import gc
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import frontier_publication_v14 as v14
import frontier_recovery_v12 as v12
import frontier_recovery_v13 as v13
import frontier_transfer_v15 as v15
import lambda_mechanism_v16 as v16
from frontier_recovery import paired_endpoint_block_bootstrap
from masked_full_universe import (
    aggregate_table,
    backtest_masked_model,
    compact_masked_study_in_place,
    full_universe_history_summary,
    prepare_masked_full_universe_data,
    results_to_tables,
    run_masked_full_universe_study,
)
from metrics import compute_performance_metrics, compute_policy_diagnostics


V17_SCHEMA_VERSION = 1
V17_LAMBDAS = list(v16.V16_LAMBDAS)
V17_SCREEN_SEED = 42
V17_MECHANISM_SEEDS = [42, 84, 126]
V17_CONFIRMATION_SEEDS = [42, 84, 126, 168, 210]
V17_SCREEN_DATES = tuple(v16.V16_SCREEN_DATES)
V17_CONFIRMATION_DATES = tuple(v16.V16_CONFIRMATION_DATES)
V17_RESEARCH_HOLDOUT_DATES = tuple(v16.V16_RESEARCH_HOLDOUT_DATES)
V17_OUTPUT_DIR = Path("data/outputs/lambda_mechanism_v17")
V17_FIXED_CASH_WEIGHT = 0.05

V17_MECHANISM_CONFIRMATION_IDS = [
    "M0_real_endpoint_full",
    "M1_shuffled_endpoint_full",
    "M2_reversed_endpoint_full",
]
V17_MAIN_CONFIRMATION_IDS = [
    "R0_fixed_cash_lambda_rtg",
    "R1_fixed_cash_lambda_no_rtg",
    "S0_standard_dt_rtg",
    "S1_behavior_cloning",
]


def protocol_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "partition": "teacher construction",
                "dates": "2012-01-01 to 2018-12-31",
                "role": "past-only factor estimates, teacher actions, and annual RTG",
            },
            {
                "partition": "gradient training",
                "dates": "2012-01-01 to 2017-09-28",
                "role": "optimizer updates only",
            },
            {
                "partition": "validation",
                "dates": "2018-01-05 to 2018-12-31",
                "role": "checkpoint selection and teacher gate",
            },
            {
                "partition": "development screen",
                "dates": f"{V17_SCREEN_DATES[0]} to {V17_SCREEN_DATES[1]}",
                "role": "one-seed mechanism screening",
            },
            {
                "partition": "confirmation",
                "dates": f"{V17_CONFIRMATION_DATES[0]} to {V17_CONFIRMATION_DATES[1]}",
                "role": "predeclared three/five-seed confirmation",
            },
            {
                "partition": "not opened in V17",
                "dates": f"{V17_RESEARCH_HOLDOUT_DATES[0]} to {V17_RESEARCH_HOLDOUT_DATES[1]}",
                "role": "previously inspected retrospective period; not a fresh test",
            },
            {
                "partition": "publication holdout",
                "dates": "2025 onward",
                "role": "evaluate once only after the candidate and claims are frozen",
            },
        ]
    )


def _risky_teacher_variants() -> list[dict[str, Any]]:
    """Force risk control into the equity sleeve instead of synthetic cash."""
    return [
        {
            "max_equity_weight": max_weight,
            "cash_cap": V17_FIXED_CASH_WEIGHT,
            "rebalance": rebalance,
        }
        for max_weight in [0.01, 0.02, 0.04]
        for rebalance in [10, 21, 42]
    ]


def risky_sleeve_teacher_config() -> dict[str, Any]:
    config = deepcopy(v15.v15_teacher_config())
    config.update(
        {
            "factor_utility_base_variants": _risky_teacher_variants(),
            "factor_utility_risk_scale": 6.0,
            "factor_utility_optimizer_iterations": 60,
            "lambda_teacher_ensemble": {"enabled": False},
            "teacher_disk_cache_enabled": True,
            "teacher_disk_cache_dir": "data/processed/v17_risky_sleeve_teacher_cache",
            "fixed_cash_weight_relabel": V17_FIXED_CASH_WEIGHT,
            "rtg_resegment_end_dates": v16._annual_rtg_boundaries(),
            "max_trajectories": None,
        }
    )
    return config


def _apply_v17_runtime(config: dict[str, Any]) -> dict[str, Any]:
    config = deepcopy(config)
    config["train"].update(
        {
            "epochs": 40,
            "max_train_batches": 40,
            "validation_every_epochs": 2,
            "validation_max_batches": 40,
            "progress_every_epochs": 2,
            "early_stopping": {
                "enabled": True,
                "monitor": "val_selection_score",
                "patience": 5,
                "increase_patience": None,
                "min_delta": 1e-5,
                "min_epochs": 20,
            },
            "on_the_fly_test": {"enabled": False, "include_epoch_zero": False},
            "fixed_objective_log": {
                "enabled": True,
                "include_epoch_zero": True,
                "every_epochs": 2,
                "max_train_batches": 16,
            },
        }
    )
    config["study"].update(
        {
            "output_dir": str(V17_OUTPUT_DIR),
            "save_outputs": True,
            "save_checkpoints": True,
            "resume_checkpoints": True,
            "checkpoint_every_epochs": 2,
            "retain_training_artifacts": True,
        }
    )
    return config


def make_mechanism_base_config(
    run_name: str = "v17_mechanism_base",
    *,
    target_rtg: float = 0.10,
) -> dict[str, Any]:
    config = v16.make_v16_base_config(
        run_name,
        seeds=[V17_SCREEN_SEED],
        target_rtg=target_rtg,
    )
    config["trajectories"]["rtg_resegment_end_dates"] = v16._annual_rtg_boundaries()
    return _apply_v17_runtime(config)


def make_risky_base_config(
    run_name: str = "v17_risky_base",
    *,
    target_rtg: float = 0.10,
) -> dict[str, Any]:
    config = make_mechanism_base_config(run_name, target_rtg=target_rtg)
    config["data"]["universe"] = "wrds_sp500_point_in_time_v17_risky_sleeve"
    config["trajectories"] = risky_sleeve_teacher_config()
    config["model"].update(
        {
            "fixed_cash_weight": V17_FIXED_CASH_WEIGHT,
            "hierarchical_cash_head": True,
            "cash_asset_index": -1,
        }
    )
    config["train"]["loss_weights"]["cash_weight"]["enabled"] = False
    config["train"]["checkpoint_selection"]["terms"]["cash_tracking_loss"] = 0.0
    return config


def _restore_pair_selection_terms(config: dict[str, Any]) -> None:
    terms = config["train"]["checkpoint_selection"]["terms"]
    terms.update(
        {
            "lambda_paired_endpoint_active_share": 0.10,
            "lambda_paired_delta_active_share": 0.20,
            "lambda_paired_cash_endpoint_error": 0.05,
            "lambda_paired_cash_gap_error": 0.10,
            "lambda_paired_risk_gap_error": 0.05,
        }
    )


def make_endpoint_config(
    base_config: dict[str, Any],
    run_name: str,
    *,
    label_ablation: str = "none",
    label_seed: int = 90210,
    condition_on_rtg: bool = True,
    paired_supervision: bool = True,
    direct_utility: bool = True,
    conditioning: str = "monotone_mixture",
    fixed_cash_weight: float | None = None,
    preserve_pair_loss_with_bad_labels: bool = False,
) -> dict[str, Any]:
    # Build the loss first with real labels. V16 intentionally disabled paired
    # supervision for bad labels; V17 can preserve it for exact-loss controls.
    config = v16.make_lambda_config(
        base_config,
        run_name,
        conditioning=conditioning,
        condition_on_rtg=condition_on_rtg,
        label_ablation="none",
        paired_supervision=paired_supervision,
        direct_utility=direct_utility,
        fixed_cash_weight=fixed_cash_weight,
    )
    config["trajectories"].update(
        {
            "lambda_label_ablation": str(label_ablation),
            "lambda_label_ablation_seed": int(label_seed),
        }
    )
    if preserve_pair_loss_with_bad_labels and paired_supervision:
        config["train"]["paired_lambda_supervision"] = v16._paired_supervision(True)
        _restore_pair_selection_terms(config)
    config["study"].update(
        {
            "output_dir": str(V17_OUTPUT_DIR),
            "run_name": str(run_name),
            "seeds": [V17_SCREEN_SEED],
        }
    )
    return config


def make_standard_config(
    base_config: dict[str, Any],
    run_name: str,
    *,
    condition_on_rtg: bool,
) -> dict[str, Any]:
    config = v16.make_standard_config(
        base_config,
        run_name,
        condition_on_rtg=condition_on_rtg,
    )
    config["study"].update(
        {
            "output_dir": str(V17_OUTPUT_DIR),
            "run_name": str(run_name),
            "seeds": [V17_SCREEN_SEED],
        }
    )
    return config


def make_specs(
    mechanism_base: dict[str, Any],
    risky_base: dict[str, Any],
) -> list[dict[str, Any]]:
    mechanism_specs = [
        {
            "id": "M0_real_endpoint_full",
            "track": "mechanism",
            "model_type": "lambda",
            "question": "Can the full endpoint model learn the real consensus labels?",
            "config": make_endpoint_config(mechanism_base, "M0_real_endpoint_full"),
            "interaction": True,
        },
        {
            "id": "M1_shuffled_endpoint_full",
            "track": "mechanism",
            "model_type": "lambda",
            "question": "Does the exact same architecture and loss create a frontier with shuffled labels?",
            "config": make_endpoint_config(
                mechanism_base,
                "M1_shuffled_endpoint_full",
                label_ablation="shuffle",
                preserve_pair_loss_with_bad_labels=True,
            ),
        },
        {
            "id": "M2_reversed_endpoint_full",
            "track": "mechanism",
            "model_type": "lambda",
            "question": "Does reversing labels reverse the endpoint behavior under the same loss?",
            "config": make_endpoint_config(
                mechanism_base,
                "M2_reversed_endpoint_full",
                label_ablation="reverse",
                preserve_pair_loss_with_bad_labels=True,
            ),
        },
        {
            "id": "M3_constant_labels_no_pairs",
            "track": "mechanism",
            "model_type": "lambda",
            "question": "Can direct utility plus endpoint architecture create control with constant labels?",
            "config": make_endpoint_config(
                mechanism_base,
                "M3_constant_labels_no_pairs",
                label_ablation="constant",
                paired_supervision=False,
                direct_utility=True,
            ),
        },
        {
            "id": "M4_real_no_pairs",
            "track": "mechanism",
            "model_type": "lambda",
            "question": "How much of the real-label frontier remains without paired supervision?",
            "config": make_endpoint_config(
                mechanism_base,
                "M4_real_no_pairs",
                paired_supervision=False,
                direct_utility=True,
            ),
        },
        {
            "id": "M5_real_no_direct_utility",
            "track": "mechanism",
            "model_type": "lambda",
            "question": "How much of the frontier remains without direct portfolio utility?",
            "config": make_endpoint_config(
                mechanism_base,
                "M5_real_no_direct_utility",
                paired_supervision=True,
                direct_utility=False,
            ),
        },
        {
            "id": "M6_real_imitation_only",
            "track": "mechanism",
            "model_type": "lambda",
            "question": "Can endpoint architecture and labels work with imitation loss alone?",
            "config": make_endpoint_config(
                mechanism_base,
                "M6_real_imitation_only",
                paired_supervision=False,
                direct_utility=False,
            ),
        },
    ]
    risky_specs = [
        {
            "id": "R0_fixed_cash_lambda_rtg",
            "track": "risky_sleeve",
            "model_type": "lambda",
            "question": "Can lambda control risk through stock selection when cash is fixed?",
            "config": make_endpoint_config(
                risky_base,
                "R0_fixed_cash_lambda_rtg",
                fixed_cash_weight=V17_FIXED_CASH_WEIGHT,
            ),
            "interaction": True,
        },
        {
            "id": "R1_fixed_cash_lambda_no_rtg",
            "track": "risky_sleeve",
            "model_type": "lambda",
            "question": "Does the fixed-cash lambda frontier survive after removing RTG?",
            "config": make_endpoint_config(
                risky_base,
                "R1_fixed_cash_lambda_no_rtg",
                condition_on_rtg=False,
                fixed_cash_weight=V17_FIXED_CASH_WEIGHT,
            ),
            "interaction": True,
        },
        {
            "id": "R2_fixed_cash_imitation_only",
            "track": "risky_sleeve",
            "model_type": "lambda",
            "question": "Do diverse fixed-cash labels transfer without auxiliary objectives?",
            "config": make_endpoint_config(
                risky_base,
                "R2_fixed_cash_imitation_only",
                paired_supervision=False,
                direct_utility=False,
                fixed_cash_weight=V17_FIXED_CASH_WEIGHT,
            ),
        },
        {
            "id": "R3_fixed_cash_token_film",
            "track": "risky_sleeve",
            "model_type": "lambda",
            "question": "Does a flexible token/FiLM interface reproduce the fixed-cash frontier?",
            "config": make_endpoint_config(
                risky_base,
                "R3_fixed_cash_token_film",
                conditioning="token_film",
                fixed_cash_weight=V17_FIXED_CASH_WEIGHT,
            ),
        },
        {
            "id": "S0_standard_dt_rtg",
            "track": "risky_sleeve",
            "model_type": "standard",
            "question": "Does standard DT use RTG on the same fixed-cash teacher data?",
            "config": make_standard_config(
                risky_base,
                "S0_standard_dt_rtg",
                condition_on_rtg=True,
            ),
        },
        {
            "id": "S1_behavior_cloning",
            "track": "risky_sleeve",
            "model_type": "standard",
            "question": "Does RTG improve over state-only behavior cloning on identical data?",
            "config": make_standard_config(
                risky_base,
                "S1_behavior_cloning",
                condition_on_rtg=False,
            ),
        },
    ]
    return [*mechanism_specs, *risky_specs]


def specification_table(specs: Iterable[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        config = spec["config"]
        pair = config["train"]["paired_lambda_supervision"]
        utility = config["train"]["loss_weights"]["ex_ante_objective"]
        rows.append(
            {
                "study": spec["id"],
                "track": spec["track"],
                "model": spec["model_type"],
                "rtg": bool(config["model"].get("condition_on_rtg", True)),
                "lambda_interface": config["model"].get("lambda_conditioning", "n/a"),
                "labels": config["trajectories"].get("lambda_label_ablation", "none"),
                "paired_loss": bool(pair.get("enabled", False)),
                "direct_utility": bool(utility.get("enabled", False)),
                "fixed_cash": config["model"].get("fixed_cash_weight"),
                "teacher_variants": len(
                    config["trajectories"].get("factor_utility_base_variants", [])
                ),
                "max_updates": int(
                    config["train"]["epochs"] * config["train"]["max_train_batches"]
                ),
                "question": spec["question"],
            }
        )
    return pd.DataFrame(rows)


def selected_specs(
    specs: Iterable[dict[str, Any]],
    ids: Iterable[str],
) -> list[dict[str, Any]]:
    lookup = {spec["id"]: spec for spec in specs}
    missing = sorted(set(ids).difference(lookup))
    if missing:
        raise KeyError("Unknown V17 study ids: " + ", ".join(missing))
    return [lookup[study_id] for study_id in ids]


def _teacher_group_key(trajectory: dict[str, Any]) -> str:
    variant = dict(trajectory.get("variant", {}))
    for key in ["risk_aversion", "teacher_lambda", "lambda_grid"]:
        variant.pop(key, None)
    return json.dumps(
        {
            "strategy_name": str(trajectory.get("strategy_name", "")),
            "variant": variant,
        },
        sort_keys=True,
        default=str,
    )


def teacher_frontier_audit(
    prepared: dict[str, Any],
    dates: tuple[str, str] = ("2018-01-05", "2018-12-31"),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    bundle = prepared["train_bundle"]
    all_dates = pd.DatetimeIndex(bundle["dates"])
    selected = np.flatnonzero(
        (all_dates >= pd.Timestamp(dates[0])) & (all_dates <= pd.Timestamp(dates[1]))
    )
    if len(selected) == 0:
        raise ValueError(f"No teacher dates between {dates[0]} and {dates[1]}.")
    expected = np.asarray(bundle["ex_ante_expected_returns"], dtype=np.float64)[selected]
    idio = np.asarray(bundle["ex_ante_idiosyncratic_variance"], dtype=np.float64)[selected]
    beta = np.asarray(bundle["ex_ante_factor_beta"], dtype=np.float64)[selected]
    factor_variance = np.asarray(
        bundle["ex_ante_factor_variance"], dtype=np.float64
    )[selected].reshape(-1)
    forward = np.asarray(bundle["forward_returns"], dtype=np.float64)[selected]
    cash_label = str(bundle.get("cash_asset", {}).get("label", "CASH"))
    cash_index = list(bundle["permnos"]).index(cash_label)

    rows = []
    action_lookup: dict[tuple[str, float], np.ndarray] = {}
    for trajectory in prepared["trajectories"]:
        labels = np.asarray(trajectory["lambdas"], dtype=float)
        if not np.allclose(labels, labels[0]):
            raise ValueError("V17 teacher audit requires trajectory-wise lambda labels.")
        lambda_value = float(labels[0])
        group = _teacher_group_key(trajectory)
        actions = np.asarray(trajectory["actions"], dtype=np.float64)[selected]
        realized = np.sum(actions * forward, axis=1)
        expected_return = np.sum(actions * expected, axis=1)
        variance = np.sum(np.square(actions) * idio, axis=1)
        variance += factor_variance * np.square(np.sum(actions * beta, axis=1))

        risky = actions.copy()
        risky[:, cash_index] = 0.0
        risky /= np.clip(risky.sum(axis=1, keepdims=True), 1e-12, None)
        risky_return = np.sum(risky * expected, axis=1)
        risky_variance = np.sum(np.square(risky) * idio, axis=1)
        risky_variance += factor_variance * np.square(np.sum(risky * beta, axis=1))
        rows.append(
            {
                "teacher_group": group,
                "lambda_value": lambda_value,
                "annualized_return": compute_performance_metrics(
                    pd.Series(realized, index=all_dates[selected])
                )["annualized_return"],
                "annualized_volatility": compute_performance_metrics(
                    pd.Series(realized, index=all_dates[selected])
                )["annualized_volatility"],
                "ex_ante_expected_return": float(np.mean(expected_return)),
                "ex_ante_volatility": float(np.sqrt(np.mean(np.clip(variance, 0.0, None)))),
                "risky_ex_ante_expected_return": float(np.mean(risky_return)),
                "risky_ex_ante_volatility": float(
                    np.sqrt(np.mean(np.clip(risky_variance, 0.0, None)))
                ),
                "cash_weight": float(np.mean(actions[:, cash_index])),
                "effective_assets": float(
                    np.mean(1.0 / np.clip(np.square(actions).sum(axis=1), 1e-12, None))
                ),
            }
        )
        action_lookup[(group, lambda_value)] = actions

    detail = pd.DataFrame(rows).sort_values(["teacher_group", "lambda_value"])
    summary = (
        detail.groupby("lambda_value", as_index=False)
        .agg(
            trajectories=("teacher_group", "size"),
            annualized_return_mean=("annualized_return", "mean"),
            annualized_return_std=("annualized_return", "std"),
            annualized_volatility_mean=("annualized_volatility", "mean"),
            annualized_volatility_std=("annualized_volatility", "std"),
            ex_ante_expected_return_mean=("ex_ante_expected_return", "mean"),
            ex_ante_expected_return_std=("ex_ante_expected_return", "std"),
            ex_ante_volatility_mean=("ex_ante_volatility", "mean"),
            ex_ante_volatility_std=("ex_ante_volatility", "std"),
            risky_ex_ante_expected_return_mean=("risky_ex_ante_expected_return", "mean"),
            risky_ex_ante_volatility_mean=("risky_ex_ante_volatility", "mean"),
            cash_weight_mean=("cash_weight", "mean"),
            cash_weight_std=("cash_weight", "std"),
            effective_assets_mean=("effective_assets", "mean"),
        )
        .sort_values("lambda_value")
    )

    low_lambda = float(detail["lambda_value"].min())
    high_lambda = float(detail["lambda_value"].max())
    endpoint_rows = []
    for group, group_frame in detail.groupby("teacher_group"):
        low = group_frame[np.isclose(group_frame["lambda_value"], low_lambda)]
        high = group_frame[np.isclose(group_frame["lambda_value"], high_lambda)]
        if low.empty or high.empty:
            continue
        low_row, high_row = low.iloc[0], high.iloc[0]
        endpoint_rows.append(
            {
                "teacher_group": group,
                "return_delta": float(
                    high_row["annualized_return"] - low_row["annualized_return"]
                ),
                "volatility_delta": float(
                    high_row["annualized_volatility"]
                    - low_row["annualized_volatility"]
                ),
                "ex_ante_return_delta": float(
                    high_row["ex_ante_expected_return"]
                    - low_row["ex_ante_expected_return"]
                ),
                "ex_ante_volatility_delta": float(
                    high_row["ex_ante_volatility"] - low_row["ex_ante_volatility"]
                ),
                "risky_ex_ante_return_delta": float(
                    high_row["risky_ex_ante_expected_return"]
                    - low_row["risky_ex_ante_expected_return"]
                ),
                "risky_ex_ante_volatility_delta": float(
                    high_row["risky_ex_ante_volatility"]
                    - low_row["risky_ex_ante_volatility"]
                ),
                "cash_weight_delta": float(
                    high_row["cash_weight"] - low_row["cash_weight"]
                ),
                "endpoint_action_l1": float(
                    np.abs(
                        action_lookup[(group, high_lambda)]
                        - action_lookup[(group, low_lambda)]
                    )
                    .sum(axis=1)
                    .mean()
                ),
            }
        )
    endpoints = pd.DataFrame(endpoint_rows)
    return detail, summary, endpoints


def teacher_gate(
    detail: pd.DataFrame,
    endpoints: pd.DataFrame,
    *,
    fixed_cash: bool,
) -> tuple[bool, pd.DataFrame]:
    expected_trajectories = 72 if fixed_cash else 9
    minimum_per_lambda = 8 if fixed_cash else 1
    checks = [
        (
            "enough_teacher_trajectories",
            float(len(detail)),
            ">=",
            float(expected_trajectories),
            len(detail) >= expected_trajectories,
        ),
        (
            "balanced_lambda_coverage",
            float(detail.groupby("lambda_value").size().min()),
            ">=",
            float(minimum_per_lambda),
            int(detail.groupby("lambda_value").size().min()) >= minimum_per_lambda,
        ),
        (
            "endpoint_actions_are_separated",
            float(endpoints["endpoint_action_l1"].mean()),
            ">=",
            0.10,
            float(endpoints["endpoint_action_l1"].mean()) >= 0.10,
        ),
        (
            "risky_sleeve_expected_risk_decreases",
            float(endpoints["risky_ex_ante_volatility_delta"].mean()),
            "<=",
            -0.005,
            float(endpoints["risky_ex_ante_volatility_delta"].mean()) <= -0.005,
        ),
        (
            "risky_sleeve_risk_direction_fraction",
            float((endpoints["risky_ex_ante_volatility_delta"] < 0.0).mean()),
            ">=",
            0.75,
            float((endpoints["risky_ex_ante_volatility_delta"] < 0.0).mean()) >= 0.75,
        ),
    ]
    if fixed_cash:
        cash_error = float(np.abs(detail["cash_weight"] - V17_FIXED_CASH_WEIGHT).max())
        checks.append(
            (
                "cash_is_actually_fixed",
                cash_error,
                "<=",
                1e-4,
                cash_error <= 1e-4,
            )
        )
    table = pd.DataFrame(
        checks,
        columns=["check", "actual", "operator", "threshold", "passed"],
    )
    return bool(table["passed"].all()), table


def rtg_support_diagnostics(
    prepared: dict[str, Any],
    *,
    stride: int = 21,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    trajectories = prepared["trajectories"]
    lambdas = np.asarray(
        [float(np.asarray(item["lambdas"]).reshape(-1)[0]) for item in trajectories]
    )
    rows = []
    length = min(len(item["returns_to_go"]) for item in trajectories)
    for index in range(0, length, max(1, int(stride))):
        values = np.asarray(
            [float(item["returns_to_go"][index]) for item in trajectories],
            dtype=float,
        )
        frame = pd.DataFrame({"lambda_value": lambdas, "rtg": values})
        grouped = frame.groupby("lambda_value")["rtg"]
        q10 = grouped.quantile(0.10)
        q90 = grouped.quantile(0.90)
        pooled_q10, pooled_q90 = frame["rtg"].quantile([0.10, 0.90])
        pooled_width = max(float(pooled_q90 - pooled_q10), 1e-8)
        common_width = max(0.0, float(q90.min() - q10.max()))
        rows.append(
            {
                "step": int(index),
                "lambda_rtg_spearman": float(
                    frame["lambda_value"].corr(frame["rtg"], method="spearman")
                ),
                "mean_within_lambda_rtg_std": float(grouped.std().fillna(0.0).mean()),
                "common_support_fraction": float(
                    np.clip(common_width / pooled_width, 0.0, 1.0)
                ),
            }
        )
    by_step = pd.DataFrame(rows)
    summary = (
        by_step.drop(columns="step")
        .agg(["mean", "median", "std"])
        .T.reset_index()
        .rename(columns={"index": "diagnostic"})
    )
    return by_step, summary


def _config_fingerprint(config: dict[str, Any], model_type: str) -> str:
    payload = deepcopy(config)
    source_hashes = {}
    for source in [Path(__file__), Path("masked_full_universe.py")]:
        if source.exists():
            source_hashes[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    encoded = json.dumps(
        {
            "schema": V17_SCHEMA_VERSION,
            "model_type": model_type,
            "config": payload,
            "source_hashes": source_hashes,
        },
        sort_keys=True,
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def _json_ready(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def _load_cached_evidence(path: Path, fingerprint: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if payload.get("config_fingerprint") == fingerprint else None


def _history_row(study: dict[str, Any]) -> dict[str, Any]:
    history = full_universe_history_summary(study)
    numeric = history.mean(numeric_only=True)
    return {
        "epochs_run": float(numeric.get("epochs_run", np.nan)),
        "best_epoch": float(numeric.get("best_epoch", np.nan)),
        "best_val_selection_score": float(
            numeric.get("best_selection_score", np.nan)
        ),
        "best_val_loss": float(numeric.get("best_val_loss", np.nan)),
        "final_val_loss": float(numeric.get("final_val_loss", np.nan)),
        "best_train_fixed_loss": float(
            numeric.get("best_train_fixed_loss", np.nan)
        ),
        "final_train_fixed_loss": float(
            numeric.get("final_train_fixed_loss", np.nan)
        ),
    }


def _save_lambda_evaluation(evaluation: dict[str, Any], output_dir: Path) -> None:
    evaluation["all_metrics"].to_csv(output_dir / "lambda_metrics.csv", index=False)
    evaluation["summary_metrics"].to_csv(
        output_dir / "lambda_metrics_summary.csv", index=False
    )
    evaluation["all_policy_diagnostics"].to_csv(
        output_dir / "lambda_policy.csv", index=False
    )
    evaluation["summary_policy_diagnostics"].to_csv(
        output_dir / "lambda_policy_summary.csv", index=False
    )
    evaluation["lambda_monotonicity"].to_csv(
        output_dir / "lambda_monotonicity.csv", index=False
    )


def _surface_effects(
    metrics: pd.DataFrame,
    actions: pd.DataFrame,
) -> pd.DataFrame:
    rows = []
    for seed, seed_metrics in metrics.groupby("seed"):
        lambdas = sorted(seed_metrics["lambda_value"].unique())
        targets = sorted(seed_metrics["target_rtg"].unique())
        low_lambda, high_lambda = lambdas[0], lambdas[-1]
        low_rtg, high_rtg = targets[0], targets[-1]

        def mean_delta(axis: str, metric: str) -> float:
            if axis == "lambda":
                deltas = []
                for target in targets:
                    block = seed_metrics[np.isclose(seed_metrics["target_rtg"], target)]
                    low = block[np.isclose(block["lambda_value"], low_lambda)].iloc[0]
                    high = block[np.isclose(block["lambda_value"], high_lambda)].iloc[0]
                    deltas.append(float(high[metric] - low[metric]))
                return float(np.mean(deltas))
            deltas = []
            for lambda_value in lambdas:
                block = seed_metrics[np.isclose(seed_metrics["lambda_value"], lambda_value)]
                low = block[np.isclose(block["target_rtg"], low_rtg)].iloc[0]
                high = block[np.isclose(block["target_rtg"], high_rtg)].iloc[0]
                deltas.append(float(high[metric] - low[metric]))
            return float(np.mean(deltas))

        seed_actions = actions[actions["seed"] == seed]
        rows.append(
            {
                "seed": int(seed),
                "lambda_action_l1_mean": float(
                    seed_actions.query("axis == 'lambda'")["endpoint_action_l1"].mean()
                ),
                "rtg_action_l1_mean": float(
                    seed_actions.query("axis == 'rtg'")["endpoint_action_l1"].mean()
                ),
                "lambda_return_effect": mean_delta("lambda", "annualized_return"),
                "lambda_volatility_effect": mean_delta(
                    "lambda", "annualized_volatility"
                ),
                "rtg_return_effect": mean_delta("rtg", "annualized_return"),
                "rtg_volatility_effect": mean_delta("rtg", "annualized_volatility"),
            }
        )
    return pd.DataFrame(rows)


def evaluate_lambda_rtg_surface(
    study: dict[str, Any],
    config: dict[str, Any],
    dates: tuple[str, str],
    rtg_targets: list[float],
    lambda_values: tuple[float, ...] = (0.05, 1.0, 20.0),
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    selected_targets = [
        float(rtg_targets[0]),
        float(rtg_targets[len(rtg_targets) // 2]),
        float(rtg_targets[-1]),
    ]
    metric_rows = []
    action_rows = []
    for seed, run in study["seed_runs"].items():
        results: dict[tuple[float, float], dict[str, Any]] = {}
        for target in selected_targets:
            target_config = v16._target_config(config, target)
            for lambda_value in lambda_values:
                result = backtest_masked_model(
                    model=run["model"],
                    bundle=study["bundle"],
                    normalizer=run["dataset"].normalizer,
                    config=target_config,
                    start_date=dates[0],
                    end_date=dates[1],
                    device=torch.device(run["device"]),
                    model_name=f"lambda_{lambda_value:g}_rtg_{target:+.4f}",
                    family="lambda_dt",
                    lambda_value=float(lambda_value),
                )
                results[(target, float(lambda_value))] = result
                metric_rows.append(
                    {
                        "seed": int(seed),
                        "target_rtg": target,
                        "lambda_value": float(lambda_value),
                        **compute_performance_metrics(result["daily_returns"]),
                    }
                )
        for target in selected_targets:
            low = results[(target, float(lambda_values[0]))]["weights"].to_numpy()
            high = results[(target, float(lambda_values[-1]))]["weights"].to_numpy()
            action_rows.append(
                {
                    "seed": int(seed),
                    "axis": "lambda",
                    "held_constant": target,
                    "endpoint_action_l1": float(
                        np.abs(low - high).sum(axis=1).mean()
                    ),
                }
            )
        for lambda_value in lambda_values:
            low = results[(selected_targets[0], float(lambda_value))][
                "weights"
            ].to_numpy()
            high = results[(selected_targets[-1], float(lambda_value))][
                "weights"
            ].to_numpy()
            action_rows.append(
                {
                    "seed": int(seed),
                    "axis": "rtg",
                    "held_constant": float(lambda_value),
                    "endpoint_action_l1": float(
                        np.abs(low - high).sum(axis=1).mean()
                    ),
                }
            )
    metrics = pd.DataFrame(metric_rows)
    actions = pd.DataFrame(action_rows)
    return metrics, actions, _surface_effects(metrics, actions)


def run_spec(
    spec: dict[str, Any],
    *,
    stage: str,
    dates: tuple[str, str],
    seeds: list[int],
    rtg_targets: list[float],
    force: bool = False,
) -> dict[str, Any]:
    config = deepcopy(spec["config"])
    config["study"]["seeds"] = list(seeds)
    config["study"]["resume_checkpoints"] = not bool(force)
    fingerprint = _config_fingerprint(config, spec["model_type"])
    output_dir = V17_OUTPUT_DIR / spec["id"] / stage
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = output_dir / "evidence.json"
    if not force:
        cached = _load_cached_evidence(evidence_path, fingerprint)
        if cached is not None:
            print(f"Skipping completed {stage} result for {spec['id']}.")
            return cached

    print(f"\nRunning {stage} / {spec['id']}: {spec['question']}")
    study = run_masked_full_universe_study(config, spec["id"], spec["model_type"])
    row: dict[str, Any] = {
        "study": spec["id"],
        "track": spec["track"],
        "stage": stage,
        "question": spec["question"],
        "model_type": spec["model_type"],
        "seed_count": len(seeds),
        "seeds": ",".join(str(seed) for seed in seeds),
        "config_fingerprint": fingerprint,
        **_history_row(study),
    }

    if spec["model_type"] == "standard":
        metrics, policy, response, _ = v16.evaluate_standard_rtg_grid(
            study, config, dates, rtg_targets
        )
        metrics.to_csv(output_dir / "rtg_metrics.csv", index=False)
        policy.to_csv(output_dir / "rtg_policy.csv", index=False)
        response.to_csv(output_dir / "rtg_response.csv", index=False)
        for column in response.columns:
            if column != "seed":
                row[column] = float(response[column].mean())
        median_target = float(rtg_targets[len(rtg_targets) // 2])
        selected = metrics[np.isclose(metrics["target_rtg"], median_target)]
        for column in [
            "annualized_return",
            "annualized_volatility",
            "downside_deviation",
            "max_drawdown",
            "sharpe",
        ]:
            row[column] = float(selected[column].mean())
    else:
        evaluation = v16.evaluate_lambda_grid(study, config, dates, stage)
        _save_lambda_evaluation(evaluation, output_dir)
        evidence, ex_ante, ex_ante_summary = v13.frontier_evidence(
            spec["id"], evaluation, study["bundle"]
        )
        ex_ante.to_csv(output_dir / "ex_ante_by_seed.csv", index=False)
        ex_ante_summary.to_csv(output_dir / "ex_ante_summary.csv", index=False)
        sleeve_metrics, sleeve_policy, sleeve_endpoints = v14.portfolio_sleeve_diagnostics(
            evaluation,
            study["bundle"],
            fixed_cash_weight=V17_FIXED_CASH_WEIGHT,
        )
        sleeve_metrics.to_csv(output_dir / "sleeve_metrics.csv", index=False)
        sleeve_policy.to_csv(output_dir / "sleeve_policy.csv", index=False)
        sleeve_endpoints.to_csv(output_dir / "sleeve_endpoints.csv", index=False)
        row.update(evidence)
        risky = sleeve_endpoints.query("sleeve == 'risky_sleeve_only'")
        if not risky.empty:
            row["risky_sleeve_action_l1"] = float(
                risky["endpoint_action_l1"].mean()
            )
            row["risky_sleeve_return_delta"] = float(risky["return_delta"].mean())
            row["risky_sleeve_volatility_delta"] = float(
                risky["volatility_delta"].mean()
            )
            row["risky_sleeve_downside_delta"] = float(
                risky["downside_delta"].mean()
            )
        if bool(spec.get("interaction", False)):
            surface_metrics, surface_actions, surface_effects = evaluate_lambda_rtg_surface(
                study, config, dates, rtg_targets
            )
            surface_metrics.to_csv(output_dir / "lambda_rtg_surface_metrics.csv", index=False)
            surface_actions.to_csv(output_dir / "lambda_rtg_surface_actions.csv", index=False)
            surface_effects.to_csv(output_dir / "lambda_rtg_surface_effects.csv", index=False)
            for column in surface_effects.columns:
                if column != "seed":
                    row[f"surface_{column}"] = float(surface_effects[column].mean())
        if stage.startswith("confirmation"):
            bootstrap = paired_endpoint_block_bootstrap(
                evaluation,
                resamples=500,
                block_length=21,
                seed=314159,
            )
            bootstrap.to_csv(output_dir / "paired_endpoint_bootstrap.csv", index=False)
            v13.export_representative_weights(
                evaluation,
                output_dir / "portfolio_weights",
                lambdas=(min(V17_LAMBDAS), 1.0, max(V17_LAMBDAS)),
            )

    evidence_path.write_text(
        json.dumps(row, indent=2, default=_json_ready),
        encoding="utf-8",
    )
    compact_masked_study_in_place(study)
    del study
    gc.collect()
    return row


def run_suite(
    specs: Iterable[dict[str, Any]],
    *,
    stage: str,
    dates: tuple[str, str],
    seeds: list[int],
    rtg_targets: list[float],
    force: bool = False,
) -> pd.DataFrame:
    rows = []
    master_path = V17_OUTPUT_DIR / f"{stage}_evidence.csv"
    for spec in specs:
        row = run_spec(
            spec,
            stage=stage,
            dates=dates,
            seeds=seeds,
            rtg_targets=rtg_targets,
            force=force,
        )
        rows.append(row)
        prior = pd.read_csv(master_path) if master_path.exists() else pd.DataFrame()
        combined = pd.concat([prior, pd.DataFrame(rows)], ignore_index=True)
        combined = combined.drop_duplicates(
            ["study", "stage", "config_fingerprint"], keep="last"
        )
        V17_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        combined.to_csv(master_path, index=False)
    return pd.DataFrame(rows)


def load_stage_evidence(stage: str) -> pd.DataFrame:
    path = V17_OUTPUT_DIR / f"{stage}_evidence.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def evaluate_untrained_prior(
    config: dict[str, Any],
    *,
    dates: tuple[str, str] = V17_SCREEN_DATES,
) -> dict[str, Any]:
    output_dir = V17_OUTPUT_DIR / "U0_untrained_endpoint_prior" / "screen_2019"
    output_dir.mkdir(parents=True, exist_ok=True)
    prepared = prepare_masked_full_universe_data(config)
    evaluation, evidence = v14.evaluate_untrained_lambda_prior(config, prepared, dates)
    _save_lambda_evaluation(evaluation, output_dir)
    (output_dir / "evidence.json").write_text(
        json.dumps(evidence, indent=2, default=_json_ready),
        encoding="utf-8",
    )
    del prepared
    gc.collect()
    return evidence


def evaluate_fixed_cash_baselines(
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
    cash_label = str(bundle.get("cash_asset", {}).get("label", "CASH"))
    cash_index = list(bundle["permnos"]).index(cash_label)
    risky_bundle = dict(bundle)
    risky_mask = np.asarray(bundle["tradable_mask"], dtype=np.float32).copy()
    risky_mask[:, cash_index] = 0.0
    risky_bundle["tradable_mask"] = risky_mask
    results = []
    for name, variant in variants.items():
        result = v13._backtest_reference_with_warmup(name, variant, risky_bundle, dates)
        weights = result["weights"].to_numpy(dtype=float)
        row_mask = risky_mask[
            pd.DatetimeIndex(bundle["dates"]).get_indexer(result["weights"].index)
        ]
        weights[:, cash_index] = 0.0
        weights *= row_mask
        totals = weights.sum(axis=1, keepdims=True)
        fallback = row_mask / np.clip(row_mask.sum(axis=1, keepdims=True), 1.0, None)
        risky_weights = np.where(totals > 1e-12, weights / np.clip(totals, 1e-12, None), fallback)
        fixed = risky_weights * (1.0 - V17_FIXED_CASH_WEIGHT)
        fixed[:, cash_index] = V17_FIXED_CASH_WEIGHT
        date_locations = pd.DatetimeIndex(bundle["dates"]).get_indexer(result["weights"].index)
        rewards = np.sum(
            fixed * np.asarray(bundle["forward_returns"])[date_locations],
            axis=1,
        )
        result["model_name"] = f"{name}_fixed_cash"
        result["daily_returns"] = pd.Series(
            rewards,
            index=result["weights"].index,
            name=result["model_name"],
        )
        result["weights"] = pd.DataFrame(
            fixed,
            index=result["weights"].index,
            columns=bundle["permnos"],
        )
        results.append(result)
    metrics, policy = results_to_tables(results)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "fixed_cash_baseline_metrics.csv", index=False)
    policy.to_csv(output_dir / "fixed_cash_baseline_policy.csv", index=False)
    return metrics, policy


def mechanism_contrasts(evidence: pd.DataFrame) -> pd.DataFrame:
    if evidence.empty:
        return pd.DataFrame()
    indexed = evidence.drop_duplicates("study", keep="last").set_index("study")
    rows = []

    def add(treatment: str, control: str, question: str) -> None:
        if treatment not in indexed.index or control not in indexed.index:
            return
        for metric in [
            "endpoint_action_l1",
            "volatility_delta",
            "risky_sleeve_volatility_delta",
            "cash_weight_delta",
        ]:
            if metric not in indexed.columns:
                continue
            treatment_value = pd.to_numeric(indexed.loc[treatment, metric], errors="coerce")
            control_value = pd.to_numeric(indexed.loc[control, metric], errors="coerce")
            rows.append(
                {
                    "question": question,
                    "metric": metric,
                    "treatment": treatment,
                    "control": control,
                    "treatment_value": treatment_value,
                    "control_value": control_value,
                    "difference": treatment_value - control_value,
                }
            )

    add(
        "M0_real_endpoint_full",
        "M1_shuffled_endpoint_full",
        "real labels versus exact-loss shuffled labels",
    )
    add(
        "M0_real_endpoint_full",
        "M4_real_no_pairs",
        "paired endpoint supervision contribution",
    )
    add(
        "M0_real_endpoint_full",
        "M5_real_no_direct_utility",
        "direct utility contribution",
    )
    add(
        "R0_fixed_cash_lambda_rtg",
        "R1_fixed_cash_lambda_no_rtg",
        "RTG contribution inside fixed-cash lambda-DT",
    )
    add(
        "R0_fixed_cash_lambda_rtg",
        "R2_fixed_cash_imitation_only",
        "auxiliary objectives on diverse fixed-cash teachers",
    )
    return pd.DataFrame(rows)


def confirmation_gate(
    evidence: pd.DataFrame,
    *,
    teacher_gate_passed: bool,
) -> tuple[bool, pd.DataFrame]:
    """Prevent expensive multi-seed runs when the one-seed screen is uninformative."""
    indexed = (
        evidence.drop_duplicates("study", keep="last").set_index("study")
        if not evidence.empty
        else pd.DataFrame()
    )

    def value(study: str, column: str) -> float:
        if study not in indexed.index or column not in indexed.columns:
            return np.nan
        return float(pd.to_numeric(indexed.loc[study, column], errors="coerce"))

    main_action = value("R0_fixed_cash_lambda_rtg", "endpoint_action_l1")
    main_volatility = value("R0_fixed_cash_lambda_rtg", "volatility_delta")
    risky_volatility = value(
        "R0_fixed_cash_lambda_rtg", "risky_sleeve_volatility_delta"
    )
    cash_delta = value("R0_fixed_cash_lambda_rtg", "cash_weight_delta")
    real_action = value("M0_real_endpoint_full", "endpoint_action_l1")
    shuffled_action = value("M1_shuffled_endpoint_full", "endpoint_action_l1")
    reversed_volatility = value("M2_reversed_endpoint_full", "volatility_delta")
    standard_rtg_action = value("S0_standard_dt_rtg", "rtg_endpoint_action_l1")
    cloning_rtg_action = value("S1_behavior_cloning", "rtg_endpoint_action_l1")

    rows = [
        {
            "check": "fixed_cash_teacher_gate",
            "actual": float(teacher_gate_passed),
            "operator": "==",
            "threshold": 1.0,
            "required": True,
            "passed": bool(teacher_gate_passed),
        },
        {
            "check": "candidate_changes_endpoint_actions",
            "actual": main_action,
            "operator": ">=",
            "threshold": 0.05,
            "required": True,
            "passed": bool(np.isfinite(main_action) and main_action >= 0.05),
        },
        {
            "check": "candidate_lowers_realized_volatility",
            "actual": main_volatility,
            "operator": "<=",
            "threshold": -0.002,
            "required": True,
            "passed": bool(
                np.isfinite(main_volatility) and main_volatility <= -0.002
            ),
        },
        {
            "check": "candidate_lowers_risky_sleeve_volatility",
            "actual": risky_volatility,
            "operator": "<=",
            "threshold": -0.002,
            "required": True,
            "passed": bool(
                np.isfinite(risky_volatility) and risky_volatility <= -0.002
            ),
        },
        {
            "check": "candidate_keeps_cash_fixed",
            "actual": abs(cash_delta) if np.isfinite(cash_delta) else np.nan,
            "operator": "<=",
            "threshold": 1e-3,
            "required": True,
            "passed": bool(np.isfinite(cash_delta) and abs(cash_delta) <= 1e-3),
        },
        {
            "check": "real_labels_separate_more_than_shuffled",
            "actual": (
                real_action - shuffled_action
                if np.isfinite(real_action) and np.isfinite(shuffled_action)
                else np.nan
            ),
            "operator": ">",
            "threshold": 0.0,
            "required": True,
            "passed": bool(
                np.isfinite(real_action)
                and np.isfinite(shuffled_action)
                and real_action > shuffled_action
            ),
        },
        {
            "check": "reversed_labels_reverse_risk_direction",
            "actual": reversed_volatility,
            "operator": ">",
            "threshold": 0.0,
            "required": True,
            "passed": bool(
                np.isfinite(reversed_volatility) and reversed_volatility > 0.0
            ),
        },
        {
            "check": "standard_dt_responds_to_rtg",
            "actual": standard_rtg_action,
            "operator": ">=",
            "threshold": 0.02,
            "required": False,
            "passed": bool(
                np.isfinite(standard_rtg_action) and standard_rtg_action >= 0.02
            ),
        },
        {
            "check": "behavior_cloning_is_rtg_invariant",
            "actual": cloning_rtg_action,
            "operator": "<=",
            "threshold": 1e-5,
            "required": False,
            "passed": bool(
                np.isfinite(cloning_rtg_action) and cloning_rtg_action <= 1e-5
            ),
        },
    ]
    table = pd.DataFrame(rows)
    required = table[table["required"]]
    return bool(required["passed"].all()), table


def claim_scorecard(
    evidence: pd.DataFrame,
    *,
    teacher_gate_passed: bool,
) -> pd.DataFrame:
    indexed = (
        evidence.drop_duplicates("study", keep="last").set_index("study")
        if not evidence.empty
        else pd.DataFrame()
    )

    def value(study: str, column: str, default: float = np.nan) -> float:
        if study not in indexed.index or column not in indexed.columns:
            return default
        return float(pd.to_numeric(indexed.loc[study, column], errors="coerce"))

    main_vol = value("R0_fixed_cash_lambda_rtg", "volatility_delta")
    main_risky_vol = value(
        "R0_fixed_cash_lambda_rtg", "risky_sleeve_volatility_delta"
    )
    main_cash = value("R0_fixed_cash_lambda_rtg", "cash_weight_delta")
    real_separation = value("M0_real_endpoint_full", "endpoint_action_l1")
    shuffled_separation = value("M1_shuffled_endpoint_full", "endpoint_action_l1")
    reversed_vol = value("M2_reversed_endpoint_full", "volatility_delta")
    standard_rtg = value("S0_standard_dt_rtg", "rtg_endpoint_action_l1")
    bc_rtg = value("S1_behavior_cloning", "rtg_endpoint_action_l1")
    standard_return = value("S0_standard_dt_rtg", "annualized_return")
    bc_return = value("S1_behavior_cloning", "annualized_return")
    return pd.DataFrame(
        [
            {
                "claim": "Fixed-cash teachers span an ordered risky-sleeve frontier",
                "passed": bool(teacher_gate_passed),
                "evidence": float(teacher_gate_passed),
            },
            {
                "claim": "High lambda lowers out-of-sample volatility with cash fixed",
                "passed": bool(np.isfinite(main_vol) and main_vol <= -0.005),
                "evidence": main_vol,
            },
            {
                "claim": "High lambda lowers risky-sleeve volatility",
                "passed": bool(np.isfinite(main_risky_vol) and main_risky_vol <= -0.005),
                "evidence": main_risky_vol,
            },
            {
                "claim": "The learned frontier is not caused by changing cash",
                "passed": bool(np.isfinite(main_cash) and abs(main_cash) <= 1e-3),
                "evidence": main_cash,
            },
            {
                "claim": "Real labels separate actions more than exact-loss shuffled labels",
                "passed": bool(
                    np.isfinite(real_separation)
                    and np.isfinite(shuffled_separation)
                    and real_separation > shuffled_separation
                ),
                "evidence": real_separation - shuffled_separation,
            },
            {
                "claim": "Reversing labels reverses the realized risk direction",
                "passed": bool(np.isfinite(reversed_vol) and reversed_vol > 0.0),
                "evidence": reversed_vol,
            },
            {
                "claim": "Standard DT responds to requested RTG",
                "passed": bool(np.isfinite(standard_rtg) and standard_rtg >= 0.02),
                "evidence": standard_rtg,
            },
            {
                "claim": "RTG-off behavior cloning is invariant to requested RTG",
                "passed": bool(np.isfinite(bc_rtg) and bc_rtg <= 1e-5),
                "evidence": bc_rtg,
            },
            {
                "claim": "RTG improves confirmation return over behavior cloning",
                "passed": bool(
                    np.isfinite(standard_return)
                    and np.isfinite(bc_return)
                    and standard_return > bc_return
                ),
                "evidence": standard_return - bc_return,
            },
            {
                "claim": "A researcher-unseen 2025+ holdout has been evaluated",
                "passed": False,
                "evidence": np.nan,
            },
        ]
    )


def plot_teacher_frontier(summary: pd.DataFrame) -> plt.Figure:
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    panels = [
        ("ex_ante_expected_return_mean", "Expected return", "Expected return"),
        ("risky_ex_ante_volatility_mean", "Risky-sleeve volatility", "Ex-ante volatility"),
        ("cash_weight_mean", "Cash weight", "Weight"),
    ]
    for axis, (column, title, ylabel) in zip(axes, panels):
        axis.plot(summary["lambda_value"], summary[column], marker="o", color="#176b87")
        axis.set_xscale("log")
        axis.set(title=title, xlabel="lambda", ylabel=ylabel)
        axis.grid(alpha=0.25)
    figure.suptitle("V17 fixed-cash teacher frontier", y=1.03)
    figure.tight_layout()
    V17_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(V17_OUTPUT_DIR / "teacher_frontier.png", dpi=180, bbox_inches="tight")
    return figure


def plot_lambda_comparison(
    studies: Iterable[str],
    *,
    stage: str,
) -> plt.Figure:
    figure, axes = plt.subplots(1, 4, figsize=(21, 4.2))
    panels = [
        ("annualized_return_mean", "Return vs lambda", "Annualized return"),
        ("annualized_volatility_mean", "Volatility vs lambda", "Annualized volatility"),
        ("max_drawdown_mean", "Drawdown vs lambda", "Max drawdown"),
        ("avg_effective_assets_mean", "Effective assets vs lambda", "Effective assets"),
    ]
    for study in studies:
        metric_path = V17_OUTPUT_DIR / study / stage / "lambda_metrics_summary.csv"
        policy_path = V17_OUTPUT_DIR / study / stage / "lambda_policy_summary.csv"
        if not metric_path.exists() or not policy_path.exists():
            continue
        metrics = pd.read_csv(metric_path).query("family == 'lambda_dt'")
        policy = pd.read_csv(policy_path).query("family == 'lambda_dt'")
        frame = metrics.merge(
            policy,
            on=["model_name", "family", "lambda_value"],
            how="left",
        ).sort_values("lambda_value")
        for axis, (column, _, _) in zip(axes, panels):
            line = axis.plot(
                frame["lambda_value"],
                frame[column],
                marker="o",
                label=study,
            )[0]
            std_column = column.removesuffix("_mean") + "_std"
            if std_column in frame.columns:
                mean = frame[column].to_numpy(float)
                std = frame[std_column].fillna(0.0).to_numpy(float)
                axis.fill_between(
                    frame["lambda_value"].to_numpy(float),
                    mean - std,
                    mean + std,
                    color=line.get_color(),
                    alpha=0.10,
                )
    for axis, (_, title, ylabel) in zip(axes, panels):
        axis.set_xscale("log")
        axis.set(title=title, xlabel="lambda", ylabel=ylabel)
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    figure.tight_layout()
    V17_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        V17_OUTPUT_DIR / f"{stage}_lambda_comparison.png",
        dpi=180,
        bbox_inches="tight",
    )
    return figure


def plot_risk_return_frontier(
    study: str,
    *,
    stage: str,
    baseline_metrics: pd.DataFrame | None = None,
) -> plt.Figure:
    metrics = pd.read_csv(
        V17_OUTPUT_DIR / study / stage / "lambda_metrics_summary.csv"
    ).query("family == 'lambda_dt'")
    metrics = metrics.sort_values("lambda_value")
    figure, axis = plt.subplots(figsize=(8.5, 6))
    axis.plot(
        metrics["annualized_volatility_mean"],
        metrics["annualized_return_mean"],
        marker="o",
        linewidth=2,
        color="#176b87",
        label=study,
    )
    for _, row in metrics.iterrows():
        axis.annotate(
            f"{row['lambda_value']:g}",
            (row["annualized_volatility_mean"], row["annualized_return_mean"]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    if baseline_metrics is not None and not baseline_metrics.empty:
        axis.scatter(
            baseline_metrics["annualized_volatility"],
            baseline_metrics["annualized_return"],
            marker="x",
            color="#c2410c",
            label="fixed-cash baselines",
        )
        for _, row in baseline_metrics.iterrows():
            axis.annotate(
                str(row["model_name"]).replace("_fixed_cash", ""),
                (row["annualized_volatility"], row["annualized_return"]),
                xytext=(4, -10),
                textcoords="offset points",
                fontsize=7,
            )
    axis.set(
        title="Out-of-sample fixed-cash risk-return frontier",
        xlabel="Annualized volatility",
        ylabel="Annualized return",
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(
        V17_OUTPUT_DIR / f"{stage}_risk_return_frontier.png",
        dpi=180,
        bbox_inches="tight",
    )
    return figure


def plot_rtg_lambda_surface(
    study: str,
    *,
    stage: str,
) -> plt.Figure:
    path = V17_OUTPUT_DIR / study / stage / "lambda_rtg_surface_metrics.csv"
    frame = pd.read_csv(path).groupby(
        ["target_rtg", "lambda_value"], as_index=False
    ).mean(numeric_only=True)
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    for axis, metric, title in [
        (axes[0], "annualized_return", "Return"),
        (axes[1], "annualized_volatility", "Volatility"),
        (axes[2], "max_drawdown", "Max drawdown"),
    ]:
        pivot = frame.pivot(index="target_rtg", columns="lambda_value", values=metric)
        image = axis.imshow(pivot.to_numpy(), aspect="auto", origin="lower", cmap="viridis")
        axis.set_xticks(range(len(pivot.columns)), [f"{value:g}" for value in pivot.columns])
        axis.set_yticks(range(len(pivot.index)), [f"{value:.3f}" for value in pivot.index])
        axis.set(title=title, xlabel="lambda", ylabel="requested RTG")
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.suptitle(f"Lambda x RTG response: {study}", y=1.02)
    figure.tight_layout()
    figure.savefig(
        V17_OUTPUT_DIR / f"{stage}_{study}_rtg_lambda_surface.png",
        dpi=180,
        bbox_inches="tight",
    )
    return figure


def plot_training_diagnostics(
    studies: Iterable[str],
) -> plt.Figure:
    studies = list(studies)
    figure, axes = plt.subplots(
        len(studies),
        2,
        figsize=(13, max(3.5, 3.2 * len(studies))),
        squeeze=False,
    )
    for row_index, study in enumerate(studies):
        for history_path in sorted((V17_OUTPUT_DIR / study).glob("seed_*/training_history.csv")):
            seed = history_path.parent.name.replace("seed_", "")
            history = pd.read_csv(history_path)
            axes[row_index, 0].plot(
                history["epoch"],
                history["val_fixed_loss"],
                label=f"seed {seed}",
            )
            axes[row_index, 1].plot(
                history["epoch"],
                history["val_selection_score"],
                label=f"seed {seed}",
            )
        axes[row_index, 0].set_title(f"{study}: fixed validation objective")
        axes[row_index, 1].set_title(f"{study}: checkpoint selection")
        for axis in axes[row_index]:
            axis.set_xlabel("epoch")
            axis.grid(alpha=0.25)
            axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(
        V17_OUTPUT_DIR / "training_diagnostics.png",
        dpi=180,
        bbox_inches="tight",
    )
    return figure


def write_freeze_manifest(
    scorecard: pd.DataFrame,
    evidence: pd.DataFrame,
    candidate_id: str = "R0_fixed_cash_lambda_rtg",
) -> dict[str, Any]:
    required = scorecard.iloc[:8]
    ready = bool(required["passed"].all())
    candidate = evidence[evidence["study"] == candidate_id]
    fingerprint = None if candidate.empty else str(candidate.iloc[-1]["config_fingerprint"])
    manifest = {
        "schema_version": V17_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "candidate": candidate_id,
        "candidate_config_fingerprint": fingerprint,
        "ready_to_freeze": ready,
        "confirmation_dates": list(V17_CONFIRMATION_DATES),
        "retrospective_holdout_dates": list(V17_RESEARCH_HOLDOUT_DATES),
        "publication_holdout": "2025 onward",
        "publication_holdout_opened": False,
        "warning": (
            "Do not evaluate a fresh 2025+ holdout until the candidate, metrics, "
            "and pass/fail thresholds are frozen."
        ),
    }
    V17_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (V17_OUTPUT_DIR / "candidate_freeze_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )
    return manifest


__all__ = [
    "V17_CONFIRMATION_DATES",
    "V17_CONFIRMATION_SEEDS",
    "V17_FIXED_CASH_WEIGHT",
    "V17_LAMBDAS",
    "V17_MAIN_CONFIRMATION_IDS",
    "V17_MECHANISM_CONFIRMATION_IDS",
    "V17_MECHANISM_SEEDS",
    "V17_OUTPUT_DIR",
    "V17_RESEARCH_HOLDOUT_DATES",
    "V17_SCREEN_DATES",
    "claim_scorecard",
    "evaluate_fixed_cash_baselines",
    "evaluate_untrained_prior",
    "load_stage_evidence",
    "make_mechanism_base_config",
    "make_risky_base_config",
    "make_specs",
    "mechanism_contrasts",
    "plot_lambda_comparison",
    "plot_risk_return_frontier",
    "plot_rtg_lambda_surface",
    "plot_teacher_frontier",
    "plot_training_diagnostics",
    "prepare_masked_full_universe_data",
    "protocol_table",
    "rtg_support_diagnostics",
    "run_suite",
    "selected_specs",
    "specification_table",
    "teacher_frontier_audit",
    "teacher_gate",
    "v16",
    "write_freeze_manifest",
]

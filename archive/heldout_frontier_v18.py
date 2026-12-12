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

import frontier_recovery_v13 as v13
import frontier_publication_v14 as v14
import lambda_mechanism_v16 as v16
import lambda_mechanism_v17 as v17
from frontier_recovery import paired_endpoint_block_bootstrap
from masked_full_universe import (
    build_masked_dataloaders,
    compact_masked_study_in_place,
    full_universe_history_summary,
    prepare_masked_full_universe_data,
    run_masked_full_universe_study,
)


V18_SCHEMA_VERSION = 4
V18_LAMBDAS = list(v17.V17_LAMBDAS)
V18_SCREEN_SEED = 42
V18_CONFIRMATION_SEEDS = [42, 84, 126]
V18_VALIDATION_DATES = ("2021-01-04", "2021-12-31")
V18_TEST_DATES = ("2022-01-03", "2024-12-31")
V18_OUTPUT_DIR = Path("data/outputs/heldout_frontier_v18")
V18_FIXED_CASH_WEIGHT = 0.05


def protocol_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "partition": "asset selection",
                "dates": "2012-01-01 to 2020-09-30",
                "role": "coverage-only 500-stock development universe",
            },
            {
                "partition": "teacher construction",
                "dates": "2012-01-01 to 2021-12-31",
                "role": "past-only factor estimates and fixed-cash consensus actions",
            },
            {
                "partition": "gradient training",
                "dates": "2012-01-01 to 2020 minus a 63-session embargo",
                "role": "optimizer updates only",
            },
            {
                "partition": "checkpoint validation",
                "dates": f"{V18_VALIDATION_DATES[0]} to {V18_VALIDATION_DATES[1]}",
                "role": "checkpoint selection, candidate selection, and gates",
            },
            {
                "partition": "locked model-held-out test",
                "dates": f"{V18_TEST_DATES[0]} to {V18_TEST_DATES[1]}",
                "role": "opened once after the candidate passes validation gates",
            },
            {
                "partition": "researcher-holdout caveat",
                "dates": f"{V18_TEST_DATES[0]} to {V18_TEST_DATES[1]}",
                "role": "model-unseen, but inspected by earlier project versions",
            },
        ]
    )


def _annual_boundaries() -> list[str]:
    return [f"{year}-12-31" for year in range(2012, 2022)]


def _teacher_variants() -> list[dict[str, Any]]:
    return [
        {
            "max_equity_weight": max_weight,
            "cash_cap": V18_FIXED_CASH_WEIGHT,
            "rebalance": rebalance,
        }
        for max_weight in [0.01, 0.02, 0.04]
        for rebalance in [10, 21, 42]
    ]


def teacher_config() -> dict[str, Any]:
    config = deepcopy(v17.risky_sleeve_teacher_config())
    variants = _teacher_variants()
    config.update(
        {
            "factor_utility_base_variants": variants,
            "factor_utility_risk_scale": 6.0,
            "factor_utility_optimizer_iterations": 60,
            "lambda_teacher_ensemble": {
                "enabled": True,
                "minimum_members": len(variants),
                "fixed_cash_weight": V18_FIXED_CASH_WEIGHT,
            },
            "teacher_disk_cache_enabled": True,
            "teacher_disk_cache_dir": "data/processed/v18_consensus_teacher_cache",
            "fixed_cash_weight_relabel": None,
            "rtg_segment_end_dates": _annual_boundaries(),
            "rtg_resegment_end_dates": _annual_boundaries(),
            "max_trajectories": None,
        }
    )
    estimator = config["ex_ante_estimator"]
    estimator.update(
        {
            "lookback": 126,
            "return_lookbacks": [21, 63, 126, 252],
            "return_lookback_weights": [0.10, 0.25, 0.40, 0.25],
            "min_periods": 63,
            "return_shrinkage": 0.30,
            "include_in_state": True,
        }
    )
    return config


def _imitation_loss() -> dict[str, Any]:
    return {
        "surrogate": 0.05,
        "active_share": 0.65,
        "distribution": 0.20,
        "entropy": 0.0,
        "label_smoothing": 0.0,
        "huber_beta": 0.01,
        "cash_weight": {
            "enabled": False,
            "index": -1,
            "weight": 0.0,
            "huber_beta": 0.02,
            "positive_target_weight": 1.0,
        },
        "portfolio_objective": {"enabled": False},
        "ex_ante_objective": {
            "enabled": False,
            "lambda_scale": 6.0,
            "utility_regret_weight": 0.0,
            "utility_tracking_weight": 0.0,
            "direct_utility_weight": 0.0,
            "return_tracking_weight": 0.0,
            "risk_tracking_weight": 0.0,
            "utility_huber_beta": 0.02,
            "return_huber_beta": 0.02,
            "risk_huber_beta": 0.005,
        },
    }


def make_base_config(
    run_name: str = "v18_large_consensus_base",
    *,
    target_rtg: float = 0.08,
) -> dict[str, Any]:
    config = v17.make_risky_base_config(run_name, target_rtg=target_rtg)
    config["data"].update(
        {
            "universe": "wrds_sp500_point_in_time_v18_consensus",
            "asset_subset_size": 500,
            "asset_subset_selection_start_date": "2012-01-01",
            "asset_subset_selection_end_date": "2020-09-30",
        }
    )
    config["features"].update(
        {
            "return_lags": [1, 5, 20, 63, 126],
            "volatility_window": 20,
            "moving_average_windows": [5, 20, 60, 120],
        }
    )
    config["split"].update(
        {
            "train_end_date": "2021-12-31",
            "test_start_date": V18_TEST_DATES[0],
        }
    )
    config["trajectories"] = teacher_config()
    config["model"].update(
        {
            "context_length": 30,
            "hidden_size": 160,
            "asset_hidden_size": 64,
            "asset_score_hidden_size": 96,
            "n_layer": 3,
            "n_head": 8,
            "dropout": 0.08,
            "ffn_multiplier": 3.0,
            "condition_on_rtg": True,
            "condition_on_previous_action": False,
            "hierarchical_cash_head": True,
            "cash_asset_index": -1,
            "fixed_cash_weight": V18_FIXED_CASH_WEIGHT,
            "initial_cash_weight": V18_FIXED_CASH_WEIGHT,
            "zero_init_lambda_conditioning": True,
            "shared_frontier_score_trunk": True,
            "frontier_lambda_low": min(V18_LAMBDAS),
            "frontier_lambda_high": max(V18_LAMBDAS),
        }
    )
    config["dataset"].update({"sample_stride": 2})
    config["train"].update(
        {
            "batch_size": 8,
            "validation_batch_size": 16,
            "epochs": 72,
            "max_train_batches": 24,
            "validation_every_epochs": 4,
            "validation_max_batches": 16,
            "progress_every_epochs": 4,
            "learning_rate": 1.0e-4,
            "weight_decay": 2.0e-4,
            "grad_clip_norm": 0.5,
            "validation_split": "year_blocked",
            "validation_years": [2021],
            "validation_embargo_steps": 63,
            "state_noise_std": 0.001,
            "prev_action_dropout_probability": 0.0,
            "rtg_dropout_probability": 0.25,
            "loss_weights": _imitation_loss(),
            "loss_curriculum": {"enabled": False},
            "lambda_control": {**config["train"]["lambda_control"], "enabled": False},
            "paired_lambda_supervision": {
                **config["train"]["paired_lambda_supervision"],
                "enabled": False,
            },
            "balanced_sampling": {
                "enabled": True,
                "strategy_power": 0.0,
                "lambda_power": 1.0,
                "quality_power": 0.0,
                "max_weight_ratio": 4.0,
                "endpoint_lambda_values": [min(V18_LAMBDAS), max(V18_LAMBDAS)],
                "endpoint_lambda_boost": 2.0,
            },
            "checkpoint_selection": {
                "enabled": True,
                "terms": {
                    "active_share_loss": 0.20,
                    "distribution_loss": 0.10,
                    "cash_tracking_loss": 0.0,
                    "lambda_control_penalty": 0.0,
                    "lambda_paired_endpoint_active_share": 0.0,
                    "lambda_paired_delta_active_share": 0.0,
                    "lambda_paired_cash_endpoint_error": 0.0,
                    "lambda_paired_cash_gap_error": 0.0,
                    "lambda_paired_risk_gap_error": 0.0,
                    "ex_ante_utility_regret": 0.0,
                    "ex_ante_risk_tracking": 0.0,
                },
            },
            "fixed_objective_log": {
                "enabled": True,
                "include_epoch_zero": True,
                "every_epochs": 4,
                "max_train_batches": 8,
            },
            "lr_scheduler": {
                "type": "reduce_on_plateau",
                "factor": 0.5,
                "patience": 4,
                "min_lr": 1.0e-6,
            },
            "early_stopping": {
                "enabled": True,
                "monitor": "val_selection_score",
                "patience": 8,
                "increase_patience": None,
                "min_delta": 1.0e-5,
                "min_epochs": 32,
            },
            "on_the_fly_test": {"enabled": False, "include_epoch_zero": False},
        }
    )
    config["backtest"].update(
        {
            "lambda_values": list(V18_LAMBDAS),
            "batch_lambda_grid": True,
            "target_rtg_mode": "wealth_multiple",
            "target_wealth_multiple": 1.0 + float(target_rtg),
            "target_wealth_multiple_by_lambda": {},
            "evaluation_start_date": V18_VALIDATION_DATES[0],
            "evaluation_end_date": V18_VALIDATION_DATES[1],
        }
    )
    config["study"].update(
        {
            "seeds": [V18_SCREEN_SEED],
            "output_dir": str(V18_OUTPUT_DIR),
            "run_name": str(run_name),
            "save_outputs": True,
            "save_checkpoints": True,
            "resume_checkpoints": True,
            "checkpoint_every_epochs": 4,
            "retain_training_artifacts": True,
        }
    )
    return config


def make_lambda_config(
    base: dict[str, Any],
    run_name: str,
    *,
    conditioning: str,
    condition_on_rtg: bool = True,
    label_ablation: str = "none",
) -> dict[str, Any]:
    config = deepcopy(base)
    config["model"].update(
        {
            "lambda_conditioning": str(conditioning),
            "condition_on_rtg": bool(condition_on_rtg),
        }
    )
    config["train"]["rtg_dropout_probability"] = 0.25 if condition_on_rtg else 0.0
    config["trajectories"].update(
        {
            "lambda_label_ablation": str(label_ablation),
            "lambda_label_ablation_seed": 90210,
        }
    )
    config["study"]["run_name"] = str(run_name)
    return config


def make_standard_config(
    base: dict[str, Any],
    run_name: str,
    *,
    condition_on_rtg: bool,
) -> dict[str, Any]:
    config = deepcopy(base)
    config["model"]["condition_on_rtg"] = bool(condition_on_rtg)
    config["train"]["rtg_dropout_probability"] = 0.25 if condition_on_rtg else 0.0
    config["study"]["run_name"] = str(run_name)
    return config


def initial_specs(base: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": "A0_large_monotone_rtg",
            "model_type": "lambda",
            "conditioning": "monotone_mixture",
            "question": "Can a larger coherent-teacher DT learn the fixed-cash frontier?",
            "config": make_lambda_config(
                base,
                "A0_large_monotone_rtg",
                conditioning="monotone_mixture",
            ),
        },
        {
            "id": "A2_large_token_film_rtg",
            "model_type": "lambda",
            "conditioning": "token_film",
            "question": "Can a flexible lambda interface learn the same frontier?",
            "config": make_lambda_config(
                base,
                "A2_large_token_film_rtg",
                conditioning="token_film",
            ),
        },
    ]


def matched_no_rtg_spec(candidate: dict[str, Any]) -> dict[str, Any]:
    run_name = f"{candidate['id']}_no_rtg"
    config = deepcopy(candidate["config"])
    config["model"]["condition_on_rtg"] = False
    config["train"]["rtg_dropout_probability"] = 0.0
    config["study"]["run_name"] = run_name
    return {
        "id": run_name,
        "model_type": "lambda",
        "conditioning": candidate["conditioning"],
        "question": "Does the selected lambda frontier survive without RTG?",
        "config": config,
    }


def label_control_specs(candidate: dict[str, Any]) -> list[dict[str, Any]]:
    controls = []
    for mode in ["shuffle", "reverse", "constant"]:
        run_name = f"C_{candidate['conditioning']}_{mode}_labels"
        config = deepcopy(candidate["config"])
        config["trajectories"]["lambda_label_ablation"] = mode
        config["study"]["run_name"] = run_name
        controls.append(
            {
                "id": run_name,
                "model_type": "lambda",
                "conditioning": candidate["conditioning"],
                "question": f"Exact-loss fixed-cash {mode}-label control.",
                "config": config,
            }
        )
    return controls


def standard_specs(base: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": "S0_large_standard_dt_rtg",
            "model_type": "standard",
            "question": "Does a larger standard DT use RTG on coherent teachers?",
            "config": make_standard_config(
                base, "S0_large_standard_dt_rtg", condition_on_rtg=True
            ),
        },
        {
            "id": "S1_large_behavior_cloning",
            "model_type": "standard",
            "question": "Matched state-only behavior cloning baseline.",
            "config": make_standard_config(
                base, "S1_large_behavior_cloning", condition_on_rtg=False
            ),
        },
    ]


def specification_table(specs: Iterable[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        config = spec["config"]
        rows.append(
            {
                "study": spec["id"],
                "model_type": spec["model_type"],
                "conditioning": config["model"].get("lambda_conditioning", "n/a"),
                "rtg": bool(config["model"].get("condition_on_rtg", True)),
                "labels": config["trajectories"].get("lambda_label_ablation", "none"),
                "hidden": config["model"]["hidden_size"],
                "asset_hidden": config["model"].get(
                    "asset_hidden_size", config["model"]["hidden_size"]
                ),
                "asset_score_hidden": config["model"].get(
                    "asset_score_hidden_size", config["model"]["hidden_size"]
                ),
                "layers": config["model"]["n_layer"],
                "context": config["model"]["context_length"],
                "epochs": config["train"]["epochs"],
                "batches_per_epoch": config["train"]["max_train_batches"],
                "max_updates_per_seed": (
                    config["train"]["epochs"]
                    * config["train"]["max_train_batches"]
                ),
                "question": spec["question"],
            }
        )
    return pd.DataFrame(rows)


def chronology_audit(
    prepared: dict[str, Any], config: dict[str, Any]
) -> pd.DataFrame:
    dataset = prepared["dataset"]
    train_loader, val_loader = build_masked_dataloaders(
        dataset, config["train"], V18_SCREEN_SEED
    )

    def dates_for(loader: Any) -> pd.DatetimeIndex:
        positions = list(loader.dataset.indices)
        endpoints = [dataset.samples[int(position)][1] for position in positions]
        return pd.DatetimeIndex(dataset.dates[np.asarray(endpoints, dtype=int)])

    train_dates = dates_for(train_loader)
    validation_dates = dates_for(val_loader)
    if not train_dates.max() < validation_dates.min():
        raise AssertionError("Gradient training and validation overlap.")
    if set(validation_dates.year) != {2021}:
        raise AssertionError("V18 validation must contain only 2021.")
    if not validation_dates.max() < pd.Timestamp(V18_TEST_DATES[0]):
        raise AssertionError("Validation overlaps the locked test.")
    return pd.DataFrame(
        [
            {
                "partition": "gradient training",
                "first_date": train_dates.min(),
                "last_date": train_dates.max(),
                "windows": len(train_dates),
            },
            {
                "partition": "checkpoint validation",
                "first_date": validation_dates.min(),
                "last_date": validation_dates.max(),
                "windows": len(validation_dates),
            },
            {
                "partition": "locked model-held-out test",
                "first_date": pd.Timestamp(V18_TEST_DATES[0]),
                "last_date": pd.Timestamp(V18_TEST_DATES[1]),
                "windows": np.nan,
            },
        ]
    )


def teacher_audit(
    prepared: dict[str, Any], dates: tuple[str, str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return v17.teacher_frontier_audit(prepared, dates=dates)


def teacher_gate(
    train_detail: pd.DataFrame,
    train_endpoints: pd.DataFrame,
    validation_detail: pd.DataFrame,
    validation_endpoints: pd.DataFrame,
) -> tuple[bool, pd.DataFrame]:
    checks = [
        (
            "exactly_one_consensus_trajectory_per_lambda",
            len(train_detail),
            "==",
            len(V18_LAMBDAS),
            len(train_detail) == len(V18_LAMBDAS),
        ),
        (
            "training_endpoint_actions_separated",
            train_endpoints["endpoint_action_l1"].mean(),
            ">=",
            0.75,
            train_endpoints["endpoint_action_l1"].mean() >= 0.75,
        ),
        (
            "training_expected_risk_decreases",
            train_endpoints["risky_ex_ante_volatility_delta"].mean(),
            "<=",
            -0.04,
            train_endpoints["risky_ex_ante_volatility_delta"].mean() <= -0.04,
        ),
        (
            "training_realized_volatility_decreases",
            train_endpoints["volatility_delta"].mean(),
            "<=",
            -0.015,
            train_endpoints["volatility_delta"].mean() <= -0.015,
        ),
        (
            "validation_expected_risk_decreases",
            validation_endpoints["risky_ex_ante_volatility_delta"].mean(),
            "<=",
            -0.03,
            validation_endpoints["risky_ex_ante_volatility_delta"].mean() <= -0.03,
        ),
        (
            "cash_is_fixed_in_training",
            np.abs(train_detail["cash_weight"] - V18_FIXED_CASH_WEIGHT).max(),
            "<=",
            1e-4,
            np.abs(train_detail["cash_weight"] - V18_FIXED_CASH_WEIGHT).max()
            <= 1e-4,
        ),
        (
            "cash_is_fixed_in_validation",
            np.abs(validation_detail["cash_weight"] - V18_FIXED_CASH_WEIGHT).max(),
            "<=",
            1e-4,
            np.abs(validation_detail["cash_weight"] - V18_FIXED_CASH_WEIGHT).max()
            <= 1e-4,
        ),
    ]
    table = pd.DataFrame(
        checks, columns=["check", "actual", "operator", "threshold", "passed"]
    )
    return bool(table["passed"].all()), table


def rtg_common_support(
    prepared: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, list[float]]:
    fit_length = int(prepared["dataset"].normalizer_fit_length)
    rows = []
    pooled = []
    for trajectory in prepared["trajectories"]:
        labels = np.asarray(trajectory["lambdas"], dtype=float)[:fit_length]
        values = np.asarray(trajectory["returns_to_go"], dtype=float)[:fit_length]
        lambda_value = float(labels[0])
        finite = values[np.isfinite(values)]
        pooled.append(finite)
        quantiles = np.quantile(finite, [0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95])
        rows.append(
            {
                "lambda_value": lambda_value,
                "count": len(finite),
                "q05": quantiles[0],
                "q10": quantiles[1],
                "q25": quantiles[2],
                "median": quantiles[3],
                "q75": quantiles[4],
                "q90": quantiles[5],
                "q95": quantiles[6],
            }
        )
    table = pd.DataFrame(rows).sort_values("lambda_value")
    pooled_values = np.concatenate(pooled)
    common_low = float(table["q10"].max())
    common_high = float(table["q90"].min())
    pooled_q10, pooled_q90 = np.quantile(pooled_values, [0.10, 0.90])
    pooled_width = max(float(pooled_q90 - pooled_q10), 1e-8)
    common_width = max(0.0, common_high - common_low)
    if common_width > 1e-5:
        targets = np.linspace(common_low, common_high, 5).tolist()
    else:
        targets = np.quantile(pooled_values, [0.20, 0.35, 0.50, 0.65, 0.80]).tolist()
    summary = pd.DataFrame(
        [
            {
                "fit_length": fit_length,
                "common_q10_q90_low": common_low,
                "common_q10_q90_high": common_high,
                "common_support_fraction": common_width / pooled_width,
                "pooled_q10": pooled_q10,
                "pooled_q90": pooled_q90,
                "default_target_rtg": targets[len(targets) // 2],
            }
        ]
    )
    return table, summary, [round(float(value), 6) for value in targets]


def _config_fingerprint(config: dict[str, Any], model_type: str) -> str:
    source_hashes = {}
    for source in [Path(__file__), Path("masked_full_universe.py")]:
        if source.exists():
            source_hashes[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    encoded = json.dumps(
        {
            "schema": V18_SCHEMA_VERSION,
            "model_type": model_type,
            "config": config,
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
    }


def _save_lambda_evaluation(
    evaluation: dict[str, Any], output_dir: Path
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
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
    evaluation["yearly_metrics"].to_csv(
        output_dir / "lambda_yearly_metrics.csv", index=False
    )
    evaluation["lambda_monotonicity"].to_csv(
        output_dir / "lambda_monotonicity.csv", index=False
    )


def _load_cached(path: Path, fingerprint: str) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if payload.get("config_fingerprint") == fingerprint else None


def run_spec(
    spec: dict[str, Any],
    *,
    seeds: list[int],
    stage: str,
    dates: tuple[str, str],
    rtg_targets: list[float],
    force: bool = False,
) -> dict[str, Any]:
    config = deepcopy(spec["config"])
    config["study"]["seeds"] = list(seeds)
    config["study"]["resume_checkpoints"] = not bool(force)
    fingerprint = _config_fingerprint(config, spec["model_type"])
    output_dir = V18_OUTPUT_DIR / spec["id"] / stage
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = output_dir / "evidence.json"
    if not force:
        cached = _load_cached(evidence_path, fingerprint)
        if cached is not None:
            print(f"Skipping completed {stage} result for {spec['id']}.")
            return cached

    print(f"\nRunning {stage} / {spec['id']}: {spec['question']}")
    study = run_masked_full_universe_study(
        config, spec["id"], spec["model_type"]
    )
    row: dict[str, Any] = {
        "study": spec["id"],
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
        sleeve_metrics, sleeve_policy, sleeve_endpoints = (
            v14.portfolio_sleeve_diagnostics(
                evaluation,
                study["bundle"],
                fixed_cash_weight=V18_FIXED_CASH_WEIGHT,
            )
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
            row["risky_sleeve_return_delta"] = float(
                risky["return_delta"].mean()
            )
            row["risky_sleeve_volatility_delta"] = float(
                risky["volatility_delta"].mean()
            )
            row["risky_sleeve_downside_delta"] = float(
                risky["downside_delta"].mean()
            )
        surface_metrics, surface_actions, surface_effects = (
            v17.evaluate_lambda_rtg_surface(study, config, dates, rtg_targets)
        )
        surface_metrics.to_csv(
            output_dir / "lambda_rtg_surface_metrics.csv", index=False
        )
        surface_actions.to_csv(
            output_dir / "lambda_rtg_surface_actions.csv", index=False
        )
        surface_effects.to_csv(
            output_dir / "lambda_rtg_surface_effects.csv", index=False
        )
        for column in surface_effects.columns:
            if column != "seed":
                row[f"surface_{column}"] = float(surface_effects[column].mean())
        if stage.startswith("locked_test"):
            bootstrap = paired_endpoint_block_bootstrap(
                evaluation, resamples=1000, block_length=21, seed=20260918
            )
            bootstrap.to_csv(
                output_dir / "paired_endpoint_bootstrap.csv", index=False
            )
            v13.export_representative_weights(
                evaluation,
                output_dir / "portfolio_weights",
                lambdas=(min(V18_LAMBDAS), 1.0, max(V18_LAMBDAS)),
            )

    evidence_path.write_text(
        json.dumps(row, indent=2, default=_json_ready), encoding="utf-8"
    )
    compact_masked_study_in_place(study)
    del study
    gc.collect()
    return row


def run_suite(
    specs: Iterable[dict[str, Any]],
    *,
    seeds: list[int],
    stage: str,
    dates: tuple[str, str],
    rtg_targets: list[float],
    force: bool = False,
) -> pd.DataFrame:
    rows = []
    for spec in specs:
        rows.append(
            run_spec(
                spec,
                seeds=seeds,
                stage=stage,
                dates=dates,
                rtg_targets=rtg_targets,
                force=force,
            )
        )
    frame = pd.DataFrame(rows)
    master_path = V18_OUTPUT_DIR / f"{stage}_evidence.csv"
    prior = pd.read_csv(master_path) if master_path.exists() else pd.DataFrame()
    combined = pd.concat([prior, frame], ignore_index=True)
    combined = combined.drop_duplicates(
        ["study", "stage", "config_fingerprint"], keep="last"
    )
    V18_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    combined.to_csv(master_path, index=False)
    return frame


def load_evidence(stage: str) -> pd.DataFrame:
    path = V18_OUTPUT_DIR / f"{stage}_evidence.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def validation_gate(
    evidence: pd.DataFrame,
    study_ids: Iterable[str],
    *,
    teacher_gate_passed: bool,
    stage: str,
) -> tuple[dict[str, bool], pd.DataFrame]:
    indexed = evidence.drop_duplicates("study", keep="last").set_index("study")
    rows = []
    outcomes: dict[str, bool] = {}
    multi_seed = stage == "confirmation"
    for study_id in study_ids:
        if study_id not in indexed.index:
            outcomes[study_id] = False
            rows.append(
                {
                    "study": study_id,
                    "check": "evidence_exists",
                    "actual": np.nan,
                    "operator": "==",
                    "threshold": 1.0,
                    "passed": False,
                }
            )
            continue
        item = indexed.loc[study_id]

        def value(column: str) -> float:
            return float(pd.to_numeric(item.get(column, np.nan), errors="coerce"))

        checks = [
            ("teacher_gate", float(teacher_gate_passed), "==", 1.0),
            ("endpoint_action_l1", value("endpoint_action_l1"), ">=", 0.50),
            (
                "ex_ante_return_delta",
                value("ex_ante_return_delta"),
                "<=",
                -0.010,
            ),
            (
                "ex_ante_volatility_delta",
                value("ex_ante_volatility_delta"),
                "<=",
                -0.015,
            ),
            (
                "realized_volatility_delta",
                value("volatility_delta"),
                "<=",
                -0.004 if multi_seed else -0.003,
            ),
            (
                "realized_downside_delta",
                value("downside_delta"),
                "<=",
                -0.003 if multi_seed else -0.002,
            ),
            (
                "drawdown_does_not_materially_worsen",
                value("drawdown_delta"),
                ">=",
                -0.005,
            ),
            (
                "cash_is_fixed",
                abs(value("cash_weight_delta")),
                "<=",
                1e-3,
            ),
            (
                "risk_is_monotone",
                value("volatility_spearman"),
                "<=",
                -0.70,
            ),
            (
                "pointwise_expected_risk_order",
                value("pointwise_ex_ante_risk_order_fraction"),
                ">=",
                0.90,
            ),
        ]
        if multi_seed:
            checks.extend(
                [
                    (
                        "realized_risk_direction_across_seeds",
                        value("volatility_direction_seed_fraction"),
                        ">=",
                        2.0 / 3.0,
                    ),
                    (
                        "expected_risk_direction_across_seeds",
                        value("ex_ante_volatility_direction_seed_fraction"),
                        ">=",
                        2.0 / 3.0,
                    ),
                ]
            )
        passed_values = []
        for check, actual, operator, threshold in checks:
            if operator == "<=":
                passed = bool(np.isfinite(actual) and actual <= threshold)
            elif operator == ">=":
                passed = bool(np.isfinite(actual) and actual >= threshold)
            else:
                passed = bool(np.isfinite(actual) and actual == threshold)
            passed_values.append(passed)
            rows.append(
                {
                    "study": study_id,
                    "check": check,
                    "actual": actual,
                    "operator": operator,
                    "threshold": threshold,
                    "passed": passed,
                }
            )
        outcomes[study_id] = bool(all(passed_values))
    return outcomes, pd.DataFrame(rows)


def select_candidate(
    screen_outcomes: dict[str, bool], specs: Iterable[dict[str, Any]]
) -> dict[str, Any] | None:
    lookup = {spec["id"]: spec for spec in specs}
    # Predeclared priority: use the DT endpoint model if it passes; otherwise
    # use the flexible interface only if it independently clears every gate.
    for study_id in ["A0_large_monotone_rtg", "A2_large_token_film_rtg"]:
        if screen_outcomes.get(study_id, False):
            return lookup[study_id]
    return None


def causal_gate(
    real_evidence: dict[str, Any], controls: pd.DataFrame
) -> tuple[bool, pd.DataFrame]:
    if controls.empty or "study" not in controls.columns:
        table = pd.DataFrame(
            [
                {
                    "check": "mechanism_controls_not_run",
                    "actual": np.nan,
                    "operator": "==",
                    "threshold": 1.0,
                    "passed": False,
                }
            ]
        )
        return False, table
    indexed = controls.drop_duplicates("study", keep="last").set_index("study")
    reverse_ids = [name for name in indexed.index if name.endswith("reverse_labels")]
    constant_ids = [name for name in indexed.index if name.endswith("constant_labels")]
    shuffled_ids = [name for name in indexed.index if name.endswith("shuffle_labels")]

    def control_value(ids: list[str], column: str) -> float:
        if not ids or column not in indexed.columns:
            return np.nan
        return float(pd.to_numeric(indexed.loc[ids[0], column], errors="coerce"))

    real_risk = float(real_evidence.get("ex_ante_volatility_delta", np.nan))
    real_action = float(real_evidence.get("endpoint_action_l1", np.nan))
    reverse_risk = control_value(reverse_ids, "ex_ante_volatility_delta")
    constant_action = control_value(constant_ids, "endpoint_action_l1")
    shuffled_order = control_value(
        shuffled_ids, "pointwise_ex_ante_risk_order_fraction"
    )
    rows = [
        {
            "check": "real_labels_lower_expected_risk",
            "actual": real_risk,
            "operator": "<=",
            "threshold": -0.015,
            "passed": bool(np.isfinite(real_risk) and real_risk <= -0.015),
        },
        {
            "check": "reversed_labels_reverse_expected_risk",
            "actual": reverse_risk,
            "operator": ">",
            "threshold": 0.0,
            "passed": bool(np.isfinite(reverse_risk) and reverse_risk > 0.0),
        },
        {
            "check": "constant_labels_remove_action_control",
            "actual": constant_action,
            "operator": "<=",
            "threshold": max(0.10, 0.35 * real_action),
            "passed": bool(
                np.isfinite(constant_action)
                and np.isfinite(real_action)
                and constant_action <= max(0.10, 0.35 * real_action)
            ),
        },
        {
            "check": "shuffled_labels_break_pointwise_risk_order",
            "actual": shuffled_order,
            "operator": "<=",
            "threshold": 0.70,
            "passed": bool(np.isfinite(shuffled_order) and shuffled_order <= 0.70),
        },
    ]
    table = pd.DataFrame(rows)
    return bool(table["passed"].all()), table


def write_freeze_manifest(
    candidate: dict[str, Any],
    matched_no_rtg: dict[str, Any],
    confirmation_gate_table: pd.DataFrame,
) -> dict[str, Any]:
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "candidate": candidate["id"],
        "matched_no_rtg": matched_no_rtg["id"],
        "candidate_config": candidate["config"],
        "lambda_grid": list(V18_LAMBDAS),
        "locked_test_dates": list(V18_TEST_DATES),
        "confirmation_gate_passed": bool(confirmation_gate_table["passed"].all()),
        "confirmation_gate": confirmation_gate_table.to_dict("records"),
        "caveat": (
            "The 2022-2024 period is model-held-out but was inspected by earlier "
            "project versions; it is not a researcher-unseen publication holdout."
        ),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    payload["sha256"] = hashlib.sha256(encoded).hexdigest()
    V18_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (V18_OUTPUT_DIR / "frozen_candidate_manifest.json").write_text(
        json.dumps(payload, indent=2, default=_json_ready), encoding="utf-8"
    )
    return payload


def final_scorecard(
    candidate_id: str,
    test_evidence: pd.DataFrame,
    confirmation_passed: bool,
    causal_passed: bool,
) -> pd.DataFrame:
    indexed = test_evidence.drop_duplicates("study", keep="last").set_index("study")

    def value(column: str) -> float:
        if candidate_id not in indexed.index or column not in indexed.columns:
            return np.nan
        return float(pd.to_numeric(indexed.loc[candidate_id, column], errors="coerce"))

    checks = [
        ("multi-seed validation gate passed", float(confirmation_passed), True),
        ("fixed-cash causal controls passed", float(causal_passed), True),
        (
            "held-out endpoint actions differ",
            value("endpoint_action_l1"),
            value("endpoint_action_l1") >= 0.50,
        ),
        (
            "held-out realized volatility decreases",
            value("volatility_delta"),
            value("volatility_delta") <= -0.004,
        ),
        (
            "held-out downside risk decreases",
            value("downside_delta"),
            value("downside_delta") <= -0.003,
        ),
        (
            "held-out drawdown does not materially worsen",
            value("drawdown_delta"),
            value("drawdown_delta") >= -0.005,
        ),
        (
            "held-out expected return decreases",
            value("ex_ante_return_delta"),
            value("ex_ante_return_delta") <= -0.010,
        ),
        (
            "held-out expected risk decreases",
            value("ex_ante_volatility_delta"),
            value("ex_ante_volatility_delta") <= -0.015,
        ),
        (
            "cash remains fixed",
            abs(value("cash_weight_delta")),
            abs(value("cash_weight_delta")) <= 1e-3,
        ),
        (
            "realized risk direction holds across seeds",
            value("volatility_direction_seed_fraction"),
            value("volatility_direction_seed_fraction") >= 2.0 / 3.0,
        ),
        (
            "researcher-unseen holdout available",
            0.0,
            False,
        ),
    ]
    return pd.DataFrame(
        [
            {"claim": claim, "evidence": evidence, "passed": bool(passed)}
            for claim, evidence, passed in checks
        ]
    )


def plot_teacher_frontier(summary: pd.DataFrame) -> plt.Figure:
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    panels = [
        ("ex_ante_expected_return_mean", "Expected return"),
        ("risky_ex_ante_volatility_mean", "Risky-sleeve volatility"),
        ("annualized_volatility_mean", "Realized volatility"),
    ]
    for axis, (column, title) in zip(axes, panels):
        axis.plot(summary["lambda_value"], summary[column], marker="o")
        axis.set_xscale("log")
        axis.set(title=title, xlabel="lambda", ylabel=title)
        axis.grid(alpha=0.25)
    figure.suptitle("V18 coherent fixed-cash teacher frontier", y=1.03)
    figure.tight_layout()
    V18_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(V18_OUTPUT_DIR / "teacher_frontier.png", dpi=180, bbox_inches="tight")
    return figure


def plot_lambda_curves(
    study_ids: Iterable[str], stage: str
) -> plt.Figure:
    figure, axes = plt.subplots(1, 4, figsize=(21, 4.2))
    panels = [
        ("annualized_return_mean", "Return vs lambda"),
        ("annualized_volatility_mean", "Volatility vs lambda"),
        ("downside_deviation_mean", "Downside vs lambda"),
        ("max_drawdown_mean", "Drawdown vs lambda"),
    ]
    for study_id in study_ids:
        path = V18_OUTPUT_DIR / study_id / stage / "lambda_metrics_summary.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path).query("family == 'lambda_dt'").sort_values(
            "lambda_value"
        )
        for axis, (column, _) in zip(axes, panels):
            axis.plot(
                frame["lambda_value"],
                frame[column],
                marker="o",
                label=study_id,
            )
    for axis, (_, title) in zip(axes, panels):
        axis.set_xscale("log")
        axis.set(title=title, xlabel="lambda")
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(
        V18_OUTPUT_DIR / f"{stage}_lambda_curves.png",
        dpi=180,
        bbox_inches="tight",
    )
    return figure


def plot_risk_return(
    study_ids: Iterable[str],
    stage: str,
    baseline_metrics: pd.DataFrame | None = None,
) -> plt.Figure:
    figure, axis = plt.subplots(figsize=(9, 6))
    for study_id in study_ids:
        path = V18_OUTPUT_DIR / study_id / stage / "lambda_metrics_summary.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path).query("family == 'lambda_dt'").sort_values(
            "lambda_value"
        )
        axis.plot(
            frame["annualized_volatility_mean"],
            frame["annualized_return_mean"],
            marker="o",
            label=study_id,
        )
        for _, row in frame.iterrows():
            axis.annotate(
                f"{row['lambda_value']:g}",
                (row["annualized_volatility_mean"], row["annualized_return_mean"]),
                fontsize=7,
            )
    if baseline_metrics is not None and not baseline_metrics.empty:
        axis.scatter(
            baseline_metrics["annualized_volatility"],
            baseline_metrics["annualized_return"],
            marker="x",
            s=65,
            label="fixed-cash baselines",
        )
        for _, row in baseline_metrics.iterrows():
            axis.annotate(
                str(row["model_name"]).replace("_fixed_cash", ""),
                (row["annualized_volatility"], row["annualized_return"]),
                fontsize=7,
            )
    axis.set(
        title=f"V18 {stage}: fixed-cash risk-return frontier",
        xlabel="Annualized volatility",
        ylabel="Annualized return",
    )
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(
        V18_OUTPUT_DIR / f"{stage}_risk_return.png",
        dpi=180,
        bbox_inches="tight",
    )
    return figure


def plot_training_histories(study_ids: Iterable[str]) -> plt.Figure:
    study_ids = list(study_ids)
    figure, axes = plt.subplots(
        len(study_ids), 2, figsize=(13, 3.4 * len(study_ids)), squeeze=False
    )
    for row, study_id in enumerate(study_ids):
        paths = sorted((V18_OUTPUT_DIR / study_id).glob("seed_*/training_history.csv"))
        for path in paths:
            history = pd.read_csv(path)
            seed = path.parent.name.replace("seed_", "")
            axes[row, 0].plot(
                history["epoch"], history["train_loss"], alpha=0.75, label=f"seed {seed} train"
            )
            axes[row, 0].plot(
                history["epoch"], history["val_loss"], linestyle="--", alpha=0.75, label=f"seed {seed} val"
            )
            axes[row, 1].plot(
                history["epoch"], history["val_selection_score"], label=f"seed {seed}"
            )
        axes[row, 0].set_title(f"{study_id}: loss")
        axes[row, 1].set_title(f"{study_id}: validation selection")
        for axis in axes[row]:
            axis.set_xlabel("epoch")
            axis.grid(alpha=0.25)
            axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(
        V18_OUTPUT_DIR / "training_diagnostics.png", dpi=180, bbox_inches="tight"
    )
    return figure

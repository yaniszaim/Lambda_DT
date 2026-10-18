from __future__ import annotations

from copy import deepcopy
import gc
import math
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import lambda_mechanism_v19 as v19
import lambda_mechanism_v21 as v21
from masked_full_universe import (
    build_masked_dataloaders,
    prepare_masked_full_universe_data,
)


V22_SCHEMA_VERSION = 1
V22_OUTPUT_DIR = Path("data/outputs/lambda_mechanism_v22")
V22_SUMMARY_DIR = V22_OUTPUT_DIR / "summary"

V22_MAIN_SEEDS = [42, 84]
V22_SCREEN_SEEDS = [42]
V22_EPOCHS = 128
V22_BATCHES_PER_EPOCH = 64
V22_EFFECTIVE_BATCH_SIZE = 14
V22_TRAIN_LAMBDAS = list(v21.V21_TRAIN_LAMBDAS)
V22_EVAL_LAMBDAS = list(v21.V21_EVAL_LAMBDAS)
V22_DENSE_LAMBDAS = list(v21.V21_DENSE_LAMBDAS)
V22_VALIDATION_STAGE = "mechanism_validation_2021"
V22_HOLDOUT_STAGE = "development_holdout_2022_2024"
V22_VALIDATION_DATES = tuple(v21.V21_VALIDATION_DATES)
V22_HOLDOUT_DATES = tuple(v21.V21_TEST_DATES)

MAIN_STUDY_ID = "P0_two_axis_positive_control"


def _base_config() -> dict[str, Any]:
    """Use the proven V18 model with enough matched exposure for 45 teachers."""
    config = v21._base_config()
    config["study"].update(
        {
            "output_dir": str(V22_OUTPUT_DIR),
            "save_outputs": True,
            "save_checkpoints": True,
            "resume_checkpoints": True,
            "retain_training_artifacts": True,
            "checkpoint_every_epochs": 4,
            "v22_schema_version": V22_SCHEMA_VERSION,
        }
    )
    config["model"].update(
        {
            # V18's strongest held-out model used this exact capacity.
            "hidden_size": 160,
            "n_layer": 3,
            "n_head": 8,
            "context_length": 30,
            "dropout": 0.08,
            "condition_on_rtg": True,
            "condition_on_previous_action": True,
            "lambda_conditioning": "token_film",
            "zero_init_lambda_conditioning": False,
        }
    )
    config["trajectories"].update(
        {
            "lambda_teacher_ensemble": {"enabled": False},
            "teacher_disk_cache_enabled": True,
            "teacher_disk_cache_dir": str(v21.V21_TEACHER_CACHE_DIR),
            "training_lambda_values": list(V22_TRAIN_LAMBDAS),
            "lambda_label_ablation": "none",
            "lambda_label_ablation_seed": 90210,
            "rtg_label_ablation": "none",
            "rtg_label_ablation_seed": 90210,
        }
    )
    config["dataset"]["sample_stride"] = 2
    config["train"].update(
        {
            "batch_size": 12,
            "validation_batch_size": 16,
            "epochs": V22_EPOCHS,
            "max_train_batches": V22_BATCHES_PER_EPOCH,
            "validation_every_epochs": 4,
            "validation_max_batches": 64,
            "progress_every_epochs": 4,
            "rtg_dropout_probability": 0.05,
        }
    )
    config["train"]["conditioning_contrast_sampling"] = {
        "enabled": True,
        "lambda_groups_per_batch": 1,
        "quality_groups_per_batch": 1,
        "expected_lambda_count": len(V22_TRAIN_LAMBDAS),
        "expected_quality_count": 9,
        "require_complete_groups": True,
        "shuffle": True,
    }
    config["train"]["paired_state_sampling"] = {
        "enabled": False,
        "groups_per_batch": 1,
        "minimum_group_size": 2,
        "require_complete_groups": True,
        "shuffle": True,
    }
    config["train"]["balanced_sampling"] = {"enabled": False}
    config["train"]["lambda_control"]["enabled"] = False
    config["train"]["paired_lambda_supervision"]["enabled"] = False
    config["train"]["fixed_objective_log"].update(
        {
            "enabled": True,
            "include_epoch_zero": True,
            "every_epochs": 4,
            "max_train_batches": 16,
        }
    )
    config["train"]["early_stopping"].update(
        {
            "enabled": True,
            "monitor": "val_selection_score",
            "patience": 12,
            "min_delta": 1e-5,
            "min_epochs": 72,
            "increase_patience": None,
        }
    )
    config["train"]["lr_scheduler"].update(
        {"type": "reduce_on_plateau", "factor": 0.5, "patience": 5, "min_lr": 1e-6}
    )
    config["train"]["on_the_fly_test"] = {
        "enabled": False,
        "include_epoch_zero": False,
    }
    config["backtest"].update(
        {
            "lambda_values": list(V22_DENSE_LAMBDAS),
            "batch_lambda_grid": True,
            "evaluation_start_date": V22_VALIDATION_DATES[0],
            "evaluation_end_date": V22_VALIDATION_DATES[1],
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
    condition_on_previous_action: bool = True,
    ordering_control: bool = False,
    model_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    config = _base_config()
    config["study"]["run_name"] = study_id
    config["model"]["condition_on_rtg"] = bool(condition_on_rtg)
    config["model"]["condition_on_previous_action"] = bool(
        condition_on_previous_action
    )
    config["model"].update(model_overrides or {})
    config["train"]["rtg_dropout_probability"] = 0.05 if condition_on_rtg else 0.0
    config["train"]["lambda_control"]["enabled"] = bool(ordering_control)
    config["trajectories"].update(
        {
            "lambda_label_ablation": str(lambda_ablation),
            "rtg_label_ablation": str(rtg_ablation),
        }
    )
    return {
        "id": study_id,
        "group": group,
        "model_type": "lambda",
        "question": question,
        "seeds": [int(seed) for seed in seeds],
        "skip_legacy_teacher_transfer": True,
        "config": config,
    }


def _standard_spec(
    study_id: str,
    question: str,
    *,
    condition_on_rtg: bool,
    condition_on_previous_action: bool = True,
    seeds: list[int],
) -> dict[str, Any]:
    config = _base_config()
    config["study"]["run_name"] = study_id
    config["model"]["condition_on_rtg"] = bool(condition_on_rtg)
    config["model"]["condition_on_previous_action"] = bool(
        condition_on_previous_action
    )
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
        "Can matched lambda/quality batches produce seed-robust lambda and RTG control?",
        group="positive_control",
        seeds=V22_MAIN_SEEDS,
    )


def lambda_mechanism_specs() -> list[dict[str, Any]]:
    return [
        _lambda_spec(
            "L1_shuffled_lambda_labels",
            "Does risk control disappear when economic lambda labels are shuffled?",
            group="lambda_mechanism",
            seeds=V22_SCREEN_SEEDS,
            lambda_ablation="shuffle",
        ),
        _lambda_spec(
            "L2_reversed_lambda_labels",
            "Does reversing the labels reverse the learned forecast-risk direction?",
            group="lambda_mechanism",
            seeds=V22_SCREEN_SEEDS,
            lambda_ablation="reverse",
        ),
    ]


def rtg_mechanism_specs() -> list[dict[str, Any]]:
    return [
        _lambda_spec(
            "R1_no_rtg",
            "How much lambda control remains when the RTG token is removed?",
            group="rtg_mechanism",
            seeds=V22_SCREEN_SEEDS,
            condition_on_rtg=False,
        ),
        _lambda_spec(
            "R2_within_lambda_shuffled_rtg",
            "Does RTG usefulness disappear when quality labels are shuffled within lambda?",
            group="rtg_mechanism",
            seeds=V22_SCREEN_SEEDS,
            rtg_ablation="within_lambda_shuffle",
        ),
        _standard_spec(
            "R3_standard_dt_real_rtg",
            "Can a standard DT use RTG when lambda is absent?",
            condition_on_rtg=True,
            seeds=V22_SCREEN_SEEDS,
        ),
    ]


def trajectory_leakage_specs() -> list[dict[str, Any]]:
    return [
        _lambda_spec(
            "M1_no_previous_action",
            "Do lambda and RTG remain useful when previous actions cannot identify the teacher?",
            group="conditioning_mechanism",
            seeds=V22_SCREEN_SEEDS,
            condition_on_previous_action=False,
        )
    ]


def secondary_control_specs() -> list[dict[str, Any]]:
    return [
        _lambda_spec(
            "S1_constant_lambda_labels",
            "Does removing lambda variation collapse risk control?",
            group="secondary",
            seeds=V22_SCREEN_SEEDS,
            lambda_ablation="constant",
        ),
        _lambda_spec(
            "S2_constant_rtg",
            "Does an uninformative but present RTG token match no RTG?",
            group="secondary",
            seeds=V22_SCREEN_SEEDS,
            rtg_ablation="constant",
        ),
        _standard_spec(
            "S3_state_only_behavior_cloning",
            "Can state alone explain the teachers without RTG, lambda, or action history?",
            condition_on_rtg=False,
            condition_on_previous_action=False,
            seeds=V22_SCREEN_SEEDS,
        ),
        _lambda_spec(
            "S4_shuffled_lambda_with_regularizer",
            "Can the explicit ordering regularizer manufacture a frontier from wrong labels?",
            group="secondary",
            seeds=V22_SCREEN_SEEDS,
            lambda_ablation="shuffle",
            ordering_control=True,
        ),
        _lambda_spec(
            "S5_larger_capacity_probe",
            "Does additional capacity help after matched sampling and adequate exposure?",
            group="secondary",
            seeds=V22_SCREEN_SEEDS,
            model_overrides={"hidden_size": 192, "n_layer": 4, "n_head": 8},
        ),
    ]


def core_control_specs() -> list[dict[str, Any]]:
    return [
        *lambda_mechanism_specs(),
        *rtg_mechanism_specs(),
        *trajectory_leakage_specs(),
    ]


def core_specs() -> list[dict[str, Any]]:
    return [positive_control_spec(), *core_control_specs()]


def all_specs() -> list[dict[str, Any]]:
    return [*core_specs(), *secondary_control_specs()]


def specification_table(specs: Iterable[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        config = spec["config"]
        fits = len(spec["seeds"])
        updates = int(config["train"]["epochs"]) * int(
            config["train"]["max_train_batches"]
        )
        rows.append(
            {
                "study": spec["id"],
                "group": spec["group"],
                "model": spec["model_type"],
                "seeds": ",".join(str(seed) for seed in spec["seeds"]),
                "fits": fits,
                "uses_lambda": spec["model_type"] == "lambda",
                "uses_rtg": bool(config["model"].get("condition_on_rtg", True)),
                "uses_previous_action": bool(
                    config["model"].get("condition_on_previous_action", True)
                ),
                "lambda_labels": config["trajectories"].get(
                    "lambda_label_ablation", "none"
                ),
                "rtg_labels": config["trajectories"].get(
                    "rtg_label_ablation", "none"
                ),
                "hidden_size": int(config["model"]["hidden_size"]),
                "layers": int(config["model"]["n_layer"]),
                "epochs": int(config["train"]["epochs"]),
                "batches_per_epoch": int(config["train"]["max_train_batches"]),
                "maximum_updates_per_fit": updates,
                "maximum_sample_presentations": updates
                * V22_EFFECTIVE_BATCH_SIZE,
                "question": spec["question"],
            }
        )
    return pd.DataFrame(rows)


def protocol_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "component": "Architecture",
                "frozen_design": "V18 token+FiLM asset-level DT, hidden 160, 3 layers",
                "reason": "This is the strongest historical held-out configuration",
            },
            {
                "component": "Offline support",
                "frozen_design": "9 quality variants x 5 training lambdas = 45 trajectories",
                "reason": "Identify RTG separately from lambda",
            },
            {
                "component": "Training exposure",
                "frozen_design": "128 epochs x 64 updates, early stopping after epoch 72",
                "reason": "At most 8,192 updates instead of V21's 2,016",
            },
            {
                "component": "Matched sampling",
                "frozen_design": "5-way lambda group + 9-way quality group per update",
                "reason": "Expose both conditional contrasts at the same state",
            },
            {
                "component": "Selection",
                "frozen_design": "2012-2020 gradients, 63-session embargo, 2021 validation",
                "reason": "No holdout feedback enters training or checkpoint selection",
            },
            {
                "component": "Development holdout",
                "frozen_design": "2022-2024 only after positive and control gates",
                "reason": "Measure temporal transfer without retraining",
            },
        ]
    )


def matched_sampling_audit() -> pd.DataFrame:
    """Materialize one loader and verify the two matched conditioning axes."""
    config = positive_control_spec()["config"]
    config["seed"] = int(V22_MAIN_SEEDS[0])
    prepared = prepare_masked_full_universe_data(config)
    dataset = prepared["dataset"]
    full_bundle = prepared["full_bundle"]
    train_bundle = prepared["train_bundle"]
    train_loader, val_loader = build_masked_dataloaders(
        dataset,
        config["train"],
        int(config["seed"]),
    )
    first_batch = next(iter(train_loader))
    actual_batch_size = int(first_batch["states"].shape[0])
    maximum_updates = int(config["train"]["epochs"]) * int(
        config["train"]["max_train_batches"]
    )
    effective_batch_size = int(
        getattr(train_loader, "effective_batch_size", actual_batch_size)
    )
    train_windows = int(getattr(train_loader, "total_split_windows", 0))
    result = pd.DataFrame(
        [
            {
                "full_start_date": str(pd.Timestamp(full_bundle["dates"][0]).date()),
                "full_end_date": str(pd.Timestamp(full_bundle["dates"][-1]).date()),
                "train_bundle_end_date": str(
                    pd.Timestamp(train_bundle["dates"][-1]).date()
                ),
                "risky_assets": int(dataset.action_dim - 1),
                "action_dimension_with_cash": int(dataset.action_dim),
                "state_dimension": int(dataset.state_dim),
                "teacher_trajectories": len(prepared["trajectories"]),
                "mean_tradable_assets": float(
                    np.asarray(train_bundle["tradable_mask"]).sum(axis=1).mean()
                ),
                "minimum_tradable_assets": int(
                    np.asarray(train_bundle["tradable_mask"]).sum(axis=1).min()
                ),
                "dataset_windows": len(dataset),
                "training_windows": train_windows,
                "validation_windows": int(
                    getattr(val_loader, "total_split_windows", 0)
                ),
                "lambda_contrast_groups": int(
                    getattr(train_loader, "lambda_contrast_groups", 0)
                ),
                "lambda_group_size": int(
                    getattr(train_loader, "lambda_contrast_group_size", 0)
                ),
                "quality_contrast_groups": int(
                    getattr(train_loader, "quality_contrast_groups", 0)
                ),
                "quality_group_size": int(
                    getattr(train_loader, "quality_contrast_group_size", 0)
                ),
                "nominal_effective_batch_size": effective_batch_size,
                "first_realized_batch_size": actual_batch_size,
                "maximum_optimizer_updates": maximum_updates,
                "maximum_sample_presentations": maximum_updates
                * effective_batch_size,
                "approximate_dataset_equivalents": (
                    maximum_updates * effective_batch_size / max(train_windows, 1)
                ),
            }
        ]
    )
    del first_batch, train_loader, val_loader, dataset, full_bundle, train_bundle, prepared
    gc.collect()
    return result


def teacher_audit(force: bool = False) -> dict[str, pd.DataFrame]:
    return v21.run_teacher_audit(force=force)


def teacher_gate_passed(audit: dict[str, pd.DataFrame] | None = None) -> bool:
    return v21.teacher_gate_passed(audit)


def load_rtg_targets() -> list[float]:
    return v21.load_rtg_targets()


def run_specs(
    specs: Iterable[dict[str, Any]],
    *,
    stage: str = V22_VALIDATION_STAGE,
    dates: tuple[str, str] = V22_VALIDATION_DATES,
    force: bool = False,
) -> pd.DataFrame:
    specs = list(specs)
    if not teacher_gate_passed():
        raise RuntimeError("The cached teacher/RTG support gate failed.")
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
                output_root=V22_OUTPUT_DIR,
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def load_evidence(stage: str = V22_VALIDATION_STAGE) -> pd.DataFrame:
    return v19.load_evidence(stage, latest_only=True, output_root=V22_OUTPUT_DIR)


def optimization_gate_table(
    specs: Iterable[dict[str, Any]],
    *,
    required_improvement: float = 0.005,
) -> pd.DataFrame:
    rows = []
    for spec in specs:
        for seed in spec["seeds"]:
            path = V22_OUTPUT_DIR / spec["id"] / f"seed_{seed}" / "training_history.csv"
            if not path.exists():
                rows.append(
                    {
                        "study": spec["id"],
                        "seed": int(seed),
                        "history_exists": False,
                        "selection_improvement": np.nan,
                        "best_epoch": np.nan,
                        "optimizer_updates": np.nan,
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
                        "selection_improvement": np.nan,
                        "best_epoch": np.nan,
                        "optimizer_updates": np.nan,
                        "passed": False,
                    }
                )
                continue
            initial = float(valid.iloc[0]["val_selection_score"])
            best_index = valid["val_selection_score"].idxmin()
            best = float(history.loc[best_index, "val_selection_score"])
            updates = history.loc[best_index].get("optimizer_updates", np.nan)
            rows.append(
                {
                    "study": spec["id"],
                    "seed": int(seed),
                    "history_exists": True,
                    "initial_selection": initial,
                    "best_selection": best,
                    "selection_improvement": initial - best,
                    "best_epoch": int(history.loc[best_index, "epoch"]),
                    "optimizer_updates": float(updates),
                    "required_improvement": required_improvement,
                    "passed": bool(initial - best >= required_improvement),
                }
            )
    return pd.DataFrame(rows)


def _safe_spearman(left: pd.Series, right: pd.Series) -> float:
    valid = pd.concat([left, right], axis=1).dropna()
    if len(valid) < 2 or valid.iloc[:, 0].nunique() < 2 or valid.iloc[:, 1].nunique() < 2:
        return np.nan
    return float(valid.iloc[:, 0].corr(valid.iloc[:, 1], method="spearman"))


def _rtg_seed_diagnostics(output_dir: Path, seed: int) -> dict[str, float]:
    path = output_dir / "lambda_rtg_surface_metrics.csv"
    if not path.exists():
        return {
            "rtg_return_spearman": np.nan,
            "rtg_return_order_fraction": np.nan,
        }
    metrics = pd.read_csv(path)
    metrics = metrics[metrics["seed"] == int(seed)]
    correlations = []
    ordering = []
    for _, block in metrics.groupby("lambda_value"):
        block = block.sort_values("target_rtg")
        correlations.append(
            _safe_spearman(block["target_rtg"], block["annualized_return"])
        )
        ordering.extend(
            np.diff(block["annualized_return"].to_numpy(dtype=float)) >= -1e-10
        )
    finite = np.asarray(correlations, dtype=float)
    finite = finite[np.isfinite(finite)]
    return {
        "rtg_return_spearman": float(finite.mean()) if finite.size else np.nan,
        "rtg_return_order_fraction": float(np.mean(ordering)) if ordering else np.nan,
    }


def positive_control_gate_table() -> pd.DataFrame:
    optimization = optimization_gate_table([positive_control_spec()]).set_index("seed")
    output_dir = V22_OUTPUT_DIR / MAIN_STUDY_ID / V22_VALIDATION_STAGE
    paths = {
        "metrics": output_dir / "lambda_metrics.csv",
        "statewise": output_dir / "statewise_lambda_summary.csv",
        "surface": output_dir / "lambda_rtg_surface_effects.csv",
    }
    if not all(path.exists() for path in paths.values()):
        return pd.DataFrame(
            [
                {
                    "seed": seed,
                    "passed": False,
                    "reason": "positive-control evaluation files are not available",
                }
                for seed in V22_MAIN_SEEDS
            ]
        )
    metrics = pd.read_csv(paths["metrics"])
    statewise = pd.read_csv(paths["statewise"])
    surface = pd.read_csv(paths["surface"]).set_index("seed")
    rows = []
    for seed in V22_MAIN_SEEDS:
        seed_metrics = metrics[metrics["seed"] == seed].sort_values("lambda_value")
        seed_statewise = statewise[statewise["seed"] == seed]
        if (
            seed_metrics.empty
            or seed_statewise.empty
            or seed not in surface.index
            or seed not in optimization.index
        ):
            rows.append(
                {
                    "seed": seed,
                    "passed": False,
                    "reason": "one or more seed artifacts are incomplete",
                }
            )
            continue
        low, high = seed_metrics.iloc[0], seed_metrics.iloc[-1]
        rtg = _rtg_seed_diagnostics(output_dir, seed)
        values = {
            "selection_improvement": float(
                optimization.loc[seed, "selection_improvement"]
            ),
            "lambda_action_l1": float(surface.loc[seed, "lambda_action_l1_mean"]),
            "statewise_risk_order_fraction": float(
                seed_statewise["risk_order_fraction"].mean()
            ),
            "high_minus_low_volatility": float(
                high["annualized_volatility"] - low["annualized_volatility"]
            ),
            "rtg_action_l1": float(surface.loc[seed, "rtg_action_l1_mean"]),
            **rtg,
        }
        checks = {
            "optimization": values["selection_improvement"] >= 0.005,
            "lambda_action": values["lambda_action_l1"] >= 0.20,
            "risk_order": values["statewise_risk_order_fraction"] >= 0.85,
            "volatility_direction": values["high_minus_low_volatility"] <= -0.005,
            "rtg_action": values["rtg_action_l1"] >= 0.02,
            "rtg_return_order": values["rtg_return_order_fraction"] >= 2.0 / 3.0,
        }
        rows.append(
            {
                "seed": int(seed),
                **values,
                **{f"pass_{name}": bool(value) for name, value in checks.items()},
                "passed": bool(all(checks.values())),
            }
        )
    return pd.DataFrame(rows)


def positive_control_passed() -> bool:
    table = positive_control_gate_table()
    return bool(len(table) == len(V22_MAIN_SEEDS) and table["passed"].all())


def core_controls_ready() -> bool:
    if not positive_control_passed():
        return False
    gates = optimization_gate_table(core_control_specs())
    return bool(not gates.empty and gates["passed"].all())


def run_core_controls_if_ready(force: bool = False) -> pd.DataFrame:
    if not positive_control_passed():
        print("Skipping controls: both positive-control seeds must pass first.")
        return pd.DataFrame()
    return run_specs(core_control_specs(), force=force)


def run_holdout_if_ready(force: bool = False) -> pd.DataFrame:
    if not core_controls_ready():
        print(
            "Skipping 2022-2024 development holdout: positive-control and "
            "control optimization gates must pass first."
        )
        return pd.DataFrame()
    return run_specs(
        core_specs(),
        stage=V22_HOLDOUT_STAGE,
        dates=V22_HOLDOUT_DATES,
        force=force,
    )


def mechanism_contrast_table(
    stage: str = V22_VALIDATION_STAGE,
) -> pd.DataFrame:
    evidence = load_evidence(stage)
    if evidence.empty or "study" not in evidence.columns:
        return evidence
    columns = [
        "study",
        "group",
        "seed_count",
        "best_epoch",
        "best_val_selection_score",
        "endpoint_action_l1",
        "statewise_risk_order_fraction",
        "policy_volatility_high_minus_low",
        "policy_expected_return_high_minus_low",
        "surface_lambda_action_l1_mean",
        "surface_rtg_action_l1_mean",
        "surface_rtg_return_effect",
        "surface_rtg_volatility_effect",
        "rtg_endpoint_action_l1",
        "rtg_return_delta",
        "rtg_return_spearman",
    ]
    available = [column for column in columns if column in evidence.columns]
    ids = {spec["id"] for spec in all_specs()}
    return evidence[evidence["study"].isin(ids)][available].sort_values("study")


def rtg_contrast_table(
    stage: str = V22_VALIDATION_STAGE,
) -> pd.DataFrame:
    rows = []
    for spec in all_specs():
        output_dir = V22_OUTPUT_DIR / spec["id"] / stage
        if spec["model_type"] == "lambda":
            effects_path = output_dir / "lambda_rtg_surface_effects.csv"
            metrics_path = output_dir / "lambda_rtg_surface_metrics.csv"
        else:
            effects_path = output_dir / "rtg_response.csv"
            metrics_path = output_dir / "rtg_metrics.csv"
        if not effects_path.exists():
            continue
        effects = pd.read_csv(effects_path)
        metrics = pd.read_csv(metrics_path) if metrics_path.exists() else pd.DataFrame()
        for _, effect in effects.iterrows():
            seed = int(effect["seed"])
            seed_metrics = metrics[metrics["seed"] == seed] if not metrics.empty else metrics
            if spec["model_type"] == "lambda":
                diagnostic = _rtg_seed_diagnostics(output_dir, seed)
                action_l1 = float(effect["rtg_action_l1_mean"])
                return_effect = float(effect["rtg_return_effect"])
                volatility_effect = float(effect["rtg_volatility_effect"])
                lambda_action = float(effect["lambda_action_l1_mean"])
            else:
                seed_metrics = seed_metrics.sort_values("target_rtg")
                ordering = (
                    np.diff(seed_metrics["annualized_return"].to_numpy(dtype=float))
                    >= -1e-10
                )
                diagnostic = {
                    "rtg_return_spearman": float(effect["rtg_return_spearman"]),
                    "rtg_return_order_fraction": float(ordering.mean())
                    if len(ordering)
                    else np.nan,
                }
                action_l1 = float(effect["rtg_endpoint_action_l1"])
                return_effect = float(effect["rtg_return_delta"])
                volatility_effect = float(effect["rtg_volatility_delta"])
                lambda_action = np.nan
            rows.append(
                {
                    "study": spec["id"],
                    "stage": stage,
                    "model_type": spec["model_type"],
                    "seed": seed,
                    "uses_rtg": bool(spec["config"]["model"].get("condition_on_rtg", True)),
                    "rtg_labels": spec["config"]["trajectories"].get(
                        "rtg_label_ablation", "none"
                    ),
                    "lambda_action_l1": lambda_action,
                    "rtg_action_l1": action_l1,
                    "rtg_return_effect": return_effect,
                    "rtg_volatility_effect": volatility_effect,
                    **diagnostic,
                }
            )
    return pd.DataFrame(rows)


def _all_pairs_order_fraction(values: np.ndarray, expected_sign: int) -> float:
    checks = []
    for left in range(len(values) - 1):
        for right in range(left + 1, len(values)):
            checks.append((values[right] - values[left]) * expected_sign >= -1e-10)
    return float(np.mean(checks)) if checks else np.nan


def lambda_sensitivity_tables(
    study_id: str = MAIN_STUDY_ID,
    stage: str = V22_VALIDATION_STAGE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output_dir = V22_OUTPUT_DIR / study_id / stage
    metrics_path = output_dir / "lambda_metrics.csv"
    policy_path = output_dir / "lambda_policy.csv"
    if not metrics_path.exists() or not policy_path.exists():
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    metrics = pd.read_csv(metrics_path)
    policy = pd.read_csv(policy_path)
    identity_columns = [
        column
        for column in ["seed", "model_name", "family", "lambda_value"]
        if column in metrics.columns and column in policy.columns
    ]
    frame = metrics.merge(policy, on=identity_columns, how="inner")
    directions = {
        "annualized_return": -1,
        "annualized_volatility": -1,
        "downside_deviation": -1,
        "max_drawdown": 1,
        "avg_effective_assets": 1,
        "avg_turnover": -1,
    }
    local_rows = []
    seed_rows = []
    for seed, seed_frame in frame.groupby("seed"):
        seed_frame = seed_frame.sort_values("lambda_value")
        for metric, expected_sign in directions.items():
            values = seed_frame[metric].to_numpy(dtype=float)
            lambdas = seed_frame["lambda_value"].to_numpy(dtype=float)
            deltas = np.diff(values)
            slopes = deltas / np.diff(np.log(lambdas))
            maximum_slope = max(float(np.max(np.abs(slopes))), 1e-12)
            for index, (delta, slope) in enumerate(zip(deltas, slopes)):
                local_rows.append(
                    {
                        "seed": int(seed),
                        "metric": metric,
                        "lambda_low": lambdas[index],
                        "lambda_high": lambdas[index + 1],
                        "seen_low": bool(
                            np.isclose(lambdas[index], V22_TRAIN_LAMBDAS).any()
                        ),
                        "seen_high": bool(
                            np.isclose(lambdas[index + 1], V22_TRAIN_LAMBDAS).any()
                        ),
                        "delta": delta,
                        "slope_per_log_lambda": slope,
                        "elasticity": slope
                        / max(abs(float(values[index])), 1e-8),
                        "ordered": bool(delta * expected_sign >= -1e-10),
                        "locally_saturated": bool(abs(slope) <= 0.10 * maximum_slope),
                    }
                )
            endpoint = float(values[-1] - values[0])
            violation = np.maximum(0.0, -expected_sign * deltas)
            seed_rows.append(
                {
                    "seed": int(seed),
                    "metric": metric,
                    "lambda_points": len(values),
                    "endpoint_delta": endpoint,
                    "spearman_with_lambda": _safe_spearman(
                        seed_frame["lambda_value"], seed_frame[metric]
                    ),
                    "adjacent_order_fraction": float(
                        (deltas * expected_sign >= -1e-10).mean()
                    ),
                    "all_pairs_order_fraction": _all_pairs_order_fraction(
                        values, expected_sign
                    ),
                    "normalized_violation_magnitude": float(violation.sum())
                    / max(abs(endpoint), 1e-8),
                    "saturation_fraction": float(
                        (np.abs(slopes) <= 0.10 * maximum_slope).mean()
                    ),
                }
            )
    seed_summary = pd.DataFrame(seed_rows)
    aggregate = (
        seed_summary.groupby("metric", as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            endpoint_delta_mean=("endpoint_delta", "mean"),
            endpoint_delta_std=("endpoint_delta", "std"),
            spearman_mean=("spearman_with_lambda", "mean"),
            adjacent_order_mean=("adjacent_order_fraction", "mean"),
            all_pairs_order_mean=("all_pairs_order_fraction", "mean"),
            violation_mean=("normalized_violation_magnitude", "mean"),
            saturation_mean=("saturation_fraction", "mean"),
        )
        .sort_values("metric")
    )
    return pd.DataFrame(local_rows), seed_summary, aggregate


def inverse_volatility_calibration(
    study_id: str = MAIN_STUDY_ID,
    stage: str = V22_VALIDATION_STAGE,
    target_count: int = 7,
) -> pd.DataFrame:
    path = V22_OUTPUT_DIR / study_id / stage / "lambda_metrics.csv"
    if not path.exists():
        return pd.DataFrame()
    metrics = pd.read_csv(path)
    mean_curve = (
        metrics.groupby("lambda_value", as_index=False)["annualized_volatility"]
        .mean()
        .sort_values("lambda_value")
    )
    targets = np.linspace(
        float(mean_curve["annualized_volatility"].min()),
        float(mean_curve["annualized_volatility"].max()),
        max(2, int(target_count)),
    )
    rows = []
    for target in targets:
        selected = mean_curve.iloc[
            (mean_curve["annualized_volatility"] - target).abs().argmin()
        ]
        rows.append(
            {
                "target_annualized_volatility": target,
                "calibrated_lambda": float(selected["lambda_value"]),
                "achieved_annualized_volatility": float(
                    selected["annualized_volatility"]
                ),
                "absolute_error": abs(
                    float(selected["annualized_volatility"]) - target
                ),
            }
        )
    return pd.DataFrame(rows)


def mechanism_scorecard() -> pd.DataFrame:
    gate = positive_control_gate_table()
    contrasts = mechanism_contrast_table()
    rtg = rtg_contrast_table()
    rows = [
        {
            "question": "Do both positive-control seeds learn lambda and RTG control?",
            "evidence": float(gate["passed"].mean()) if not gate.empty else np.nan,
            "criterion": "2/2 seeds pass all preregistered positive-control gates",
            "passed": bool(not gate.empty and gate["passed"].all()),
        }
    ]

    def value(study: str, column: str) -> float:
        if contrasts.empty or "study" not in contrasts.columns or column not in contrasts:
            return np.nan
        selected = contrasts[contrasts["study"] == study]
        return float(selected.iloc[-1][column]) if not selected.empty else np.nan

    real_action = value(MAIN_STUDY_ID, "surface_lambda_action_l1_mean")
    shuffled_action = value("L1_shuffled_lambda_labels", "surface_lambda_action_l1_mean")
    reverse_risk = value("L2_reversed_lambda_labels", "policy_volatility_high_minus_low")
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
                "question": "Does reversing lambda reverse the forecast-risk direction?",
                "evidence": reverse_risk,
                "criterion": "reversed high-minus-low forecast volatility > 0",
                "passed": bool(np.isfinite(reverse_risk) and reverse_risk > 0.0),
            },
        ]
    )

    def rtg_mean(study: str, column: str) -> float:
        if rtg.empty or column not in rtg:
            return np.nan
        selected = rtg[rtg["study"] == study]
        return float(selected[column].mean()) if not selected.empty else np.nan

    real_rtg_action = rtg_mean(MAIN_STUDY_ID, "rtg_action_l1")
    no_rtg_action = rtg_mean("R1_no_rtg", "rtg_action_l1")
    real_order = rtg_mean(MAIN_STUDY_ID, "rtg_return_order_fraction")
    shuffled_order = rtg_mean(
        "R2_within_lambda_shuffled_rtg", "rtg_return_order_fraction"
    )
    standard_spearman = rtg_mean("R3_standard_dt_real_rtg", "rtg_return_spearman")
    standard_action = rtg_mean("R3_standard_dt_real_rtg", "rtg_action_l1")
    rows.extend(
        [
            {
                "question": "Does RTG change lambda-DT actions beyond no RTG?",
                "evidence": real_rtg_action - no_rtg_action,
                "criterion": "real RTG response exceeds no-RTG by >= 0.01 L1",
                "passed": bool(
                    np.isfinite(real_rtg_action)
                    and np.isfinite(no_rtg_action)
                    and real_rtg_action - no_rtg_action >= 0.01
                ),
            },
            {
                "question": "Does correct RTG alignment improve return ordering?",
                "evidence": real_order - shuffled_order,
                "criterion": "real ordering >= 0.67 and exceeds shuffled by >= 0.20",
                "passed": bool(
                    np.isfinite(real_order)
                    and np.isfinite(shuffled_order)
                    and real_order >= 2.0 / 3.0
                    and real_order - shuffled_order >= 0.20
                ),
            },
            {
                "question": "Can standard DT use RTG without lambda?",
                "evidence": standard_spearman,
                "criterion": "RTG action response >= 0.02 and return Spearman >= 0.50",
                "passed": bool(
                    np.isfinite(standard_action)
                    and np.isfinite(standard_spearman)
                    and standard_action >= 0.02
                    and standard_spearman >= 0.50
                ),
            },
        ]
    )
    no_previous_risk = value("M1_no_previous_action", "statewise_risk_order_fraction")
    rows.append(
        {
            "question": "Does lambda control survive without previous-action leakage?",
            "evidence": no_previous_risk,
            "criterion": "statewise forecast-risk ordering >= 0.80",
            "passed": bool(np.isfinite(no_previous_risk) and no_previous_risk >= 0.80),
        }
    )
    return pd.DataFrame(rows)


def plot_training_convergence(
    specs: Iterable[dict[str, Any]],
) -> plt.Figure:
    specs = list(specs)
    figure, axes = plt.subplots(
        len(specs), 3, figsize=(17, 3.4 * len(specs)), squeeze=False
    )
    for row_index, spec in enumerate(specs):
        for seed in spec["seeds"]:
            path = V22_OUTPUT_DIR / spec["id"] / f"seed_{seed}" / "training_history.csv"
            if not path.exists():
                continue
            history = pd.read_csv(path)
            x = history.get(
                "optimizer_updates",
                history["epoch"] * int(spec["config"]["train"]["max_train_batches"]),
            )
            axes[row_index, 0].plot(
                x, history["train_fixed_loss"], label=f"seed {seed} train"
            )
            axes[row_index, 0].plot(
                x,
                history["val_fixed_loss"],
                linestyle="--",
                label=f"seed {seed} validation",
            )
            axes[row_index, 1].plot(
                x, history["val_selection_score"], label=f"seed {seed}"
            )
            if "train_gradient_norm" in history:
                axes[row_index, 2].plot(
                    x, history["train_gradient_norm"], label=f"seed {seed}"
                )
            valid = history.dropna(subset=["val_selection_score"])
            if not valid.empty:
                best = valid.loc[valid["val_selection_score"].idxmin()]
                best_x = float(
                    best.get(
                        "optimizer_updates",
                        best["epoch"]
                        * int(spec["config"]["train"]["max_train_batches"]),
                    )
                )
                axes[row_index, 1].axvline(best_x, alpha=0.25, linestyle=":")
        axes[row_index, 0].set_title(f"{spec['id']}: fixed objective")
        axes[row_index, 1].set_title("Validation selection")
        axes[row_index, 2].set_title("Gradient norm")
        for axis in axes[row_index]:
            axis.set_xlabel("optimizer updates")
            axis.legend(fontsize=8)
    figure.tight_layout()
    return figure


def plot_dense_lambda_frontier(
    study_id: str = MAIN_STUDY_ID,
    stage: str = V22_VALIDATION_STAGE,
) -> plt.Figure:
    output_dir = V22_OUTPUT_DIR / study_id / stage
    metrics = pd.read_csv(output_dir / "lambda_metrics.csv")
    policy = pd.read_csv(output_dir / "lambda_policy.csv")
    figure, axes = plt.subplots(1, 4, figsize=(20, 4))
    panels = [
        (metrics, "annualized_return", "Return"),
        (metrics, "annualized_volatility", "Volatility"),
        (metrics, "max_drawdown", "Maximum Drawdown"),
        (policy, "avg_effective_assets", "Effective Assets"),
    ]
    for axis, (frame, column, title) in zip(axes, panels):
        for seed, block in frame.groupby("seed"):
            block = block.sort_values("lambda_value")
            axis.plot(
                block["lambda_value"],
                block[column],
                alpha=0.35,
                linewidth=1.2,
                label=f"seed {seed}",
            )
        mean_curve = frame.groupby("lambda_value", as_index=False)[column].mean()
        axis.plot(
            mean_curve["lambda_value"],
            mean_curve[column],
            color="black",
            marker="o",
            markersize=3,
            linewidth=2.0,
            label="seed mean",
        )
        axis.set_xscale("log")
        axis.set_xlabel("lambda")
        axis.set_title(title)
        axis.legend(fontsize=7)
    figure.suptitle(f"V22 {stage}: seed-level and mean lambda response")
    figure.tight_layout()
    return figure


def plot_rtg_evidence(stage: str = V22_VALIDATION_STAGE) -> plt.Figure:
    table = rtg_contrast_table(stage)
    figure, axes = plt.subplots(1, 3, figsize=(16, 4))
    if table.empty:
        for axis in axes:
            axis.axis("off")
        return figure
    aggregate = table.groupby("study", as_index=False).mean(numeric_only=True)
    labels = aggregate["study"].str.replace(r"^[A-Z][0-9]_", "", regex=True)
    for axis, column, title in [
        (axes[0], "rtg_action_l1", "RTG Action Response"),
        (axes[1], "rtg_return_order_fraction", "RTG Return Ordering"),
        (axes[2], "rtg_return_effect", "RTG Return Effect"),
    ]:
        axis.bar(np.arange(len(aggregate)), aggregate[column])
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xticks(np.arange(len(aggregate)), labels, rotation=25, ha="right")
        axis.set_title(title)
    figure.tight_layout()
    return figure


def save_summary_artifacts() -> dict[str, Path]:
    V22_SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    local, seed_sensitivity, aggregate_sensitivity = lambda_sensitivity_tables()
    holdout_local, holdout_seed_sensitivity, holdout_aggregate_sensitivity = (
        lambda_sensitivity_tables(stage=V22_HOLDOUT_STAGE)
    )
    tables = {
        "experiment_inventory": specification_table(all_specs()),
        "optimization_gates": optimization_gate_table(all_specs()),
        "positive_control_gates": positive_control_gate_table(),
        "mechanism_contrasts": mechanism_contrast_table(),
        "rtg_contrasts": rtg_contrast_table(),
        "mechanism_scorecard": mechanism_scorecard(),
        "lambda_local_sensitivity": local,
        "lambda_sensitivity_by_seed": seed_sensitivity,
        "lambda_sensitivity_summary": aggregate_sensitivity,
        "inverse_volatility_calibration": inverse_volatility_calibration(),
        "holdout_mechanism_contrasts": mechanism_contrast_table(V22_HOLDOUT_STAGE),
        "holdout_rtg_contrasts": rtg_contrast_table(V22_HOLDOUT_STAGE),
        "holdout_lambda_local_sensitivity": holdout_local,
        "holdout_lambda_sensitivity_by_seed": holdout_seed_sensitivity,
        "holdout_lambda_sensitivity_summary": holdout_aggregate_sensitivity,
    }
    outputs = {}
    for name, frame in tables.items():
        path = V22_SUMMARY_DIR / f"{name}.csv"
        frame.to_csv(path, index=False)
        outputs[name] = path
    main_dir = V22_OUTPUT_DIR / MAIN_STUDY_ID / V22_VALIDATION_STAGE
    if (main_dir / "lambda_metrics.csv").exists():
        figure = plot_dense_lambda_frontier()
        path = V22_SUMMARY_DIR / "dense_lambda_frontier.png"
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        outputs["dense_lambda_frontier"] = path
    holdout_main_dir = V22_OUTPUT_DIR / MAIN_STUDY_ID / V22_HOLDOUT_STAGE
    if (holdout_main_dir / "lambda_metrics.csv").exists():
        figure = plot_dense_lambda_frontier(stage=V22_HOLDOUT_STAGE)
        path = V22_SUMMARY_DIR / "holdout_dense_lambda_frontier.png"
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        outputs["holdout_dense_lambda_frontier"] = path
    if not tables["rtg_contrasts"].empty:
        figure = plot_rtg_evidence()
        path = V22_SUMMARY_DIR / "rtg_evidence.png"
        figure.savefig(path, dpi=180, bbox_inches="tight")
        plt.close(figure)
        outputs["rtg_evidence"] = path
    return outputs


__all__ = [
    "MAIN_STUDY_ID",
    "V22_BATCHES_PER_EPOCH",
    "V22_DENSE_LAMBDAS",
    "V22_EPOCHS",
    "V22_HOLDOUT_STAGE",
    "V22_MAIN_SEEDS",
    "V22_OUTPUT_DIR",
    "V22_TRAIN_LAMBDAS",
    "V22_VALIDATION_STAGE",
    "all_specs",
    "core_control_specs",
    "core_controls_ready",
    "core_specs",
    "inverse_volatility_calibration",
    "lambda_mechanism_specs",
    "lambda_sensitivity_tables",
    "load_evidence",
    "load_rtg_targets",
    "mechanism_contrast_table",
    "mechanism_scorecard",
    "matched_sampling_audit",
    "optimization_gate_table",
    "plot_dense_lambda_frontier",
    "plot_rtg_evidence",
    "plot_training_convergence",
    "positive_control_gate_table",
    "positive_control_passed",
    "positive_control_spec",
    "protocol_table",
    "rtg_contrast_table",
    "rtg_mechanism_specs",
    "run_core_controls_if_ready",
    "run_holdout_if_ready",
    "run_specs",
    "save_summary_artifacts",
    "secondary_control_specs",
    "specification_table",
    "teacher_audit",
    "teacher_gate_passed",
    "trajectory_leakage_specs",
]

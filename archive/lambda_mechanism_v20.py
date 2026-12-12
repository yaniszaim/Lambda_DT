from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import lambda_mechanism_v19 as v19


V20_SCHEMA_VERSION = 1
V20_OUTPUT_DIR = Path("data/outputs/lambda_mechanism_v20")
V20_SEEDS = [42, 84]
V20_EPOCHS = 96
V20_BATCHES_PER_EPOCH = 32
V20_VALIDATION_STAGE = "mechanism_validation_2021"
V20_TEST_STAGE = "registered_test_2022_2024"
V20_ROLLING_VALIDATION_STAGE = "rolling_validation_2019"
V20_ROLLING_TEST_STAGE = "rolling_test_2020_2021"
V20_VALIDATION_DATES = tuple(v19.V19_VALIDATION_DATES)
V20_TEST_DATES = tuple(v19.V19_TEST_DATES)
V20_ROLLING_VALIDATION_DATES = ("2019-01-02", "2019-12-31")
V20_ROLLING_TEST_DATES = ("2020-01-02", "2021-12-31")
V20_TRAINED_LAMBDAS = [0.05, 0.2, 1.0, 5.0, 20.0]
V20_HELD_OUT_LAMBDAS = [0.1, 0.5, 2.0, 10.0]


def _base_config() -> dict[str, Any]:
    config = v19._read_v18_config(v19.V18_MAIN_ID)
    config["study"].update(
        {
            "output_dir": str(V20_OUTPUT_DIR),
            "save_outputs": True,
            "save_checkpoints": True,
            "resume_checkpoints": True,
            "retain_training_artifacts": True,
            "checkpoint_every_epochs": 4,
            "v20_schema_version": V20_SCHEMA_VERSION,
        }
    )
    config["model"]["zero_init_lambda_conditioning"] = False
    config["train"].update(
        {
            "epochs": V20_EPOCHS,
            "max_train_batches": V20_BATCHES_PER_EPOCH,
            "validation_every_epochs": 4,
            "validation_max_batches": 16,
            "progress_every_epochs": 4,
        }
    )
    config["train"].setdefault("fixed_objective_log", {})
    config["train"]["fixed_objective_log"].update(
        {
            "enabled": True,
            "include_epoch_zero": True,
            "every_epochs": 4,
            "max_train_batches": 8,
        }
    )
    config["train"].setdefault("early_stopping", {})
    config["train"]["early_stopping"].update(
        {
            "enabled": True,
            "monitor": "val_selection_score",
            "patience": 10,
            "min_delta": 1e-5,
            "min_epochs": 64,
            "increase_patience": None,
        }
    )
    config["train"].setdefault("lr_scheduler", {})
    config["train"]["lr_scheduler"].update(
        {
            "type": "reduce_on_plateau",
            "factor": 0.5,
            "patience": 5,
            "min_lr": 1e-6,
        }
    )
    config["train"]["paired_state_sampling"] = {
        "enabled": True,
        "groups_per_batch": 1,
        "minimum_group_size": 2,
        "require_complete_groups": True,
        "shuffle": True,
    }
    # Same-state batches already contain every available lambda teacher, so a
    # second weighted sampler would obscure the experimental intervention.
    config["train"].setdefault("balanced_sampling", {})
    config["train"]["balanced_sampling"]["enabled"] = False
    config["train"]["lambda_control"]["enabled"] = False
    config["train"]["paired_lambda_supervision"]["enabled"] = False
    config["train"].setdefault("on_the_fly_test", {})
    config["train"]["on_the_fly_test"]["enabled"] = False
    config["trajectories"].update(
        {
            "lambda_label_ablation": "none",
            "lambda_label_ablation_seed": 90210,
            "rtg_label_ablation": "none",
            "rtg_label_ablation_seed": 90210,
            "training_lambda_values": None,
        }
    )
    return config


def _lambda_spec(
    study_id: str,
    question: str,
    *,
    group: str,
    label_ablation: str = "none",
    label_seed: int = 90210,
    rtg_ablation: str = "none",
    condition_on_rtg: bool = True,
    conditioning: str = "token_film",
    ordering_control: bool = False,
    training_lambdas: list[float] | None = None,
    zero_init: bool = False,
    teacher_theory: bool = False,
) -> dict[str, Any]:
    config = _base_config()
    config["model"].update(
        {
            "condition_on_rtg": bool(condition_on_rtg),
            "lambda_conditioning": str(conditioning),
            "zero_init_lambda_conditioning": bool(zero_init),
        }
    )
    config["train"]["rtg_dropout_probability"] = (
        0.25 if condition_on_rtg else 0.0
    )
    config["train"]["lambda_control"]["enabled"] = bool(ordering_control)
    config["trajectories"].update(
        {
            "lambda_label_ablation": str(label_ablation),
            "lambda_label_ablation_seed": int(label_seed),
            "rtg_label_ablation": str(rtg_ablation),
            "rtg_label_ablation_seed": int(label_seed),
            "training_lambda_values": training_lambdas,
        }
    )
    config["study"]["run_name"] = study_id
    return {
        "id": study_id,
        "group": group,
        "model_type": "lambda",
        "question": question,
        "teacher_theory": bool(teacher_theory),
        "config": config,
    }


def _standard_spec(
    study_id: str,
    question: str,
    *,
    condition_on_rtg: bool,
) -> dict[str, Any]:
    config = _base_config()
    config["model"]["condition_on_rtg"] = bool(condition_on_rtg)
    config["train"]["rtg_dropout_probability"] = (
        0.25 if condition_on_rtg else 0.0
    )
    config["study"]["run_name"] = study_id
    return {
        "id": study_id,
        "group": "rtg",
        "model_type": "standard",
        "question": question,
        "config": config,
    }


def real_label_spec() -> dict[str, Any]:
    return _lambda_spec(
        "1D_real_labels_two_seed",
        "Can meaningful teacher labels reproduce the frontier for both seeds?",
        group="positive_control",
        teacher_theory=True,
    )


def core_label_specs() -> list[dict[str, Any]]:
    return [
        real_label_spec(),
        _lambda_spec(
            "1G_reversed_labels_two_seed",
            "Does reversing the economic labels reverse the learned risk direction?",
            group="label_causality",
            label_ablation="reverse",
        ),
        _lambda_spec(
            "1C_constant_labels_two_seed",
            "Does removing lambda information collapse conditional action separation?",
            group="label_causality",
            label_ablation="constant",
        ),
        _lambda_spec(
            "1E_shuffled_labels_two_seed",
            "Can a fixed arbitrary permutation reproduce meaningful lambda control?",
            group="label_causality",
            label_ablation="shuffle",
        ),
    ]


def regularizer_specs() -> list[dict[str, Any]]:
    return [
        _lambda_spec(
            "1B_shuffled_labels_with_regularizer_two_seed",
            "How much frontier can the ordering regularizer create from shuffled labels?",
            group="regularizer",
            label_ablation="shuffle",
            ordering_control=True,
        )
    ]


def rtg_specs() -> list[dict[str, Any]]:
    return [
        _lambda_spec(
            "1A_no_rtg_two_seed",
            "How much lambda control remains when RTG is removed from the model?",
            group="rtg",
            condition_on_rtg=False,
        ),
        _lambda_spec(
            "1A_shuffled_rtg_two_seed",
            "Does breaking the RTG/action association change lambda or RTG response?",
            group="rtg",
            rtg_ablation="shuffle",
        ),
        _lambda_spec(
            "1A_constant_rtg_two_seed",
            "Does replacing training RTG by a constant remove RTG control?",
            group="rtg",
            rtg_ablation="constant",
        ),
        _standard_spec(
            "0A_standard_dt_with_rtg_two_seed",
            "Does a matched standard DT use requested return-to-go?",
            condition_on_rtg=True,
        ),
        _standard_spec(
            "1A_state_only_bc_two_seed",
            "What changes when the matched standard model receives no RTG?",
            condition_on_rtg=False,
        ),
    ]


def design_specs() -> list[dict[str, Any]]:
    return [
        _lambda_spec(
            "1F_rtg_lambda_concat_two_seed",
            "Is the frontier robust to concatenating lambda with RTG?",
            group="interface",
            conditioning="return_concat",
        ),
        _lambda_spec(
            "1H_zero_initialized_lambda_two_seed",
            "Does zero initialization suppress conditional lambda learning?",
            group="initialization",
            zero_init=True,
        ),
    ]


def interpolation_spec() -> dict[str, Any]:
    return _lambda_spec(
        "2A_sparse_lambda_interpolation_two_seed",
        "Can five trained lambda values interpolate to four unseen values?",
        group="interpolation",
        training_lambdas=list(V20_TRAINED_LAMBDAS),
    )


def rolling_replication_spec() -> dict[str, Any]:
    spec = _lambda_spec(
        "3A_rolling_2019_two_seed",
        "Does meaningful lambda control replicate in an earlier chronological fold?",
        group="replication",
    )
    config = spec["config"]
    config["data"]["asset_subset_selection_end_date"] = "2018-09-30"
    config["split"].update(
        {"train_end_date": "2019-12-31", "test_start_date": "2020-01-02"}
    )
    config["train"]["validation_years"] = [2019]
    boundaries = [f"{year}-12-31" for year in range(2012, 2020)]
    config["trajectories"].update(
        {
            "teacher_disk_cache_dir": "data/processed/v20_rolling_teacher_cache",
            "rtg_segment_end_dates": boundaries,
            "rtg_resegment_end_dates": boundaries,
        }
    )
    config["backtest"].update(
        {
            "evaluation_start_date": V20_ROLLING_VALIDATION_DATES[0],
            "evaluation_end_date": V20_ROLLING_VALIDATION_DATES[1],
        }
    )
    return spec


def all_training_specs() -> list[dict[str, Any]]:
    return (
        core_label_specs()
        + regularizer_specs()
        + rtg_specs()
        + design_specs()
        + [interpolation_spec(), rolling_replication_spec()]
    )


def specification_table(specs: Iterable[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        config = spec["config"]
        rows.append(
            {
                "study": spec["id"],
                "group": spec["group"],
                "model": spec["model_type"],
                "lambda_labels": config["trajectories"].get(
                    "lambda_label_ablation", "none"
                ),
                "rtg_labels": config["trajectories"].get(
                    "rtg_label_ablation", "none"
                ),
                "uses_rtg": bool(config["model"].get("condition_on_rtg", True)),
                "interface": config["model"].get("lambda_conditioning", "n/a"),
                "zero_init": bool(
                    config["model"].get("zero_init_lambda_conditioning", False)
                ),
                "ordering_regularizer": bool(
                    config["train"]["lambda_control"].get("enabled", False)
                ),
                "training_lambdas": config["trajectories"].get(
                    "training_lambda_values"
                ),
                "seeds": len(V20_SEEDS),
                "epochs": int(config["train"]["epochs"]),
                "batches_per_epoch": int(config["train"]["max_train_batches"]),
                "maximum_updates_per_seed": int(config["train"]["epochs"])
                * int(config["train"]["max_train_batches"]),
                "question": spec["question"],
            }
        )
    return pd.DataFrame(rows)


def run_specs(
    specs: Iterable[dict[str, Any]],
    *,
    stage: str = V20_VALIDATION_STAGE,
    dates: tuple[str, str] = V20_VALIDATION_DATES,
    force: bool = False,
) -> pd.DataFrame:
    return v19.run_suite(
        list(specs),
        seeds=list(V20_SEEDS),
        stage=stage,
        dates=dates,
        rtg_targets=v19.frozen_rtg_targets(),
        force=force,
        output_root=V20_OUTPUT_DIR,
    )


def load_evidence(stage: str = V20_VALIDATION_STAGE) -> pd.DataFrame:
    return v19.load_evidence(
        stage, latest_only=True, output_root=V20_OUTPUT_DIR
    )


def _history_path(study_id: str, seed: int) -> Path:
    return V20_OUTPUT_DIR / study_id / f"seed_{int(seed)}" / "training_history.csv"


def optimization_gate_table(
    specs: Iterable[dict[str, Any]],
    *,
    minimum_relative_improvement: float = 0.01,
    minimum_absolute_improvement: float = 0.002,
) -> pd.DataFrame:
    rows = []
    for spec in specs:
        for seed in V20_SEEDS:
            path = _history_path(spec["id"], seed)
            if not path.exists():
                rows.append(
                    {
                        "study": spec["id"],
                        "seed": seed,
                        "history_exists": False,
                        "initial_selection": np.nan,
                        "best_selection": np.nan,
                        "selection_improvement": np.nan,
                        "required_improvement": np.nan,
                        "best_epoch": np.nan,
                        "passed": False,
                    }
                )
                continue
            history = pd.read_csv(path)
            selection = pd.to_numeric(
                history.get("val_selection_score"), errors="coerce"
            )
            valid = history[selection.notna()].copy()
            valid["_selection"] = selection[selection.notna()].to_numpy()
            if valid.empty:
                initial = best = best_epoch = np.nan
            else:
                initial_rows = valid[valid["epoch"] == 0]
                initial = float(
                    initial_rows.iloc[0]["_selection"]
                    if not initial_rows.empty
                    else valid.iloc[0]["_selection"]
                )
                after_initial = valid[valid["epoch"] > 0]
                if after_initial.empty:
                    best = best_epoch = np.nan
                else:
                    best_row = after_initial.loc[after_initial["_selection"].idxmin()]
                    best = float(best_row["_selection"])
                    best_epoch = int(best_row["epoch"])
            required = (
                max(
                    float(minimum_absolute_improvement),
                    abs(float(initial)) * float(minimum_relative_improvement),
                )
                if np.isfinite(initial)
                else np.nan
            )
            improvement = (
                float(initial - best)
                if np.isfinite(initial) and np.isfinite(best)
                else np.nan
            )
            passed = bool(
                np.isfinite(improvement)
                and improvement >= required
                and np.isfinite(best_epoch)
                and best_epoch >= 4
            )
            rows.append(
                {
                    "study": spec["id"],
                    "seed": seed,
                    "history_exists": True,
                    "initial_selection": initial,
                    "best_selection": best,
                    "selection_improvement": improvement,
                    "required_improvement": required,
                    "best_epoch": best_epoch,
                    "passed": passed,
                }
            )
    return pd.DataFrame(rows)


def endpoint_by_seed(
    study_id: str,
    stage: str = V20_VALIDATION_STAGE,
) -> pd.DataFrame:
    output = V20_OUTPUT_DIR / study_id / stage
    required = {
        "metrics": output / "lambda_metrics.csv",
        "policy": output / "lambda_policy.csv",
        "ex_ante": output / "ex_ante_by_seed.csv",
        "sleeve": output / "sleeve_endpoints.csv",
        "statewise": output / "statewise_lambda_summary.csv",
    }
    if not all(path.exists() for path in required.values()):
        return pd.DataFrame()
    metrics = pd.read_csv(required["metrics"])
    policy = pd.read_csv(required["policy"])
    ex_ante = pd.read_csv(required["ex_ante"])
    sleeve = pd.read_csv(required["sleeve"])
    statewise = pd.read_csv(required["statewise"])
    rows = []
    for seed in sorted(metrics["seed"].unique()):
        seed_metrics = metrics[metrics["seed"] == seed].sort_values("lambda_value")
        seed_policy = policy[policy["seed"] == seed].sort_values("lambda_value")
        seed_ex_ante = ex_ante[ex_ante["seed"] == seed].sort_values("lambda_value")
        seed_sleeve = sleeve[
            (sleeve["seed"] == seed) & (sleeve["sleeve"] == "full_portfolio")
        ]
        seed_statewise = statewise[statewise["seed"] == seed]
        low_metrics, high_metrics = seed_metrics.iloc[0], seed_metrics.iloc[-1]
        low_policy, high_policy = seed_policy.iloc[0], seed_policy.iloc[-1]
        low_ex_ante, high_ex_ante = seed_ex_ante.iloc[0], seed_ex_ante.iloc[-1]
        rows.append(
            {
                "study": study_id,
                "seed": int(seed),
                "return_delta": float(
                    high_metrics["annualized_return"]
                    - low_metrics["annualized_return"]
                ),
                "volatility_delta": float(
                    high_metrics["annualized_volatility"]
                    - low_metrics["annualized_volatility"]
                ),
                "downside_delta": float(
                    high_metrics["downside_deviation"]
                    - low_metrics["downside_deviation"]
                ),
                "max_drawdown_delta": float(
                    high_metrics["max_drawdown"] - low_metrics["max_drawdown"]
                ),
                "effective_assets_delta": float(
                    high_policy["avg_effective_assets"]
                    - low_policy["avg_effective_assets"]
                ),
                "turnover_delta": float(
                    high_policy["avg_turnover"] - low_policy["avg_turnover"]
                ),
                "ex_ante_return_delta": float(
                    high_ex_ante["ex_ante_expected_return"]
                    - low_ex_ante["ex_ante_expected_return"]
                ),
                "ex_ante_volatility_delta": float(
                    high_ex_ante["ex_ante_volatility"]
                    - low_ex_ante["ex_ante_volatility"]
                ),
                "endpoint_action_l1": float(
                    seed_sleeve["endpoint_action_l1"].iloc[0]
                ),
                "statewise_risk_order_fraction": float(
                    seed_statewise["risk_order_fraction"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def frontier_gate_table(
    study_id: str,
    stage: str = V20_VALIDATION_STAGE,
) -> pd.DataFrame:
    endpoints = endpoint_by_seed(study_id, stage)
    if endpoints.empty:
        return pd.DataFrame(
            [{"study": study_id, "seed": np.nan, "passed": False}]
        )
    endpoints = endpoints.copy()
    endpoints["action_gate"] = endpoints["endpoint_action_l1"] >= 0.35
    endpoints["ex_ante_risk_gate"] = (
        endpoints["ex_ante_volatility_delta"] <= -0.01
    )
    endpoints["realized_risk_gate"] = endpoints["volatility_delta"] <= -0.001
    endpoints["statewise_order_gate"] = (
        endpoints["statewise_risk_order_fraction"] >= 0.80
    )
    endpoints["passed"] = endpoints[
        [
            "action_gate",
            "ex_ante_risk_gate",
            "realized_risk_gate",
            "statewise_order_gate",
        ]
    ].all(axis=1)
    return endpoints


def _all_seeds_pass(frame: pd.DataFrame, study_id: str) -> bool:
    selected = frame[frame["study"] == study_id]
    return bool(
        len(selected) == len(V20_SEEDS)
        and selected["passed"].fillna(False).all()
    )


def run_registered_test_if_ready(
    spec: dict[str, Any],
    *,
    force: bool = False,
) -> pd.DataFrame:
    optimization = optimization_gate_table([spec])
    frontier = frontier_gate_table(spec["id"], V20_VALIDATION_STAGE)
    ready = _all_seeds_pass(optimization, spec["id"]) and _all_seeds_pass(
        frontier, spec["id"]
    )
    if not ready:
        print(
            f"Test remains closed for {spec['id']}: both seeds must pass "
            "the optimization and validation-frontier gates."
        )
        return pd.DataFrame()
    return run_specs(
        [spec],
        stage=V20_TEST_STAGE,
        dates=V20_TEST_DATES,
        force=force,
    )


def run_rolling_test_if_ready(
    spec: dict[str, Any],
    *,
    force: bool = False,
) -> pd.DataFrame:
    optimization = optimization_gate_table([spec])
    frontier = frontier_gate_table(spec["id"], V20_ROLLING_VALIDATION_STAGE)
    ready = _all_seeds_pass(optimization, spec["id"]) and _all_seeds_pass(
        frontier, spec["id"]
    )
    if not ready:
        print(
            f"Rolling test remains closed for {spec['id']}: both seeds must pass "
            "the 2019 optimization and frontier gates."
        )
        return pd.DataFrame()
    return run_specs(
        [spec],
        stage=V20_ROLLING_TEST_STAGE,
        dates=V20_ROLLING_TEST_DATES,
        force=force,
    )


def rtg_evidence_table(
    stage: str = V20_VALIDATION_STAGE,
) -> pd.DataFrame:
    evidence = load_evidence(stage)
    if evidence.empty or "study" not in evidence.columns:
        return pd.DataFrame()
    studies = {
        "1D_real_labels_two_seed": "Lambda DT: observed RTG",
        "1A_no_rtg_two_seed": "Lambda DT: no RTG",
        "1A_shuffled_rtg_two_seed": "Lambda DT: shuffled RTG",
        "1A_constant_rtg_two_seed": "Lambda DT: constant RTG",
        "0A_standard_dt_with_rtg_two_seed": "Standard DT: observed RTG",
        "1A_state_only_bc_two_seed": "State-only behavior cloning",
    }
    rows = []
    for study_id, label in studies.items():
        selected = evidence[evidence["study"] == study_id]
        if selected.empty:
            continue
        row = selected.iloc[-1]

        def first_finite(*columns: str) -> float:
            for column in columns:
                value = float(pd.to_numeric(row.get(column, np.nan), errors="coerce"))
                if np.isfinite(value):
                    return value
            return np.nan

        rows.append(
            {
                "study": study_id,
                "condition": label,
                "rtg_action_response": first_finite(
                    "surface_rtg_action_l1_mean", "rtg_endpoint_action_l1"
                ),
                "rtg_return_effect": first_finite(
                    "surface_rtg_return_effect", "rtg_return_delta"
                ),
                "rtg_volatility_effect": first_finite(
                    "surface_rtg_volatility_effect", "rtg_volatility_delta"
                ),
                "lambda_action_response": first_finite(
                    "surface_lambda_action_l1_mean"
                ),
                "best_validation_loss": first_finite("best_val_loss"),
            }
        )
    return pd.DataFrame(rows)


def interpolation_table(
    stage: str = V20_VALIDATION_STAGE,
) -> pd.DataFrame:
    path = (
        V20_OUTPUT_DIR
        / interpolation_spec()["id"]
        / stage
        / "teacher_student_tracking.csv"
    )
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    return (
        frame.groupby(["seen_during_training", "lambda_value"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            action_l1_mean=("action_l1", "mean"),
            action_l1_std=("action_l1", "std"),
            volatility_error_mean=("volatility_error", "mean"),
            expected_return_error_mean=("expected_return_error", "mean"),
        )
        .sort_values("lambda_value")
    )


def teacher_transfer_tables(
    study_id: str = "1D_real_labels_two_seed",
    stage: str = V20_VALIDATION_STAGE,
) -> dict[str, pd.DataFrame]:
    output = V20_OUTPUT_DIR / study_id / stage
    files = {
        "teacher_theory": "teacher_theory_summary.csv",
        "tracking": "teacher_student_tracking.csv",
        "endpoint_transfer": "teacher_student_endpoint_transfer.csv",
        "margin": "monotonicity_margin_diagnostics.csv",
    }
    return {
        name: pd.read_csv(output / filename)
        for name, filename in files.items()
        if (output / filename).exists()
    }


def plot_teacher_transfer(
    study_id: str = "1D_real_labels_two_seed",
    stage: str = V20_VALIDATION_STAGE,
) -> plt.Figure:
    tables = teacher_transfer_tables(study_id, stage)
    required = {"teacher_theory", "endpoint_transfer", "margin"}
    missing = sorted(required - set(tables))
    if missing:
        raise FileNotFoundError(
            f"Missing teacher-transfer outputs for {study_id}: {missing}"
        )
    theory = tables["teacher_theory"]
    transfer = tables["endpoint_transfer"]
    margin = tables["margin"]
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.5))

    labels = [
        f"{low:g}-{high:g}"
        for low, high in zip(theory["lambda_low"], theory["lambda_high"])
    ]
    axes[0].plot(labels, theory["risk_order_fraction"], marker="o", label="risk order")
    axes[0].plot(
        labels,
        theory["utility_inequality_fraction"],
        marker="o",
        label="utility inequalities",
    )
    axes[0].set_ylim(-0.05, 1.05)
    axes[0].set_title("Teacher ordering by adjacent lambda")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend()

    x = np.arange(len(transfer))
    width = 0.35
    axes[1].bar(
        x - width / 2,
        transfer["action_transfer_ratio"],
        width,
        label="action span",
    )
    axes[1].bar(
        x + width / 2,
        transfer["risk_transfer_ratio"],
        width,
        label="risk span",
    )
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"seed {seed}" for seed in transfer["seed"]])
    axes[1].axhline(1.0, color="black", linewidth=0.8, linestyle="--")
    axes[1].set_title("Student / teacher transfer ratio")
    axes[1].legend()

    for seed, group in margin.groupby("seed"):
        axes[2].scatter(
            group["teacher_volatility_gap"],
            group["model_volatility_gap"],
            s=10,
            alpha=0.35,
            label=f"seed {int(seed)}",
        )
    axes[2].axhline(0.0, color="black", linewidth=0.8)
    axes[2].set_xlabel("teacher endpoint volatility gap")
    axes[2].set_ylabel("student endpoint volatility gap")
    axes[2].set_title("Statewise teacher-to-student transfer")
    axes[2].legend()
    for axis in axes:
        axis.grid(alpha=0.22)
    figure.tight_layout()
    return figure


def plot_lambda_rtg_surface(
    study_id: str = "1D_real_labels_two_seed",
    stage: str = V20_VALIDATION_STAGE,
) -> plt.Figure:
    path = V20_OUTPUT_DIR / study_id / stage / "lambda_rtg_surface_metrics.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing RTG surface output: {path}")
    frame = pd.read_csv(path)
    frame = (
        frame.groupby(["target_rtg", "lambda_value"], as_index=False)
        .mean(numeric_only=True)
        .sort_values(["target_rtg", "lambda_value"])
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for axis, metric, title in [
        (axes[0], "annualized_return", "Annualized return"),
        (axes[1], "annualized_volatility", "Annualized volatility"),
    ]:
        pivot = frame.pivot(
            index="target_rtg", columns="lambda_value", values=metric
        ).sort_index().sort_index(axis=1)
        image = axis.imshow(pivot.to_numpy(), aspect="auto", origin="lower")
        axis.set_xticks(np.arange(len(pivot.columns)))
        axis.set_xticklabels([f"{value:g}" for value in pivot.columns])
        axis.set_yticks(np.arange(len(pivot.index)))
        axis.set_yticklabels([f"{value:.3f}" for value in pivot.index])
        axis.set_xlabel("lambda")
        axis.set_ylabel("requested RTG")
        axis.set_title(title)
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    return figure


def mechanism_scorecard(
    stage: str = V20_VALIDATION_STAGE,
) -> pd.DataFrame:
    evidence = load_evidence(stage)
    specs = all_training_specs()
    optimization = optimization_gate_table(specs)

    def evidence_value(study: str, column: str) -> float:
        if evidence.empty or "study" not in evidence.columns:
            return np.nan
        selected = evidence[evidence["study"] == study]
        if selected.empty:
            return np.nan
        return float(pd.to_numeric(selected.iloc[-1].get(column), errors="coerce"))

    def endpoint_mean(study: str, column: str) -> float:
        frame = endpoint_by_seed(study, stage)
        return float(frame[column].mean()) if column in frame else np.nan

    real = "1D_real_labels_two_seed"
    reverse = "1G_reversed_labels_two_seed"
    constant = "1C_constant_labels_two_seed"
    shuffled = "1E_shuffled_labels_two_seed"
    regularized = "1B_shuffled_labels_with_regularizer_two_seed"
    concat = "1F_rtg_lambda_concat_two_seed"
    zero_init = "1H_zero_initialized_lambda_two_seed"
    interpolation = "2A_sparse_lambda_interpolation_two_seed"
    rolling = "3A_rolling_2019_two_seed"

    real_action = endpoint_mean(real, "endpoint_action_l1")
    rolling_endpoints = endpoint_by_seed(
        rolling, V20_ROLLING_VALIDATION_STAGE
    )
    rolling_risk_delta = (
        float(rolling_endpoints["ex_ante_volatility_delta"].mean())
        if not rolling_endpoints.empty
        else np.nan
    )
    rows = [
        {
            "question": "Did the positive control optimize for both seeds?",
            "evidence": float(_all_seeds_pass(optimization, real)),
            "criterion": "both seed-level optimization gates pass",
            "passed": _all_seeds_pass(optimization, real),
        },
        {
            "question": "Does the real-label frontier hold for both seeds?",
            "evidence": endpoint_mean(real, "statewise_risk_order_fraction"),
            "criterion": "both validation-frontier gates pass",
            "passed": _all_seeds_pass(frontier_gate_table(real, stage), real),
        },
        {
            "question": "Do constant labels remove most action control?",
            "evidence": endpoint_mean(constant, "endpoint_action_l1")
            / max(real_action, 1e-8),
            "criterion": "constant/real endpoint action L1 <= 0.35",
            "passed": endpoint_mean(constant, "endpoint_action_l1")
            / max(real_action, 1e-8)
            <= 0.35,
        },
        {
            "question": "Do meaningful labels beat shuffled labels?",
            "evidence": endpoint_mean(real, "statewise_risk_order_fraction")
            - endpoint_mean(shuffled, "statewise_risk_order_fraction"),
            "criterion": "statewise ordering advantage >= 0.20",
            "passed": endpoint_mean(real, "statewise_risk_order_fraction")
            - endpoint_mean(shuffled, "statewise_risk_order_fraction")
            >= 0.20,
        },
        {
            "question": "Do reversed labels reverse ex-ante risk direction?",
            "evidence": endpoint_mean(reverse, "ex_ante_volatility_delta"),
            "criterion": "both seeds optimize and mean high-minus-low risk >= 0.01",
            "passed": _all_seeds_pass(optimization, reverse)
            and endpoint_mean(reverse, "ex_ante_volatility_delta") >= 0.01,
        },
        {
            "question": "Can the regularizer manufacture the real frontier?",
            "evidence": endpoint_mean(regularized, "endpoint_action_l1")
            / max(real_action, 1e-8),
            "criterion": "regularized-shuffle/real action L1 <= 0.35",
            "passed": endpoint_mean(regularized, "endpoint_action_l1")
            / max(real_action, 1e-8)
            <= 0.35,
        },
        {
            "question": "Does RTG create a nontrivial action response?",
            "evidence": evidence_value(real, "surface_rtg_action_l1_mean"),
            "criterion": "mean RTG action response >= 0.02",
            "passed": evidence_value(real, "surface_rtg_action_l1_mean") >= 0.02,
        },
        {
            "question": "Is lambda control robust to RTG concatenation?",
            "evidence": endpoint_mean(concat, "ex_ante_volatility_delta"),
            "criterion": "both concat frontier gates pass",
            "passed": _all_seeds_pass(frontier_gate_table(concat, stage), concat),
        },
        {
            "question": "Does zero initialization preserve lambda control?",
            "evidence": endpoint_mean(zero_init, "endpoint_action_l1")
            / max(real_action, 1e-8),
            "criterion": "zero-init/real action L1 >= 0.75",
            "passed": endpoint_mean(zero_init, "endpoint_action_l1")
            / max(real_action, 1e-8)
            >= 0.75,
        },
        {
            "question": "Does the model interpolate to unseen lambda values?",
            "evidence": evidence_value(
                interpolation, "heldout_to_seen_action_error_ratio"
            ),
            "criterion": "ratio <= 1.5 and statewise order >= 0.80",
            "passed": evidence_value(
                interpolation, "heldout_to_seen_action_error_ratio"
            )
            <= 1.5
            and endpoint_mean(interpolation, "statewise_risk_order_fraction")
            >= 0.80,
        },
        {
            "question": "Does risk control replicate in the 2019 fold?",
            "evidence": rolling_risk_delta,
            "criterion": "both rolling validation-frontier gates pass",
            "passed": _all_seeds_pass(
                frontier_gate_table(rolling, V20_ROLLING_VALIDATION_STAGE), rolling
            ),
        },
    ]
    frame = pd.DataFrame(rows)
    frame["passed"] = frame["passed"].fillna(False).astype(bool)
    return frame


def plot_two_seed_frontier(
    study_id: str = "1D_real_labels_two_seed",
    stage: str = V20_VALIDATION_STAGE,
) -> plt.Figure:
    output = V20_OUTPUT_DIR / study_id / stage
    metrics = pd.read_csv(output / "lambda_metrics_summary.csv").sort_values(
        "lambda_value"
    )
    policy = pd.read_csv(output / "lambda_policy_summary.csv").sort_values(
        "lambda_value"
    )
    ex_ante = pd.read_csv(output / "ex_ante_summary.csv").sort_values(
        "lambda_value"
    )
    panels = [
        (metrics, "annualized_return_mean", "annualized_return_std", "Annualized return"),
        (
            metrics,
            "annualized_volatility_mean",
            "annualized_volatility_std",
            "Realized volatility",
        ),
        (ex_ante, "ex_ante_volatility_mean", "ex_ante_volatility_std", "Ex-ante volatility"),
        (
            policy,
            "avg_effective_assets_mean",
            "avg_effective_assets_std",
            "Effective assets",
        ),
    ]
    figure, axes = plt.subplots(1, 4, figsize=(20, 4.2))
    for axis, (frame, mean_column, std_column, title) in zip(axes, panels):
        x = frame["lambda_value"].to_numpy(dtype=float)
        mean = frame[mean_column].to_numpy(dtype=float)
        std = (
            frame[std_column].fillna(0.0).to_numpy(dtype=float)
            if std_column in frame
            else np.zeros_like(mean)
        )
        axis.plot(x, mean, marker="o", linewidth=2)
        axis.fill_between(x, mean - std, mean + std, alpha=0.18)
        axis.set_xscale("log")
        axis.set_title(title)
        axis.set_xlabel("lambda")
        axis.grid(alpha=0.25)
    figure.suptitle(f"{study_id}: two-seed validation frontier", y=1.03)
    figure.tight_layout()
    return figure


def plot_causal_controls(
    stage: str = V20_VALIDATION_STAGE,
) -> plt.Figure:
    studies = [
        "1D_real_labels_two_seed",
        "1G_reversed_labels_two_seed",
        "1C_constant_labels_two_seed",
        "1E_shuffled_labels_two_seed",
        "1B_shuffled_labels_with_regularizer_two_seed",
        "1F_rtg_lambda_concat_two_seed",
        "1H_zero_initialized_lambda_two_seed",
    ]
    rows = []
    for study in studies:
        frame = endpoint_by_seed(study, stage)
        if frame.empty:
            continue
        rows.append(
            {
                "study": study.replace("_two_seed", ""),
                "action_l1": frame["endpoint_action_l1"].mean(),
                "action_l1_std": frame["endpoint_action_l1"].std(),
                "ex_ante_volatility_delta": frame[
                    "ex_ante_volatility_delta"
                ].mean(),
                "ex_ante_volatility_delta_std": frame[
                    "ex_ante_volatility_delta"
                ].std(),
                "statewise_order": frame[
                    "statewise_risk_order_fraction"
                ].mean(),
                "statewise_order_std": frame[
                    "statewise_risk_order_fraction"
                ].std(),
            }
        )
    summary = pd.DataFrame(rows)
    if summary.empty:
        figure, axis = plt.subplots(figsize=(10, 3))
        axis.text(
            0.5,
            0.5,
            "No completed V20 causal-control outputs are available yet.",
            ha="center",
            va="center",
        )
        axis.axis("off")
        figure.tight_layout()
        return figure
    figure, axes = plt.subplots(1, 3, figsize=(18, 5))
    panels = [
        ("action_l1", "action_l1_std", "Endpoint action L1"),
        (
            "ex_ante_volatility_delta",
            "ex_ante_volatility_delta_std",
            "Ex-ante volatility: high - low",
        ),
        ("statewise_order", "statewise_order_std", "Statewise risk ordering"),
    ]
    for axis, (mean_column, std_column, title) in zip(axes, panels):
        axis.bar(
            np.arange(len(summary)),
            summary[mean_column],
            yerr=summary[std_column].fillna(0.0),
            capsize=3,
        )
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_xticks(np.arange(len(summary)))
        axis.set_xticklabels(summary["study"], rotation=50, ha="right")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    return figure


def plot_training_gates(specs: Iterable[dict[str, Any]]) -> plt.Figure:
    specs = list(specs)
    figure, axes = plt.subplots(
        len(specs), 1, figsize=(11, max(3.0, 2.5 * len(specs))), squeeze=False
    )
    for axis, spec in zip(axes[:, 0], specs):
        for seed in V20_SEEDS:
            path = _history_path(spec["id"], seed)
            if not path.exists():
                continue
            history = pd.read_csv(path)
            axis.plot(
                history["epoch"],
                history["val_selection_score"],
                marker="o",
                markersize=2.5,
                label=f"seed {seed}",
            )
        axis.set_title(spec["id"])
        axis.set_xlabel("epoch")
        axis.set_ylabel("validation selection")
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    return figure

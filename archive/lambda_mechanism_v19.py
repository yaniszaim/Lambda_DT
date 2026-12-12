from __future__ import annotations

from copy import deepcopy
import gc
import hashlib
import json
from pathlib import Path
import shutil
from typing import Any, Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

import frontier_publication_v14 as v14
import frontier_recovery_v13 as v13
import heldout_frontier_v18 as v18
import lambda_mechanism_v16 as v16
import lambda_mechanism_v17 as v17
from frontier_recovery import paired_endpoint_block_bootstrap
from masked_full_universe import (
    compact_masked_study_in_place,
    full_universe_history_summary,
    run_masked_full_universe_study,
)


V19_SCHEMA_VERSION = 1
V19_OUTPUT_DIR = Path("data/outputs/lambda_mechanism_v19")
V18_OUTPUT_DIR = Path("data/outputs/heldout_frontier_v18")
V18_MAIN_ID = "A2_large_token_film_rtg"
V18_NO_RTG_ID = "A2_large_token_film_rtg_no_rtg"
V19_SCREEN_SEED = 42
V19_CONFIRMATION_SEEDS = [42, 84, 126]
V19_SHUFFLE_SEEDS = [90210, 31415, 27182]
V19_VALIDATION_DATES = tuple(v18.V18_VALIDATION_DATES)
V19_TEST_DATES = tuple(v18.V18_TEST_DATES)
V19_TRAINED_LAMBDAS = [0.05, 0.2, 1.0, 5.0, 20.0]
V19_HELD_OUT_LAMBDAS = [0.1, 0.5, 2.0, 10.0]
# Keep V18's within-epoch batch coverage. Halving this to 12 batches left the
# positive control near its initialization even after a similar update count.
V19_SCREEN_EPOCHS = 40
V19_SCREEN_BATCHES = 24


def _read_v18_config(run_id: str) -> dict[str, Any]:
    path = V18_OUTPUT_DIR / run_id / "config.json"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing frozen V18 config: {path}. Run lambda_dt_heldout_frontier_v18.ipynb first."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def _base_spec(run_id: str = V18_MAIN_ID) -> dict[str, Any]:
    config = _read_v18_config(run_id)
    config["study"].update(
        {
            "output_dir": str(V19_OUTPUT_DIR),
            "save_outputs": True,
            "save_checkpoints": True,
            "resume_checkpoints": True,
            "retain_training_artifacts": True,
        }
    )
    return config


def reference_spec() -> dict[str, Any]:
    config = _base_spec(V18_MAIN_ID)
    return {
        "id": V18_MAIN_ID,
        "group": "reference",
        "model_type": "lambda",
        "question": "Frozen V18 reference frontier; no optimizer updates are permitted.",
        "config": config,
    }


def exact_no_rtg_spec() -> dict[str, Any]:
    config = _base_spec(V18_NO_RTG_ID)
    return {
        "id": V18_NO_RTG_ID,
        "group": "rtg",
        "model_type": "lambda",
        "question": "Does the exact V18 frontier survive after RTG is removed?",
        "config": config,
    }


def _screen_base() -> dict[str, Any]:
    config = _base_spec(V18_MAIN_ID)
    # V18 learned its frontier with a randomly initialized lambda token. Forcing
    # both lambda paths to zero creates a symmetric average-policy solution: the
    # imitation gradients largely cancel and the positive control cannot learn.
    # Every causal screen uses the same initialization rule, while constant and
    # shuffled-label controls measure any frontier caused by initialization alone.
    config["model"]["zero_init_lambda_conditioning"] = False
    config["train"].update(
        {
            "epochs": V19_SCREEN_EPOCHS,
            "max_train_batches": V19_SCREEN_BATCHES,
            "validation_every_epochs": 4,
            "validation_max_batches": 8,
            "progress_every_epochs": 4,
        }
    )
    config["train"]["fixed_objective_log"].update(
        {"every_epochs": 4, "max_train_batches": 4}
    )
    config["train"]["early_stopping"].update(
        {"patience": 7, "min_epochs": 32, "increase_patience": None}
    )
    config["study"]["checkpoint_every_epochs"] = 4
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
) -> dict[str, Any]:
    config = _screen_base()
    config["model"].update(
        {
            "condition_on_rtg": bool(condition_on_rtg),
            "lambda_conditioning": str(conditioning),
        }
    )
    config["train"]["rtg_dropout_probability"] = 0.25 if condition_on_rtg else 0.0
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
        "config": config,
    }


def _standard_spec(
    study_id: str,
    question: str,
    *,
    condition_on_rtg: bool,
) -> dict[str, Any]:
    config = _screen_base()
    config["model"]["condition_on_rtg"] = bool(condition_on_rtg)
    config["train"]["rtg_dropout_probability"] = 0.25 if condition_on_rtg else 0.0
    config["study"]["run_name"] = study_id
    return {
        "id": study_id,
        "group": "rtg",
        "model_type": "standard",
        "question": question,
        "config": config,
    }


def screen_specs() -> list[dict[str, Any]]:
    specs = [
        _lambda_spec(
            "1D_real_labels_no_control_budget",
            "Positive control: can the reduced budget reproduce the V18 mechanism?",
            group="positive_control",
        ),
        _lambda_spec(
            "1G_reversed_labels_no_control",
            "Does reversing economically ordered labels reverse the risk direction?",
            group="label_causality",
            label_ablation="reverse",
        ),
        _lambda_spec(
            "1C_constant_labels_no_control",
            "Does action separation collapse when lambda carries no information?",
            group="label_causality",
            label_ablation="constant",
        ),
        _lambda_spec(
            "1B_shuffled_labels_with_control",
            "How much ordering can the auxiliary regularizer manufacture from shuffled labels?",
            group="regularizer",
            label_ablation="shuffle",
            ordering_control=True,
        ),
        _lambda_spec(
            "1C_constant_labels_with_control",
            "Can the auxiliary regularizer manufacture control from constant labels?",
            group="regularizer",
            label_ablation="constant",
            ordering_control=True,
        ),
        _lambda_spec(
            "1F_rtg_lambda_concatenation",
            "Does the real-label frontier survive RTG/lambda concatenation?",
            group="interface",
            conditioning="return_concat",
        ),
        _lambda_spec(
            "1A_shuffled_rtg",
            "Does breaking the RTG/action association change lambda control?",
            group="rtg",
            rtg_ablation="shuffle",
        ),
        _lambda_spec(
            "1A_constant_rtg",
            "Does replacing training RTG with a constant change lambda control?",
            group="rtg",
            rtg_ablation="constant",
        ),
        _standard_spec(
            "0A_standard_dt_with_rtg",
            "Does a matched standard DT respond to requested RTG?",
            condition_on_rtg=True,
        ),
        _standard_spec(
            "1A_state_only_behavior_cloning",
            "How does the matched state-only policy compare with standard DT?",
            condition_on_rtg=False,
        ),
    ]
    for index, shuffle_seed in enumerate(V19_SHUFFLE_SEEDS, start=1):
        specs.append(
            _lambda_spec(
                f"1E_shuffled_labels_no_control_{index}",
                "Does an arbitrary label permutation reproduce the real-label frontier?",
                group="label_causality",
                label_ablation="shuffle",
                label_seed=shuffle_seed,
            )
        )
    return specs


def interpolation_spec() -> dict[str, Any]:
    return _lambda_spec(
        "2A_heldout_lambda_interpolation",
        "Can one model interpolate to four lambda values absent from training?",
        group="interpolation",
        training_lambdas=list(V19_TRAINED_LAMBDAS),
    )


def rolling_replication_spec() -> dict[str, Any]:
    spec = _lambda_spec(
        "3A_rolling_2019_validation_2020_2021_test",
        "Does the frozen mechanism replicate in an earlier chronological fold?",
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
            "teacher_disk_cache_dir": "data/processed/v19_rolling_teacher_cache",
            "rtg_segment_end_dates": boundaries,
            "rtg_resegment_end_dates": boundaries,
        }
    )
    config["backtest"].update(
        {"evaluation_start_date": "2019-01-02", "evaluation_end_date": "2019-12-31"}
    )
    return spec


def specification_table(specs: Iterable[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        config = spec["config"]
        rows.append(
            {
                "study": spec["id"],
                "group": spec["group"],
                "model_type": spec["model_type"],
                "rtg": bool(config["model"].get("condition_on_rtg", True)),
                "rtg_labels": config["trajectories"].get("rtg_label_ablation", "none"),
                "lambda_labels": config["trajectories"].get("lambda_label_ablation", "none"),
                "lambda_interface": config["model"].get("lambda_conditioning", "n/a"),
                "ordering_regularizer": bool(config["train"]["lambda_control"].get("enabled", False)),
                "training_lambdas": config["trajectories"].get("training_lambda_values"),
                "epochs": int(config["train"]["epochs"]),
                "batches_per_epoch": int(config["train"]["max_train_batches"]),
                "maximum_updates": int(config["train"]["epochs"])
                * int(config["train"]["max_train_batches"]),
                "question": spec["question"],
            }
        )
    return pd.DataFrame(rows)


def link_v18_checkpoints(
    run_id: str,
    seeds: Iterable[int],
) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        source = (
            V18_OUTPUT_DIR / run_id / f"seed_{int(seed)}" / "training_checkpoint.pt"
        )
        target = (
            V19_OUTPUT_DIR / run_id / f"seed_{int(seed)}" / "training_checkpoint.pt"
        )
        status = "missing_source"
        if source.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                try:
                    target.symlink_to(source.resolve())
                    status = "linked"
                except OSError:
                    shutil.copy2(source, target)
                    status = "copied"
            else:
                status = "already_available"
        rows.append(
            {
                "run_id": run_id,
                "seed": int(seed),
                "source": str(source),
                "target": str(target),
                "status": status,
            }
        )
    return pd.DataFrame(rows)


def _json_ready(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    raise TypeError(f"Cannot serialize {type(value)!r}")


def _fingerprint(config: dict[str, Any], model_type: str) -> str:
    hashes = {}
    for path in [Path(__file__), Path("masked_full_universe.py")]:
        if path.exists():
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    payload = {
        "schema": V19_SCHEMA_VERSION,
        "model_type": model_type,
        "config": config,
        "source_hashes": hashes,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()[:20]


def _load_cached(path: Path, fingerprint: str) -> dict[str, Any] | None:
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
        "best_val_selection_score": float(numeric.get("best_selection_score", np.nan)),
        "best_val_loss": float(numeric.get("best_val_loss", np.nan)),
        "final_val_loss": float(numeric.get("final_val_loss", np.nan)),
    }


def _save_lambda_evaluation(evaluation: dict[str, Any], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    file_map = {
        "all_metrics": "lambda_metrics.csv",
        "summary_metrics": "lambda_metrics_summary.csv",
        "all_policy_diagnostics": "lambda_policy.csv",
        "summary_policy_diagnostics": "lambda_policy_summary.csv",
        "yearly_metrics": "lambda_yearly_metrics.csv",
        "lambda_monotonicity": "lambda_monotonicity.csv",
    }
    for key, filename in file_map.items():
        evaluation[key].to_csv(output_dir / filename, index=False)


def _raw_consensus_teachers() -> dict[float, dict[str, Any]]:
    cache_files = sorted(
        Path("data/processed/v18_consensus_teacher_cache").glob(
            "teacher_actions_*.pt"
        )
    )
    if not cache_files:
        raise FileNotFoundError(
            "The V18 consensus-teacher cache is missing. Run V18 once before V19."
        )
    payload = torch.load(cache_files[-1], map_location="cpu", weights_only=False)
    teachers = {}
    for trajectory in payload.get("raw_trajectories", []):
        variant = dict(trajectory.get("variant", {}))
        raw_lambda = float(
            variant.get("teacher_lambda", variant.get("risk_aversion", np.nan))
        )
        if np.isfinite(raw_lambda):
            lambda_value = min(
                (float(value) for value in v18.V18_LAMBDAS),
                key=lambda value: abs(value - raw_lambda),
            )
            if not np.isclose(lambda_value, raw_lambda, rtol=1e-5, atol=1e-7):
                raise ValueError(
                    f"Cached teacher lambda {raw_lambda:g} is not on the V18 grid."
                )
            teachers[lambda_value] = trajectory
    if len(teachers) != len(v18.V18_LAMBDAS):
        raise ValueError(
            f"Expected {len(v18.V18_LAMBDAS)} cached consensus teachers; found {len(teachers)}."
        )
    return teachers


def _aligned_factor_inputs(
    weights: pd.DataFrame,
    bundle: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    bundle_dates = pd.DatetimeIndex(bundle["dates"])
    positions = bundle_dates.get_indexer(pd.DatetimeIndex(weights.index))
    if bool((positions < 0).any()):
        raise ValueError("Portfolio dates are not contained in the market bundle.")
    asset_lookup = {str(asset): index for index, asset in enumerate(bundle["permnos"])}
    try:
        columns = np.asarray(
            [asset_lookup[str(column)] for column in weights.columns], dtype=int
        )
    except KeyError as error:
        raise ValueError(f"Portfolio asset is absent from the market bundle: {error}") from error
    expected = np.asarray(bundle["ex_ante_expected_returns"], dtype=np.float64)[
        positions
    ][:, columns]
    idio = np.asarray(
        bundle["ex_ante_idiosyncratic_variance"], dtype=np.float64
    )[positions][:, columns]
    beta = np.asarray(bundle["ex_ante_factor_beta"], dtype=np.float64)[positions][
        :, columns
    ]
    factor_variance = np.asarray(
        bundle["ex_ante_factor_variance"], dtype=np.float64
    )[positions].reshape(-1)
    return (
        weights.to_numpy(dtype=np.float64),
        expected,
        idio,
        beta,
        factor_variance,
    )


def factor_policy_series(
    weights: pd.DataFrame,
    bundle: dict[str, Any],
) -> pd.DataFrame:
    values, expected, idio, beta, factor_variance = _aligned_factor_inputs(
        weights, bundle
    )
    expected_return = np.sum(values * expected, axis=1)
    idiosyncratic_variance = np.sum(np.square(values) * idio, axis=1)
    beta_exposure = np.sum(values * beta, axis=1)
    systematic_variance = factor_variance * np.square(beta_exposure)
    variance = np.clip(idiosyncratic_variance + systematic_variance, 0.0, None)
    asset_volatility = np.sqrt(
        np.clip(idio + factor_variance[:, None] * np.square(beta), 0.0, None)
    )
    concentration = np.square(values).sum(axis=1)
    return pd.DataFrame(
        {
            "expected_return": expected_return,
            "variance": variance,
            "volatility": np.sqrt(variance),
            "idiosyncratic_variance": idiosyncratic_variance,
            "systematic_variance": systematic_variance,
            "beta_exposure": beta_exposure,
            "asset_volatility_exposure": np.sum(values * asset_volatility, axis=1),
            "concentration": concentration,
            "effective_assets": 1.0 / np.clip(concentration, 1e-12, None),
        },
        index=weights.index,
    )


def _teacher_weights(
    trajectory: dict[str, Any],
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    frame = pd.DataFrame(
        np.asarray(trajectory["actions"], dtype=np.float32),
        index=pd.DatetimeIndex(trajectory["dates"]),
        columns=[str(value) for value in trajectory["tickers"]],
    )
    selected = frame.reindex(dates)
    if bool(selected.isna().all(axis=1).any()):
        raise ValueError("Teacher actions do not cover every requested evaluation date.")
    return selected.fillna(0.0)


def teacher_optimality_diagnostics(
    bundle: dict[str, Any],
    dates: tuple[str, str],
    *,
    risk_scale: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    teachers = _raw_consensus_teachers()
    selected_dates = pd.DatetimeIndex(bundle["dates"])
    selected_dates = selected_dates[
        (selected_dates >= pd.Timestamp(dates[0]))
        & (selected_dates <= pd.Timestamp(dates[1]))
    ]
    metrics = {
        lambda_value: factor_policy_series(
            _teacher_weights(trajectory, selected_dates), bundle
        )
        for lambda_value, trajectory in teachers.items()
    }
    rows = []
    ordered_lambdas = sorted(metrics)
    for low_lambda, high_lambda in zip(ordered_lambdas[:-1], ordered_lambdas[1:]):
        low = metrics[low_lambda]
        high = metrics[high_lambda]
        return_gap = low["expected_return"] - high["expected_return"]
        risk_gap = low["variance"] - high["variance"]
        lower_bound = float(risk_scale) * low_lambda * risk_gap
        upper_bound = float(risk_scale) * high_lambda * risk_gap
        tolerance = 1e-5
        for date in selected_dates:
            rows.append(
                {
                    "date": date,
                    "lambda_low": low_lambda,
                    "lambda_high": high_lambda,
                    "return_gap": float(return_gap.loc[date]),
                    "variance_gap": float(risk_gap.loc[date]),
                    "theory_lower_bound": float(lower_bound.loc[date]),
                    "theory_upper_bound": float(upper_bound.loc[date]),
                    "risk_ordered": bool(risk_gap.loc[date] >= -tolerance),
                    "utility_inequality_holds": bool(
                        return_gap.loc[date] >= lower_bound.loc[date] - tolerance
                        and return_gap.loc[date] <= upper_bound.loc[date] + tolerance
                    ),
                }
            )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(["lambda_low", "lambda_high"], as_index=False)
        .agg(
            observations=("date", "size"),
            mean_return_gap=("return_gap", "mean"),
            mean_variance_gap=("variance_gap", "mean"),
            risk_order_fraction=("risk_ordered", "mean"),
            utility_inequality_fraction=("utility_inequality_holds", "mean"),
        )
        .sort_values("lambda_low")
    )
    return detail, summary


def statewise_model_diagnostics(
    evaluation: dict[str, Any],
    bundle: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows = []
    for seed, results in evaluation["results_by_seed"].items():
        ordered = sorted(results, key=lambda item: float(item["lambda_value"]))
        series = {
            float(result["lambda_value"]): factor_policy_series(
                result["weights"], bundle
            )
            for result in ordered
        }
        weights = {
            float(result["lambda_value"]): result["weights"] for result in ordered
        }
        lambdas = sorted(series)
        for low_lambda, high_lambda in zip(lambdas[:-1], lambdas[1:]):
            low = series[low_lambda]
            high = series[high_lambda]
            action_l1 = np.abs(
                weights[low_lambda].to_numpy(dtype=np.float64)
                - weights[high_lambda].to_numpy(dtype=np.float64)
            ).sum(axis=1)
            log_width = np.log(high_lambda) - np.log(low_lambda)
            for position, date in enumerate(low.index):
                rows.append(
                    {
                        "seed": int(seed),
                        "date": date,
                        "lambda_low": low_lambda,
                        "lambda_high": high_lambda,
                        "action_l1": float(action_l1[position]),
                        "return_gap": float(
                            low.iloc[position]["expected_return"]
                            - high.iloc[position]["expected_return"]
                        ),
                        "variance_gap": float(
                            low.iloc[position]["variance"]
                            - high.iloc[position]["variance"]
                        ),
                        "volatility_gap": float(
                            low.iloc[position]["volatility"]
                            - high.iloc[position]["volatility"]
                        ),
                        "concentration_gap": float(
                            low.iloc[position]["concentration"]
                            - high.iloc[position]["concentration"]
                        ),
                        "risk_slope_per_log_lambda": float(
                            (high.iloc[position]["volatility"] - low.iloc[position]["volatility"])
                            / log_width
                        ),
                        "return_slope_per_log_lambda": float(
                            (high.iloc[position]["expected_return"] - low.iloc[position]["expected_return"])
                            / log_width
                        ),
                    }
                )
    detail = pd.DataFrame(rows)
    summary = (
        detail.groupby(["seed", "lambda_low", "lambda_high"], as_index=False)
        .agg(
            observations=("date", "size"),
            mean_action_l1=("action_l1", "mean"),
            mean_return_gap=("return_gap", "mean"),
            mean_variance_gap=("variance_gap", "mean"),
            mean_volatility_gap=("volatility_gap", "mean"),
            mean_concentration_gap=("concentration_gap", "mean"),
            risk_order_fraction=("volatility_gap", lambda values: float((values >= 0.0).mean())),
            return_order_fraction=("return_gap", lambda values: float((values >= 0.0).mean())),
        )
        .sort_values(["seed", "lambda_low"])
    )
    return detail, summary


def teacher_student_transfer(
    evaluation: dict[str, Any],
    bundle: dict[str, Any],
    training_lambdas: list[float] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    teachers = _raw_consensus_teachers()
    trained = None if training_lambdas is None else np.asarray(training_lambdas, dtype=float)
    rows = []
    endpoint_rows = []
    margin_rows = []
    low_lambda = min(teachers)
    high_lambda = max(teachers)
    for seed, results in evaluation["results_by_seed"].items():
        result_lookup = {float(item["lambda_value"]): item for item in results}
        for lambda_value, result in sorted(result_lookup.items()):
            dates = pd.DatetimeIndex(result["weights"].index)
            teacher = _teacher_weights(teachers[lambda_value], dates)
            teacher = teacher.reindex(columns=[str(value) for value in result["weights"].columns])
            model = result["weights"].copy()
            model.columns = [str(value) for value in model.columns]
            teacher_metrics = factor_policy_series(teacher, bundle)
            model_metrics = factor_policy_series(model, bundle)
            rows.append(
                {
                    "seed": int(seed),
                    "lambda_value": lambda_value,
                    "seen_during_training": bool(
                        trained is None or np.isclose(lambda_value, trained).any()
                    ),
                    "action_l1": float(
                        np.abs(model.to_numpy() - teacher.to_numpy()).sum(axis=1).mean()
                    ),
                    "expected_return_error": float(
                        np.abs(
                            model_metrics["expected_return"]
                            - teacher_metrics["expected_return"]
                        ).mean()
                    ),
                    "volatility_error": float(
                        np.abs(
                            model_metrics["volatility"]
                            - teacher_metrics["volatility"]
                        ).mean()
                    ),
                }
            )

        low_model = result_lookup[low_lambda]["weights"].copy()
        high_model = result_lookup[high_lambda]["weights"].copy()
        low_model.columns = [str(value) for value in low_model.columns]
        high_model.columns = [str(value) for value in high_model.columns]
        dates = pd.DatetimeIndex(low_model.index)
        low_teacher = _teacher_weights(teachers[low_lambda], dates).reindex(
            columns=low_model.columns
        )
        high_teacher = _teacher_weights(teachers[high_lambda], dates).reindex(
            columns=low_model.columns
        )
        model_l1 = float(
            np.abs(low_model.to_numpy() - high_model.to_numpy()).sum(axis=1).mean()
        )
        teacher_l1 = float(
            np.abs(low_teacher.to_numpy() - high_teacher.to_numpy()).sum(axis=1).mean()
        )
        low_model_metrics = factor_policy_series(low_model, bundle)
        high_model_metrics = factor_policy_series(high_model, bundle)
        low_teacher_metrics = factor_policy_series(low_teacher, bundle)
        high_teacher_metrics = factor_policy_series(high_teacher, bundle)
        teacher_risk_gap = (
            low_teacher_metrics["volatility"] - high_teacher_metrics["volatility"]
        )
        model_risk_gap = (
            low_model_metrics["volatility"] - high_model_metrics["volatility"]
        )
        endpoint_rows.append(
            {
                "seed": int(seed),
                "teacher_action_l1": teacher_l1,
                "model_action_l1": model_l1,
                "action_transfer_ratio": model_l1 / max(teacher_l1, 1e-8),
                "teacher_volatility_gap": float(teacher_risk_gap.mean()),
                "model_volatility_gap": float(model_risk_gap.mean()),
                "risk_transfer_ratio": float(model_risk_gap.mean())
                / max(float(teacher_risk_gap.mean()), 1e-8),
            }
        )

        _, _, idio, beta, factor_variance = _aligned_factor_inputs(low_model, bundle)
        lipschitz = np.sqrt(
            np.clip(
                np.max(idio, axis=1)
                + factor_variance * np.square(beta).sum(axis=1),
                0.0,
                None,
            )
        )
        low_error = np.abs(low_model.to_numpy() - low_teacher.to_numpy()).sum(axis=1)
        high_error = np.abs(high_model.to_numpy() - high_teacher.to_numpy()).sum(axis=1)
        sufficient_bound = lipschitz * (low_error + high_error)
        for position, date in enumerate(dates):
            margin_rows.append(
                {
                    "seed": int(seed),
                    "date": date,
                    "teacher_volatility_gap": float(teacher_risk_gap.iloc[position]),
                    "model_volatility_gap": float(model_risk_gap.iloc[position]),
                    "total_endpoint_imitation_error": float(
                        low_error[position] + high_error[position]
                    ),
                    "lipschitz_error_bound": float(sufficient_bound[position]),
                    "sufficient_margin_certified": bool(
                        teacher_risk_gap.iloc[position] > sufficient_bound[position]
                    ),
                    "model_risk_ordered": bool(model_risk_gap.iloc[position] >= 0.0),
                }
            )
    return pd.DataFrame(rows), pd.DataFrame(endpoint_rows), pd.DataFrame(margin_rows)


def endpoint_policy_decomposition(
    evaluation: dict[str, Any],
    bundle: dict[str, Any],
) -> pd.DataFrame:
    rows = []
    for seed, results in evaluation["results_by_seed"].items():
        ordered = sorted(results, key=lambda item: float(item["lambda_value"]))
        low = factor_policy_series(ordered[0]["weights"], bundle)
        high = factor_policy_series(ordered[-1]["weights"], bundle)
        for metric in low.columns:
            difference = high[metric] - low[metric]
            rows.append(
                {
                    "seed": int(seed),
                    "metric": metric,
                    "high_minus_low_mean": float(difference.mean()),
                    "high_minus_low_median": float(difference.median()),
                    "high_less_than_low_fraction": float((difference < 0.0).mean()),
                }
            )
    return pd.DataFrame(rows)


def run_spec(
    spec: dict[str, Any],
    *,
    seeds: list[int],
    stage: str,
    dates: tuple[str, str],
    rtg_targets: list[float],
    force: bool = False,
    output_root: str | Path | None = None,
) -> dict[str, Any]:
    output_root = Path(output_root) if output_root is not None else V19_OUTPUT_DIR
    config = deepcopy(spec["config"])
    config["study"]["seeds"] = [int(seed) for seed in seeds]
    config["study"]["output_dir"] = str(output_root)
    config["study"]["resume_checkpoints"] = (
        True if spec["group"] == "reference" else not bool(force)
    )
    fingerprint = _fingerprint(config, spec["model_type"])
    output_dir = output_root / spec["id"] / stage
    evidence_path = output_dir / "evidence.json"
    if not force:
        cached = _load_cached(evidence_path, fingerprint)
        if cached is not None:
            print(f"Skipping completed {stage} result for {spec['id']}.")
            return cached

    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"\nRunning {stage} / {spec['id']}: {spec['question']}")
    study = run_masked_full_universe_study(
        config,
        spec["id"],
        spec["model_type"],
    )
    history_summary = full_universe_history_summary(study)
    history_summary.to_csv(output_dir / "training_summary_by_seed.csv", index=False)
    row: dict[str, Any] = {
        "study": spec["id"],
        "stage": stage,
        "group": spec["group"],
        "question": spec["question"],
        "model_type": spec["model_type"],
        "seed_count": len(seeds),
        "seeds": ",".join(str(seed) for seed in seeds),
        "config_fingerprint": fingerprint,
        "condition_on_rtg": bool(config["model"].get("condition_on_rtg", True)),
        "rtg_label_ablation": config["trajectories"].get(
            "rtg_label_ablation", "none"
        ),
        "lambda_label_ablation": config["trajectories"].get(
            "lambda_label_ablation", "none"
        ),
        "lambda_conditioning": config["model"].get(
            "lambda_conditioning", "n/a"
        ),
        "ordering_regularizer": bool(
            config["train"]["lambda_control"].get("enabled", False)
        ),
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
        row.update(evidence)
        ex_ante.to_csv(output_dir / "ex_ante_by_seed.csv", index=False)
        ex_ante_summary.to_csv(output_dir / "ex_ante_summary.csv", index=False)

        sleeve_metrics, sleeve_policy, sleeve_endpoints = (
            v14.portfolio_sleeve_diagnostics(
                evaluation,
                study["bundle"],
                fixed_cash_weight=v18.V18_FIXED_CASH_WEIGHT,
            )
        )
        sleeve_metrics.to_csv(output_dir / "sleeve_metrics.csv", index=False)
        sleeve_policy.to_csv(output_dir / "sleeve_policy.csv", index=False)
        sleeve_endpoints.to_csv(output_dir / "sleeve_endpoints.csv", index=False)

        statewise, statewise_summary = statewise_model_diagnostics(
            evaluation, study["bundle"]
        )
        statewise.to_csv(output_dir / "statewise_lambda_diagnostics.csv", index=False)
        statewise_summary.to_csv(
            output_dir / "statewise_lambda_summary.csv", index=False
        )
        row["statewise_risk_order_fraction"] = float(
            statewise_summary["risk_order_fraction"].mean()
        )
        row["statewise_return_order_fraction"] = float(
            statewise_summary["return_order_fraction"].mean()
        )

        decomposition = endpoint_policy_decomposition(evaluation, study["bundle"])
        decomposition.to_csv(
            output_dir / "endpoint_policy_decomposition.csv", index=False
        )
        for metric in [
            "expected_return",
            "volatility",
            "idiosyncratic_variance",
            "systematic_variance",
            "beta_exposure",
            "asset_volatility_exposure",
            "concentration",
            "effective_assets",
        ]:
            selected = decomposition[decomposition["metric"] == metric]
            if not selected.empty:
                row[f"policy_{metric}_high_minus_low"] = float(
                    selected["high_minus_low_mean"].mean()
                )

        labels_are_real = str(
            config["trajectories"].get("lambda_label_ablation", "none")
        ).lower() in {"", "none", "real", "objective"}
        dates_supported_by_teacher = pd.Timestamp(dates[1]) <= pd.Timestamp(
            V19_VALIDATION_DATES[1]
        )
        if (
            labels_are_real
            and dates_supported_by_teacher
            and spec["group"] != "replication"
            and not bool(spec.get("skip_legacy_teacher_transfer", False))
        ):
            training_lambdas = config["trajectories"].get("training_lambda_values")
            tracking, endpoint_transfer, margin = teacher_student_transfer(
                evaluation,
                study["bundle"],
                training_lambdas=training_lambdas,
            )
            tracking.to_csv(
                output_dir / "teacher_student_tracking.csv", index=False
            )
            endpoint_transfer.to_csv(
                output_dir / "teacher_student_endpoint_transfer.csv", index=False
            )
            margin.to_csv(
                output_dir / "monotonicity_margin_diagnostics.csv", index=False
            )
            row["action_transfer_ratio"] = float(
                endpoint_transfer["action_transfer_ratio"].mean()
            )
            row["risk_transfer_ratio"] = float(
                endpoint_transfer["risk_transfer_ratio"].mean()
            )
            row["margin_model_order_fraction"] = float(
                margin["model_risk_ordered"].mean()
            )
            row["sufficient_margin_certified_fraction"] = float(
                margin["sufficient_margin_certified"].mean()
            )
            seen = tracking[tracking["seen_during_training"]]
            unseen = tracking[~tracking["seen_during_training"]]
            if not seen.empty:
                row["seen_lambda_action_error"] = float(seen["action_l1"].mean())
            if not unseen.empty:
                row["heldout_lambda_action_error"] = float(
                    unseen["action_l1"].mean()
                )
                row["heldout_to_seen_action_error_ratio"] = float(
                    unseen["action_l1"].mean()
                    / max(float(seen["action_l1"].mean()), 1e-8)
                )

        if bool(spec.get("teacher_theory", spec["group"] == "reference")) and dates_supported_by_teacher:
            theory_detail, theory_summary = teacher_optimality_diagnostics(
                study["bundle"],
                dates,
                risk_scale=float(
                    config["trajectories"].get("factor_utility_risk_scale", 1.0)
                ),
            )
            theory_detail.to_csv(
                output_dir / "teacher_theory_diagnostics.csv", index=False
            )
            theory_summary.to_csv(
                output_dir / "teacher_theory_summary.csv", index=False
            )
            row["teacher_risk_order_fraction"] = float(
                theory_summary["risk_order_fraction"].mean()
            )
            row["teacher_utility_inequality_fraction"] = float(
                theory_summary["utility_inequality_fraction"].mean()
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

        if "test" in stage or "holdout" in stage:
            bootstrap = paired_endpoint_block_bootstrap(
                evaluation,
                resamples=1000,
                block_length=21,
                seed=20260919,
            )
            bootstrap.to_csv(
                output_dir / "paired_endpoint_bootstrap.csv", index=False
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
    output_root: str | Path | None = None,
) -> pd.DataFrame:
    output_root = Path(output_root) if output_root is not None else V19_OUTPUT_DIR
    rows = [
        run_spec(
            spec,
            seeds=seeds,
            stage=stage,
            dates=dates,
            rtg_targets=rtg_targets,
            force=force,
            output_root=output_root,
        )
        for spec in specs
    ]
    frame = pd.DataFrame(rows)
    master_path = output_root / f"{stage}_evidence.csv"
    prior = pd.read_csv(master_path) if master_path.exists() else pd.DataFrame()
    combined = pd.concat([prior, frame], ignore_index=True)
    combined = combined.drop_duplicates(
        ["study", "stage", "config_fingerprint"], keep="last"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    combined.to_csv(master_path, index=False)
    return frame


def load_evidence(
    stage: str,
    *,
    latest_only: bool = True,
    output_root: str | Path | None = None,
) -> pd.DataFrame:
    output_root = Path(output_root) if output_root is not None else V19_OUTPUT_DIR
    path = output_root / f"{stage}_evidence.csv"
    frame = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if latest_only and not frame.empty and "study" in frame.columns:
        frame = frame.drop_duplicates("study", keep="last").reset_index(drop=True)
    return frame


def positive_control_gate(evidence: pd.DataFrame) -> tuple[bool, pd.DataFrame]:
    study_id = "1D_real_labels_no_control_budget"
    indexed = evidence.drop_duplicates("study", keep="last").set_index("study")
    if study_id not in indexed.index:
        return False, pd.DataFrame(
            [
                {
                    "check": "positive_control_exists",
                    "actual": 0.0,
                    "operator": "==",
                    "threshold": 1.0,
                    "passed": False,
                }
            ]
        )
    row = indexed.loc[study_id]

    def number(column: str) -> float:
        return float(pd.to_numeric(row.get(column, np.nan), errors="coerce"))

    checks = [
        ("endpoint_action_l1", number("endpoint_action_l1"), ">=", 0.40),
        ("ex_ante_volatility_delta", number("ex_ante_volatility_delta"), "<=", -0.012),
        ("realized_volatility_delta", number("volatility_delta"), "<=", -0.002),
        (
            "pointwise_expected_risk_order",
            number("pointwise_ex_ante_risk_order_fraction"),
            ">=",
            0.85,
        ),
        ("statewise_risk_order", number("statewise_risk_order_fraction"), ">=", 0.85),
    ]
    rows = []
    for check, actual, operator, threshold in checks:
        passed = bool(
            np.isfinite(actual)
            and ((actual >= threshold) if operator == ">=" else (actual <= threshold))
        )
        rows.append(
            {
                "check": check,
                "actual": actual,
                "operator": operator,
                "threshold": threshold,
                "passed": passed,
            }
        )
    table = pd.DataFrame(rows)
    return bool(table["passed"].all()), table


def frontier_gate(
    evidence: pd.DataFrame,
    study_id: str,
    *,
    require_interpolation: bool = False,
) -> tuple[bool, pd.DataFrame]:
    indexed = evidence.drop_duplicates("study", keep="last").set_index("study")
    if study_id not in indexed.index:
        return False, pd.DataFrame(
            [
                {
                    "check": "evidence_exists",
                    "actual": 0.0,
                    "operator": "==",
                    "threshold": 1.0,
                    "passed": False,
                }
            ]
        )
    row = indexed.loc[study_id]

    def number(column: str) -> float:
        return float(pd.to_numeric(row.get(column, np.nan), errors="coerce"))

    checks = [
        ("endpoint_action_l1", number("endpoint_action_l1"), ">=", 0.35),
        ("ex_ante_volatility_delta", number("ex_ante_volatility_delta"), "<=", -0.010),
        ("realized_volatility_delta", number("volatility_delta"), "<=", -0.001),
        ("statewise_risk_order", number("statewise_risk_order_fraction"), ">=", 0.80),
    ]
    if require_interpolation:
        checks.append(
            (
                "heldout_to_seen_action_error_ratio",
                number("heldout_to_seen_action_error_ratio"),
                "<=",
                1.75,
            )
        )
    rows = []
    for check, actual, operator, threshold in checks:
        passed = bool(
            np.isfinite(actual)
            and ((actual >= threshold) if operator == ">=" else (actual <= threshold))
        )
        rows.append(
            {
                "check": check,
                "actual": actual,
                "operator": operator,
                "threshold": threshold,
                "passed": passed,
            }
        )
    table = pd.DataFrame(rows)
    return bool(table["passed"].all()), table


def frozen_v18_frontier() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    result_dir = V18_OUTPUT_DIR / V18_MAIN_ID / "locked_test_2022_2024"
    summary = pd.read_csv(result_dir / "lambda_metrics_summary.csv")
    policy = pd.read_csv(result_dir / "lambda_policy_summary.csv")
    bootstrap = pd.read_csv(result_dir / "paired_endpoint_bootstrap.csv")
    summary = summary.query("family == 'lambda_dt'").sort_values("lambda_value")
    policy = policy.query("family == 'lambda_dt'").sort_values("lambda_value")
    return summary, policy, bootstrap


def frozen_rtg_targets() -> list[float]:
    path = (
        V18_OUTPUT_DIR
        / V18_MAIN_ID
        / "confirmation_validation_2021"
        / "lambda_rtg_surface_metrics.csv"
    )
    frame = pd.read_csv(path)
    return sorted(float(value) for value in frame["target_rtg"].unique())


def load_v18_evidence(stage: str, study_id: str | None = None) -> pd.DataFrame:
    path = V18_OUTPUT_DIR / f"{stage}_evidence.csv"
    frame = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if study_id is not None and not frame.empty:
        frame = frame[frame["study"] == study_id].copy()
    return frame


def frozen_v18_endpoint_table() -> pd.DataFrame:
    summary, policy, _ = frozen_v18_frontier()
    merged = summary.merge(
        policy,
        on=["model_name", "family", "lambda_value"],
        how="left",
    )
    endpoints = merged[
        np.isclose(merged["lambda_value"], merged["lambda_value"].min())
        | np.isclose(merged["lambda_value"], merged["lambda_value"].max())
    ].copy()
    return endpoints[
        [
            "lambda_value",
            "annualized_return_mean",
            "annualized_volatility_mean",
            "downside_deviation_mean",
            "max_drawdown_mean",
            "avg_effective_assets_mean",
            "avg_turnover_mean",
        ]
    ]


def mechanism_contrasts(
    screen_evidence: pd.DataFrame,
    reference_evidence: pd.DataFrame,
    no_rtg_evidence: pd.DataFrame | None = None,
    interpolation_evidence: pd.DataFrame | None = None,
) -> pd.DataFrame:
    frames = [frame for frame in [screen_evidence, reference_evidence] if not frame.empty]
    if no_rtg_evidence is not None and not no_rtg_evidence.empty:
        frames.append(no_rtg_evidence)
    if interpolation_evidence is not None and not interpolation_evidence.empty:
        frames.append(interpolation_evidence)
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates("study", keep="last").set_index("study")

    def value(study: str, column: str) -> float:
        if study not in combined.index or column not in combined.columns:
            return np.nan
        return float(pd.to_numeric(combined.loc[study, column], errors="coerce"))

    shuffle_ids = [
        study for study in combined.index if study.startswith("1E_shuffled_labels_no_control_")
    ]

    def shuffle_mean(column: str) -> float:
        values = [value(study, column) for study in shuffle_ids]
        finite = [item for item in values if np.isfinite(item)]
        return float(np.mean(finite)) if finite else np.nan

    real = "1D_real_labels_no_control_budget"
    rows = []

    def add(
        question: str,
        metric: str,
        treatment: float,
        control: float,
    ) -> None:
        rows.append(
            {
                "question": question,
                "metric": metric,
                "treatment": treatment,
                "control": control,
                "difference": treatment - control,
            }
        )

    for metric in [
        "endpoint_action_l1",
        "ex_ante_volatility_delta",
        "pointwise_ex_ante_risk_order_fraction",
        "statewise_risk_order_fraction",
    ]:
        add(
            "Meaningful lambda labels versus shuffled-label null",
            metric,
            value(real, metric),
            shuffle_mean(metric),
        )
    for metric in ["ex_ante_volatility_delta", "statewise_risk_order_fraction"]:
        add(
            "Real labels versus reversed labels",
            metric,
            value(real, metric),
            value("1G_reversed_labels_no_control", metric),
        )
    for metric in ["endpoint_action_l1", "statewise_risk_order_fraction"]:
        add(
            "Real labels versus constant labels",
            metric,
            value(real, metric),
            value("1C_constant_labels_no_control", metric),
        )
    for control_id in [
        "1B_shuffled_labels_with_control",
        "1C_constant_labels_with_control",
    ]:
        for metric in ["endpoint_action_l1", "ex_ante_volatility_delta"]:
            add(
                "Ordering behavior manufactured by an auxiliary regularizer",
                f"{control_id}:{metric}",
                value(control_id, metric),
                shuffle_mean(metric) if "shuffled" in control_id else value(
                    "1C_constant_labels_no_control", metric
                ),
            )
    for control_id in ["1A_shuffled_rtg", "1A_constant_rtg"]:
        for metric in [
            "surface_rtg_action_l1_mean",
            "surface_rtg_return_effect",
            "ex_ante_volatility_delta",
        ]:
            add(
                "RTG information intervention",
                f"{control_id}:{metric}",
                value(real, metric),
                value(control_id, metric),
            )
    for metric in ["ex_ante_volatility_delta", "statewise_risk_order_fraction"]:
        add(
            "Token/FiLM versus RTG-lambda concatenation",
            metric,
            value(real, metric),
            value("1F_rtg_lambda_concatenation", metric),
        )
    add(
        "Standard DT versus state-only behavior cloning",
        "rtg_endpoint_action_l1",
        value("0A_standard_dt_with_rtg", "rtg_endpoint_action_l1"),
        value("1A_state_only_behavior_cloning", "rtg_endpoint_action_l1"),
    )
    add(
        "Exact V18 RTG versus no-RTG lambda-DT",
        "surface_rtg_action_l1_mean",
        value(V18_MAIN_ID, "surface_rtg_action_l1_mean"),
        value(V18_NO_RTG_ID, "surface_rtg_action_l1_mean"),
    )
    add(
        "Unseen-lambda interpolation penalty",
        "heldout_to_seen_action_error_ratio",
        value("2A_heldout_lambda_interpolation", "heldout_to_seen_action_error_ratio"),
        1.0,
    )
    return pd.DataFrame(rows)


def mechanism_scorecard(
    screen_evidence: pd.DataFrame,
    reference_evidence: pd.DataFrame,
    no_rtg_evidence: pd.DataFrame | None = None,
    interpolation_evidence: pd.DataFrame | None = None,
    rolling_evidence: pd.DataFrame | None = None,
) -> pd.DataFrame:
    frames = [frame for frame in [screen_evidence, reference_evidence] if not frame.empty]
    for frame in [no_rtg_evidence, interpolation_evidence, rolling_evidence]:
        if frame is not None and not frame.empty:
            frames.append(frame)
    indexed = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("study", keep="last")
        .set_index("study")
    )

    def value(study: str, column: str) -> float:
        if study not in indexed.index or column not in indexed.columns:
            return np.nan
        return float(pd.to_numeric(indexed.loc[study, column], errors="coerce"))

    shuffle_ids = [
        study for study in indexed.index if study.startswith("1E_shuffled_labels_no_control_")
    ]
    shuffle_order = np.asarray(
        [value(study, "pointwise_ex_ante_risk_order_fraction") for study in shuffle_ids],
        dtype=float,
    )
    shuffle_order = shuffle_order[np.isfinite(shuffle_order)]
    real_order = value(
        "1D_real_labels_no_control_budget", "pointwise_ex_ante_risk_order_fraction"
    )
    reverse_risk = value(
        "1G_reversed_labels_no_control", "ex_ante_volatility_delta"
    )
    real_action = value("1D_real_labels_no_control_budget", "endpoint_action_l1")
    constant_action = value("1C_constant_labels_no_control", "endpoint_action_l1")
    concat_risk = value(
        "1F_rtg_lambda_concatenation", "ex_ante_volatility_delta"
    )
    rtg_action = value(V18_MAIN_ID, "surface_rtg_action_l1_mean")
    no_rtg_action = value(V18_NO_RTG_ID, "surface_rtg_action_l1_mean")
    interpolation_ratio = value(
        "2A_heldout_lambda_interpolation", "heldout_to_seen_action_error_ratio"
    )
    interpolation_order = value(
        "2A_heldout_lambda_interpolation", "statewise_risk_order_fraction"
    )
    rolling_risk = value(
        "3A_rolling_2019_validation_2020_2021_test", "volatility_delta"
    )
    rows = [
        {
            "claim": "Meaningful labels beat every shuffled-label null",
            "evidence": real_order - (float(shuffle_order.max()) if shuffle_order.size else np.nan),
            "criterion": "real pointwise order exceeds max shuffled order by >= 0.10",
            "passed": bool(
                shuffle_order.size
                and np.isfinite(real_order)
                and real_order >= float(shuffle_order.max()) + 0.10
            ),
        },
        {
            "claim": "Reversing labels reverses expected-risk direction",
            "evidence": reverse_risk,
            "criterion": "reversed high-minus-low expected volatility > 0",
            "passed": bool(np.isfinite(reverse_risk) and reverse_risk > 0.0),
        },
        {
            "claim": "Constant labels remove most lambda action separation",
            "evidence": constant_action / max(real_action, 1e-8),
            "criterion": "constant/real endpoint action L1 <= 0.35",
            "passed": bool(
                np.isfinite(constant_action)
                and np.isfinite(real_action)
                and constant_action <= 0.35 * real_action
            ),
        },
        {
            "claim": "Lambda control is robust to the conditioning interface",
            "evidence": concat_risk,
            "criterion": "concatenation expected-volatility delta <= -0.01",
            "passed": bool(np.isfinite(concat_risk) and concat_risk <= -0.01),
        },
        {
            "claim": "RTG causes a nontrivial policy response",
            "evidence": rtg_action,
            "criterion": "real RTG endpoint action L1 >= 0.02 and exceeds no-RTG",
            "passed": bool(
                np.isfinite(rtg_action)
                and np.isfinite(no_rtg_action)
                and rtg_action >= 0.02
                and rtg_action > no_rtg_action + 0.01
            ),
        },
        {
            "claim": "The frontier interpolates to unseen lambda values",
            "evidence": interpolation_ratio,
            "criterion": "held-out/seen action error <= 1.50 and statewise order >= 0.85",
            "passed": bool(
                np.isfinite(interpolation_ratio)
                and interpolation_ratio <= 1.50
                and interpolation_order >= 0.85
            ),
        },
        {
            "claim": "Risk direction replicates in the earlier chronological fold",
            "evidence": rolling_risk,
            "criterion": "earlier-fold high-minus-low volatility < 0",
            "passed": bool(np.isfinite(rolling_risk) and rolling_risk < 0.0),
        },
    ]
    return pd.DataFrame(rows)


def _study_label(study_id: str) -> str:
    labels = {
        "1D_real_labels_no_control_budget": "real labels",
        "1G_reversed_labels_no_control": "reversed",
        "1C_constant_labels_no_control": "constant",
        "1B_shuffled_labels_with_control": "shuffle + regularizer",
        "1C_constant_labels_with_control": "constant + regularizer",
        "1F_rtg_lambda_concatenation": "RTG/lambda concat",
        "1A_shuffled_rtg": "shuffled RTG",
        "1A_constant_rtg": "constant RTG",
        "0A_standard_dt_with_rtg": "standard DT",
        "1A_state_only_behavior_cloning": "state-only BC",
        "2A_heldout_lambda_interpolation": "held-out lambda",
    }
    if study_id.startswith("1E_shuffled_labels_no_control_"):
        return study_id.replace("1E_shuffled_labels_no_control_", "shuffle ")
    return labels.get(study_id, study_id)


def plot_causal_evidence(evidence: pd.DataFrame) -> plt.Figure:
    lambda_rows = evidence[evidence["model_type"] == "lambda"].copy()
    columns = [
        ("endpoint_action_l1", "Endpoint action L1"),
        ("ex_ante_volatility_delta", "High-low expected volatility"),
        ("volatility_delta", "High-low realized volatility"),
        ("pointwise_ex_ante_risk_order_fraction", "Pointwise risk-order fraction"),
    ]
    figure, axes = plt.subplots(2, 2, figsize=(16, 10))
    labels = [_study_label(study) for study in lambda_rows["study"]]
    colors = [
        "#176b87" if study == "1D_real_labels_no_control_budget" else "#c56a2d"
        for study in lambda_rows["study"]
    ]
    for axis, (column, title) in zip(axes.flat, columns):
        values = pd.to_numeric(lambda_rows.get(column), errors="coerce")
        axis.barh(labels, values, color=colors, alpha=0.88)
        axis.axvline(0.0, color="black", linewidth=0.8)
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.2)
    figure.suptitle("V19 causal mechanism screens", y=1.01, fontsize=14)
    figure.tight_layout()
    V19_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(V19_OUTPUT_DIR / "causal_mechanism_evidence.png", dpi=180, bbox_inches="tight")
    return figure


def plot_interpolation_evidence(stage: str) -> plt.Figure:
    study_id = "2A_heldout_lambda_interpolation"
    output_dir = V19_OUTPUT_DIR / study_id / stage
    metrics = pd.read_csv(output_dir / "lambda_metrics_summary.csv").query(
        "family == 'lambda_dt'"
    )
    tracking = pd.read_csv(output_dir / "teacher_student_tracking.csv")
    tracking_summary = (
        tracking.groupby(["lambda_value", "seen_during_training"], as_index=False)
        .agg(action_l1=("action_l1", "mean"), volatility_error=("volatility_error", "mean"))
        .sort_values("lambda_value")
    )
    figure, axes = plt.subplots(1, 3, figsize=(17, 4.5))
    seen = metrics[metrics["lambda_value"].isin(V19_TRAINED_LAMBDAS)]
    unseen = metrics[metrics["lambda_value"].isin(V19_HELD_OUT_LAMBDAS)]
    axes[0].plot(
        metrics["annualized_volatility_mean"],
        metrics["annualized_return_mean"],
        color="#176b87",
        alpha=0.55,
    )
    axes[0].scatter(
        seen["annualized_volatility_mean"],
        seen["annualized_return_mean"],
        label="trained lambda",
        color="#176b87",
    )
    axes[0].scatter(
        unseen["annualized_volatility_mean"],
        unseen["annualized_return_mean"],
        label="held-out lambda",
        color="#d97706",
        marker="D",
    )
    axes[0].set(title="Risk-return interpolation", xlabel="Volatility", ylabel="Return")
    axes[0].legend()
    axes[1].plot(
        metrics["lambda_value"], metrics["annualized_volatility_mean"], marker="o"
    )
    axes[1].scatter(
        unseen["lambda_value"], unseen["annualized_volatility_mean"], color="#d97706", marker="D"
    )
    axes[1].set_xscale("log")
    axes[1].set(title="Volatility at unseen lambda", xlabel="lambda", ylabel="Volatility")
    for marker, group in tracking_summary.groupby("seen_during_training"):
        axes[2].scatter(
            group["lambda_value"],
            group["action_l1"],
            marker="o" if marker else "D",
            label="trained" if marker else "held out",
        )
    axes[2].set_xscale("log")
    axes[2].set(title="Teacher action-tracking error", xlabel="lambda", ylabel="Mean L1 error")
    axes[2].legend()
    for axis in axes:
        axis.grid(alpha=0.22)
    figure.tight_layout()
    figure.savefig(V19_OUTPUT_DIR / f"{stage}_interpolation.png", dpi=180, bbox_inches="tight")
    return figure


def plot_theory_transfer(stage: str = "reference_validation_2021") -> plt.Figure:
    output_dir = V19_OUTPUT_DIR / V18_MAIN_ID / stage
    theory = pd.read_csv(output_dir / "teacher_theory_summary.csv")
    transfer = pd.read_csv(output_dir / "teacher_student_endpoint_transfer.csv")
    statewise = pd.read_csv(output_dir / "statewise_lambda_summary.csv")
    margin = pd.read_csv(output_dir / "monotonicity_margin_diagnostics.csv")
    figure, axes = plt.subplots(1, 4, figsize=(21, 4.5))
    pair_labels = [f"{low:g}-{high:g}" for low, high in zip(theory["lambda_low"], theory["lambda_high"])]
    axes[0].plot(pair_labels, theory["risk_order_fraction"], marker="o", label="teacher")
    model_order = statewise.groupby(["lambda_low", "lambda_high"])["risk_order_fraction"].mean()
    axes[0].plot(pair_labels, model_order.to_numpy(), marker="s", label="student")
    axes[0].set(title="Statewise monotonicity", ylabel="Ordered fraction")
    axes[0].tick_params(axis="x", rotation=45)
    axes[0].legend()
    axes[1].bar(
        transfer["seed"].astype(str), transfer["action_transfer_ratio"], color="#176b87"
    )
    axes[1].set(title="Teacher action separation transferred", xlabel="Seed", ylabel="Transfer ratio")
    axes[2].bar(
        transfer["seed"].astype(str), transfer["risk_transfer_ratio"], color="#c56a2d"
    )
    axes[2].set(title="Teacher risk gap transferred", xlabel="Seed", ylabel="Transfer ratio")
    axes[3].scatter(
        margin["teacher_volatility_gap"],
        margin["model_volatility_gap"],
        s=8,
        alpha=0.20,
    )
    axes[3].axhline(0.0, color="black", linewidth=0.8)
    axes[3].axvline(0.0, color="black", linewidth=0.8)
    axes[3].set(title="Teacher versus student risk margins", xlabel="Teacher gap", ylabel="Student gap")
    for axis in axes:
        axis.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(V19_OUTPUT_DIR / "theory_transfer_diagnostics.png", dpi=180, bbox_inches="tight")
    return figure


def plot_frozen_v18_frontier() -> plt.Figure:
    metrics, _, _ = frozen_v18_frontier()
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    panels = [
        ("annualized_return_mean", "Return"),
        ("annualized_volatility_mean", "Volatility"),
        ("max_drawdown_mean", "Maximum drawdown"),
    ]
    for axis, (column, title) in zip(axes, panels):
        axis.plot(metrics["lambda_value"], metrics[column], marker="o", color="#176b87")
        axis.set_xscale("log")
        axis.set(title=f"{title} vs lambda", xlabel="lambda", ylabel=title)
        axis.grid(alpha=0.22)
    figure.suptitle("Frozen V18 model-held-out frontier (2022-2024)", y=1.03)
    figure.tight_layout()
    V19_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(V19_OUTPUT_DIR / "frozen_v18_frontier.png", dpi=180, bbox_inches="tight")
    return figure


__all__ = [
    "V19_OUTPUT_DIR",
    "V19_SCREEN_SEED",
    "V19_CONFIRMATION_SEEDS",
    "V19_VALIDATION_DATES",
    "V19_TEST_DATES",
    "V19_TRAINED_LAMBDAS",
    "V19_HELD_OUT_LAMBDAS",
    "reference_spec",
    "exact_no_rtg_spec",
    "screen_specs",
    "interpolation_spec",
    "rolling_replication_spec",
    "specification_table",
    "link_v18_checkpoints",
    "run_spec",
    "run_suite",
    "load_evidence",
    "positive_control_gate",
    "frontier_gate",
    "frozen_v18_frontier",
    "frozen_rtg_targets",
    "load_v18_evidence",
    "frozen_v18_endpoint_table",
    "mechanism_contrasts",
    "mechanism_scorecard",
    "plot_causal_evidence",
    "plot_interpolation_evidence",
    "plot_theory_transfer",
    "plot_frozen_v18_frontier",
]

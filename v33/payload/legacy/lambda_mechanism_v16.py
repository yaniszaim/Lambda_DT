from __future__ import annotations

from copy import deepcopy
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
import frontier_recovery_v13 as v13
import frontier_transfer_v15 as v15
from frontier_recovery import paired_endpoint_block_bootstrap
from masked_full_universe import (
    aggregate_table,
    backtest_masked_lambda_grid,
    backtest_masked_model,
    compact_masked_study_in_place,
    full_universe_history_summary,
    lambda_monotonicity,
    prepare_masked_full_universe_data,
    results_to_tables,
    run_masked_full_universe_study,
    yearly_metrics_table,
)
from metrics import compute_performance_metrics, compute_policy_diagnostics


V16_SCHEMA_VERSION = 1
V16_LAMBDAS = list(v15.V15_LAMBDAS)
V16_SCREEN_SEED = 42
V16_CONFIRMATION_SEEDS = [42, 84, 126]
V16_SHUFFLE_SEEDS = [90210, 31415, 27182]
V16_SCREEN_DATES = tuple(v15.V15_SCREEN_DATES)
V16_CONFIRMATION_DATES = tuple(v15.V15_CONFIRMATION_DATES)
V16_RESEARCH_HOLDOUT_DATES = tuple(v15.V15_TEST_DATES)
V16_OUTPUT_DIR = Path("data/outputs/lambda_mechanism_v16")
V16_CONFIRMATION_IDS = [
    "0A_standard_dt_with_rtg",
    "1A_no_rtg_behavior_cloning",
    "1D_real_labels_no_control",
    "2A_endpoint_full",
    "2E_fixed_cash_endpoint_full",
]
V16_CONFIRMATION_CONTROL_IDS = [
    "0B_flexible_real_plus_control",
    "0C_flexible_no_rtg",
    "1B_shuffled_labels_with_control",
    "1C_constant_labels_control_only",
    "1F_rtg_lambda_concatenation",
    "1G_reversed_labels_no_control",
    "1E_shuffled_labels_no_control_1",
    "1E_shuffled_labels_no_control_2",
    "1E_shuffled_labels_no_control_3",
    "2B_endpoint_no_pairs",
    "2C_endpoint_no_direct_utility",
    "2D_endpoint_imitation_only",
    "2F_endpoint_full_no_rtg",
]


def _annual_rtg_boundaries() -> list[str]:
    return [f"{year}-12-31" for year in range(2012, 2019)]


def _clean_imitation_loss() -> dict[str, Any]:
    return {
        "surrogate": 0.05,
        "active_share": 0.55,
        "distribution": 0.25,
        "entropy": 0.0,
        "label_smoothing": 0.0,
        "huber_beta": 0.01,
        "cash_weight": {
            "enabled": True,
            "index": -1,
            "weight": 0.35,
            "huber_beta": 0.03,
            "positive_target_weight": 1.0,
        },
        "portfolio_objective": {"enabled": False},
        "ex_ante_objective": {
            "enabled": False,
            "lambda_scale": v13.V13_RISK_SCALE,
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


def _direct_utility_loss() -> dict[str, Any]:
    loss = _clean_imitation_loss()
    loss["ex_ante_objective"].update(
        {
            "enabled": True,
            "utility_regret_weight": 0.40,
            "utility_tracking_weight": 0.10,
            "direct_utility_weight": 0.15,
            "return_tracking_weight": 0.10,
            "risk_tracking_weight": 0.20,
        }
    )
    return loss


def _ordering_control(enabled: bool) -> dict[str, Any]:
    control = v13._v13_control(enabled=enabled)
    control.update(
        {
            "every_batches": 1,
            "scale_sparse_updates": False,
            "weight": 0.08,
            "risk_reduction_fraction": 0.05,
            "min_action_l1": 0.06,
            "min_cash_increase": 0.03,
            "return_order_weight": 0.25,
            "separation_weight": 0.10,
            "cash_order_weight": 0.35,
        }
    )
    return control


def _paired_supervision(enabled: bool) -> dict[str, Any]:
    pair = v15._v15_pair_supervision(enabled=enabled)
    pair["weight"] = 0.60
    pair["action_delta_weight"] = 1.00
    pair["cash_gap_weight"] = 0.75
    return pair


def make_v16_base_config(
    run_name: str = "v16_base",
    *,
    seeds: list[int] | None = None,
    target_rtg: float = 0.10,
) -> dict[str, Any]:
    """One matched, bounded training budget for every causal comparison."""
    config = v15.make_v15_config(run_name, seeds=seeds or [V16_SCREEN_SEED])
    # Keep the V15 data/teacher signature so the validated action cache is reused.
    # RTG is relabeled annually after loading because it does not affect teacher actions.
    config["trajectories"]["rtg_resegment_end_dates"] = _annual_rtg_boundaries()
    config["model"].update(
        {
            "condition_on_rtg": True,
            "condition_on_previous_action": False,
            "lambda_conditioning": "token_film",
            "zero_init_lambda_conditioning": True,
            "hidden_size": 128,
            "n_layer": 2,
            "n_head": 4,
            "context_length": 20,
            "dropout": 0.05,
        }
    )
    config["dataset"]["sample_stride"] = 4
    config["train"].update(
        {
            "epochs": 24,
            "max_train_batches": 40,
            "batch_size": 16,
            "validation_batch_size": 32,
            "validation_every_epochs": 4,
            "validation_max_batches": 32,
            "learning_rate": 1.5e-4,
            "weight_decay": 5e-4,
            "state_noise_std": 0.0005,
            "prev_action_dropout_probability": 0.0,
            "rtg_dropout_probability": 0.0,
            "loss_weights": _clean_imitation_loss(),
            "paired_lambda_supervision": _paired_supervision(False),
            "lambda_control": _ordering_control(False),
            "loss_curriculum": {"enabled": False},
            "checkpoint_selection": {
                "enabled": True,
                "terms": {
                    "active_share_loss": 0.20,
                    "distribution_loss": 0.10,
                    "cash_tracking_loss": 0.10,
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
                "max_train_batches": 12,
            },
            "lr_scheduler": {
                "type": "reduce_on_plateau",
                "factor": 0.5,
                "patience": 3,
                "min_lr": 2e-6,
            },
            # Fixed updates make all causal comparisons use the same budget.
            "early_stopping": {"enabled": False},
            "on_the_fly_test": {"enabled": False, "include_epoch_zero": False},
            "progress_every_epochs": 4,
        }
    )
    config["backtest"].update(
        {
            "lambda_values": list(V16_LAMBDAS),
            "target_rtg_mode": "wealth_multiple",
            "target_wealth_multiple": 1.0 + float(target_rtg),
            "target_wealth_multiple_by_lambda": {},
            "batch_lambda_grid": True,
            "evaluation_start_date": V16_SCREEN_DATES[0],
            "evaluation_end_date": V16_SCREEN_DATES[1],
        }
    )
    config["study"].update(
        {
            "seeds": list(seeds or [V16_SCREEN_SEED]),
            "output_dir": str(V16_OUTPUT_DIR),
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
    run_name: str,
    *,
    condition_on_rtg: bool,
) -> dict[str, Any]:
    config = deepcopy(base_config)
    config["study"]["run_name"] = str(run_name)
    config["model"]["condition_on_rtg"] = bool(condition_on_rtg)
    config["train"]["lambda_control"] = _ordering_control(False)
    config["train"]["paired_lambda_supervision"] = _paired_supervision(False)
    return config


def make_lambda_config(
    base_config: dict[str, Any],
    run_name: str,
    *,
    conditioning: str = "token_film",
    condition_on_rtg: bool = True,
    label_ablation: str = "none",
    label_seed: int = 90210,
    ordering_control: bool = False,
    paired_supervision: bool = False,
    direct_utility: bool = False,
    fixed_cash_weight: float | None = None,
) -> dict[str, Any]:
    config = deepcopy(base_config)
    config["study"].update({"run_name": str(run_name), "seeds": [V16_SCREEN_SEED]})
    config["model"].update(
        {
            "lambda_conditioning": str(conditioning),
            "condition_on_rtg": bool(condition_on_rtg),
        }
    )
    config["trajectories"].update(
        {
            "lambda_label_ablation": str(label_ablation),
            "lambda_label_ablation_seed": int(label_seed),
        }
    )
    if label_ablation.lower() not in {"none", "real", "objective", ""}:
        paired_supervision = False
    config["train"]["paired_lambda_supervision"] = _paired_supervision(paired_supervision)
    config["train"]["lambda_control"] = _ordering_control(ordering_control)
    config["train"]["loss_weights"] = (
        _direct_utility_loss() if direct_utility else _clean_imitation_loss()
    )
    terms = config["train"]["checkpoint_selection"]["terms"]
    terms["lambda_control_penalty"] = 0.05 if ordering_control else 0.0
    if paired_supervision:
        terms.update(
            {
                "lambda_paired_endpoint_active_share": 0.10,
                "lambda_paired_delta_active_share": 0.20,
                "lambda_paired_cash_endpoint_error": 0.05,
                "lambda_paired_cash_gap_error": 0.10,
                "lambda_paired_risk_gap_error": 0.05,
            }
        )
    if direct_utility:
        terms.update({"ex_ante_utility_regret": 0.10, "ex_ante_risk_tracking": 0.05})
    if fixed_cash_weight is not None:
        config["trajectories"]["fixed_cash_weight_relabel"] = float(fixed_cash_weight)
        config["model"]["fixed_cash_weight"] = float(fixed_cash_weight)
        config["train"]["loss_weights"]["cash_weight"]["enabled"] = False
        terms["cash_tracking_loss"] = 0.0
        for key in [
            "lambda_paired_cash_endpoint_error",
            "lambda_paired_cash_gap_error",
        ]:
            terms[key] = 0.0
        pair = config["train"]["paired_lambda_supervision"]
        pair["cash_endpoint_weight"] = 0.0
        pair["cash_gap_weight"] = 0.0
    return config


def make_screen_specs(
    base_config: dict[str, Any],
) -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = [
        {
            "id": "0A_standard_dt_with_rtg",
            "group": "rtg",
            "model_type": "standard",
            "question": "Does a standard DT use RTG, and does changing requested RTG alter its policy?",
            "config": make_standard_config(
                base_config, "0A_standard_dt_with_rtg", condition_on_rtg=True
            ),
        },
        {
            "id": "1A_no_rtg_behavior_cloning",
            "group": "rtg",
            "model_type": "standard",
            "question": "Does RTG add information beyond state-only behavior cloning?",
            "config": make_standard_config(
                base_config, "1A_no_rtg_behavior_cloning", condition_on_rtg=False
            ),
        },
        {
            "id": "0B_flexible_real_plus_control",
            "group": "rtg",
            "model_type": "lambda",
            "question": "Can a flexible lambda-DT learn ordered labels with a weak ordering regularizer?",
            "config": make_lambda_config(
                base_config,
                "0B_flexible_real_plus_control",
                ordering_control=True,
            ),
        },
        {
            "id": "0C_flexible_no_rtg",
            "group": "rtg",
            "model_type": "lambda",
            "question": "Does lambda control survive when RTG is removed from the same lambda-DT?",
            "config": make_lambda_config(
                base_config,
                "0C_flexible_no_rtg",
                condition_on_rtg=False,
                ordering_control=True,
            ),
        },
        {
            "id": "1B_shuffled_labels_with_control",
            "group": "causal",
            "model_type": "lambda",
            "question": "How much lambda behavior is created by the regularizer when labels are meaningless?",
            "config": make_lambda_config(
                base_config,
                "1B_shuffled_labels_with_control",
                label_ablation="shuffle",
                ordering_control=True,
            ),
        },
        {
            "id": "1C_constant_labels_control_only",
            "group": "causal",
            "model_type": "lambda",
            "question": "Can the regularizer manufacture a frontier when every teacher has one lambda label?",
            "config": make_lambda_config(
                base_config,
                "1C_constant_labels_control_only",
                label_ablation="constant",
                ordering_control=True,
            ),
        },
        {
            "id": "1D_real_labels_no_control",
            "group": "causal",
            "model_type": "lambda",
            "question": "Do economically meaningful teacher labels create control without auxiliary lambda losses?",
            "config": make_lambda_config(base_config, "1D_real_labels_no_control"),
        },
        {
            "id": "1F_rtg_lambda_concatenation",
            "group": "causal",
            "model_type": "lambda",
            "question": "Is the lambda effect robust to concatenating lambda with RTG instead of token/FiLM conditioning?",
            "config": make_lambda_config(
                base_config,
                "1F_rtg_lambda_concatenation",
                conditioning="return_concat",
                ordering_control=True,
            ),
        },
        {
            "id": "1G_reversed_labels_no_control",
            "group": "causal",
            "model_type": "lambda",
            "question": "Does reversing labels reverse the learned direction, as a causal label test predicts?",
            "config": make_lambda_config(
                base_config,
                "1G_reversed_labels_no_control",
                label_ablation="reverse",
            ),
        },
        {
            "id": "2A_endpoint_full",
            "group": "architecture",
            "model_type": "lambda",
            "question": "Does the endpoint-mixture model transfer the teacher frontier with RTG retained?",
            "config": make_lambda_config(
                base_config,
                "2A_endpoint_full",
                conditioning="monotone_mixture",
                paired_supervision=True,
                direct_utility=True,
            ),
        },
        {
            "id": "2B_endpoint_no_pairs",
            "group": "architecture",
            "model_type": "lambda",
            "question": "How much endpoint behavior remains without paired teacher supervision?",
            "config": make_lambda_config(
                base_config,
                "2B_endpoint_no_pairs",
                conditioning="monotone_mixture",
                direct_utility=True,
            ),
        },
        {
            "id": "2C_endpoint_no_direct_utility",
            "group": "architecture",
            "model_type": "lambda",
            "question": "How much endpoint behavior remains without the direct portfolio-utility objective?",
            "config": make_lambda_config(
                base_config,
                "2C_endpoint_no_direct_utility",
                conditioning="monotone_mixture",
                paired_supervision=True,
            ),
        },
        {
            "id": "2D_endpoint_imitation_only",
            "group": "architecture",
            "model_type": "lambda",
            "question": "Does endpoint architecture plus meaningful labels work with imitation loss alone?",
            "config": make_lambda_config(
                base_config,
                "2D_endpoint_imitation_only",
                conditioning="monotone_mixture",
            ),
        },
        {
            "id": "2E_fixed_cash_endpoint_full",
            "group": "architecture",
            "model_type": "lambda",
            "question": "Does lambda still control the risky sleeve when cash is fixed at 5 percent?",
            "config": make_lambda_config(
                base_config,
                "2E_fixed_cash_endpoint_full",
                conditioning="monotone_mixture",
                paired_supervision=True,
                direct_utility=True,
                fixed_cash_weight=0.05,
            ),
        },
        {
            "id": "2F_endpoint_full_no_rtg",
            "group": "architecture",
            "model_type": "lambda",
            "question": "Does RTG add information inside the otherwise identical endpoint model?",
            "config": make_lambda_config(
                base_config,
                "2F_endpoint_full_no_rtg",
                conditioning="monotone_mixture",
                condition_on_rtg=False,
                paired_supervision=True,
                direct_utility=True,
            ),
        },
    ]
    for index, shuffle_seed in enumerate(V16_SHUFFLE_SEEDS, start=1):
        specs.append(
            {
                "id": f"1E_shuffled_labels_no_control_{index}",
                "group": "causal",
                "model_type": "lambda",
                "question": "Does an arbitrary lambda permutation produce a frontier without a regularizer?",
                "config": make_lambda_config(
                    base_config,
                    f"1E_shuffled_labels_no_control_{index}",
                    label_ablation="shuffle",
                    label_seed=shuffle_seed,
                ),
            }
        )
    return specs


def specification_table(specs: Iterable[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for spec in specs:
        config = spec["config"]
        rows.append(
            {
                "study": spec["id"],
                "group": spec["group"],
                "model": spec["model_type"],
                "rtg": bool(config["model"].get("condition_on_rtg", True)),
                "lambda_interface": config["model"].get("lambda_conditioning", "n/a"),
                "labels": config["trajectories"].get("lambda_label_ablation", "none"),
                "ordering_loss": bool(config["train"]["lambda_control"].get("enabled", False)),
                "paired_loss": bool(config["train"]["paired_lambda_supervision"].get("enabled", False)),
                "direct_utility": bool(config["train"]["loss_weights"]["ex_ante_objective"].get("enabled", False)),
                "fixed_cash": config["model"].get("fixed_cash_weight"),
                "max_updates": int(config["train"]["epochs"] * config["train"]["max_train_batches"]),
                "question": spec["question"],
            }
        )
    return pd.DataFrame(rows)


def protocol_table() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"partition": "teacher generation", "dates": "2012-01-01 to 2018-12-31", "role": "offline actions and annual RTGs"},
            {"partition": "gradient training", "dates": "2012-01-01 to 2017-12-31", "role": "optimizer updates only"},
            {"partition": "validation", "dates": "2018-01-01 to 2018-12-31", "role": "checkpoint selection only"},
            {"partition": "development screen", "dates": "2019-01-02 to 2019-12-31", "role": "one-seed causal comparisons"},
            {"partition": "confirmation", "dates": "2020-01-02 to 2021-12-30", "role": "three-seed predeclared confirmation"},
            {"partition": "not opened in V16", "dates": "2022-01-03 to 2024-12-31", "role": "retrospective holdout already inspected by earlier studies"},
            {"partition": "future publication holdout", "dates": "2025 onward", "role": "must be frozen before final claims"},
        ]
    )


def calibrate_rtg_targets(
    prepared: dict[str, Any],
    quantiles: tuple[float, ...] = (0.10, 0.30, 0.50, 0.70, 0.90),
) -> tuple[pd.DataFrame, list[float]]:
    values = np.concatenate(
        [np.asarray(trajectory["returns_to_go"], dtype=np.float64) for trajectory in prepared["trajectories"]]
    )
    values = values[np.isfinite(values)]
    targets = np.quantile(values, np.asarray(quantiles, dtype=float))
    targets = np.unique(np.round(np.clip(targets, -0.25, 0.75), 4)).tolist()
    table = pd.DataFrame(
        {
            "quantile": list(quantiles),
            "raw_rtg": np.quantile(values, np.asarray(quantiles, dtype=float)),
        }
    )
    return table, [float(value) for value in targets]


def rtg_teacher_signal_diagnostics(
    prepared: dict[str, Any],
    *,
    stride: int = 5,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    bundle = prepared["train_bundle"]
    trajectories = prepared["trajectories"]
    lambdas = np.asarray(
        [float(np.nanmedian(trajectory["lambdas"])) for trajectory in trajectories],
        dtype=float,
    )
    rows = []
    for time_index in range(0, len(bundle["dates"]), max(1, int(stride))):
        rtg = np.asarray(
            [float(trajectory["returns_to_go"][time_index]) for trajectory in trajectories]
        )
        actions = np.stack(
            [np.asarray(trajectory["actions"][time_index], dtype=float) for trajectory in trajectories]
        )
        cash = actions[:, -1]
        concentration = np.square(actions).sum(axis=1)
        expected = np.asarray(bundle["ex_ante_expected_returns"][time_index], dtype=float)
        idio = np.asarray(bundle["ex_ante_idiosyncratic_variance"][time_index], dtype=float)
        beta = np.asarray(bundle["ex_ante_factor_beta"][time_index], dtype=float)
        factor_variance = float(bundle["ex_ante_factor_variance"][time_index])
        expected_return = actions @ expected
        ex_ante_risk = np.sum(np.square(actions) * idio[None, :], axis=1)
        ex_ante_risk += factor_variance * np.square(actions @ beta)
        frame = pd.DataFrame(
            {
                "lambda": lambdas,
                "rtg": rtg,
                "cash": cash,
                "concentration": concentration,
                "expected_return": expected_return,
                "ex_ante_risk": ex_ante_risk,
            }
        )
        rows.append(
            {
                "date": pd.Timestamp(bundle["dates"][time_index]),
                "rtg_lambda_spearman": frame["rtg"].corr(frame["lambda"], method="spearman"),
                "rtg_cash_spearman": frame["rtg"].corr(frame["cash"], method="spearman"),
                "rtg_expected_return_spearman": frame["rtg"].corr(frame["expected_return"], method="spearman"),
                "rtg_ex_ante_risk_spearman": frame["rtg"].corr(frame["ex_ante_risk"], method="spearman"),
                "rtg_concentration_spearman": frame["rtg"].corr(frame["concentration"], method="spearman"),
            }
        )
    by_date = pd.DataFrame(rows)
    summary = (
        by_date.drop(columns="date")
        .agg(["mean", "median", "std"])
        .T.reset_index()
        .rename(columns={"index": "diagnostic"})
    )
    return by_date, summary


def _config_fingerprint(config: dict[str, Any], model_type: str) -> str:
    payload = deepcopy(config)
    source_hashes = {}
    for source in [Path(__file__), Path("masked_full_universe.py")]:
        if source.exists():
            source_hashes[str(source)] = hashlib.sha256(source.read_bytes()).hexdigest()
    encoded = json.dumps(
        {
            "schema": V16_SCHEMA_VERSION,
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


def _target_config(config: dict[str, Any], target_rtg: float) -> dict[str, Any]:
    selected = deepcopy(config)
    selected["backtest"]["target_rtg_mode"] = "wealth_multiple"
    selected["backtest"]["target_wealth_multiple"] = 1.0 + float(target_rtg)
    selected["backtest"]["target_wealth_multiple_by_lambda"] = {}
    return selected


def evaluate_standard_rtg_grid(
    study: dict[str, Any],
    config: dict[str, Any],
    dates: tuple[str, str],
    rtg_targets: list[float],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[int, list[dict[str, Any]]]]:
    metric_rows = []
    policy_rows = []
    response_rows = []
    results_by_seed: dict[int, list[dict[str, Any]]] = {}
    for seed, run in study["seed_runs"].items():
        seed_results = []
        for target in rtg_targets:
            result = backtest_masked_model(
                model=run["model"],
                bundle=study["bundle"],
                normalizer=run["dataset"].normalizer,
                config=_target_config(config, target),
                start_date=dates[0],
                end_date=dates[1],
                device=torch.device(run["device"]),
                model_name=f"standard_dt_rtg_{target:+.4f}",
                family="standard_dt",
                lambda_value=None,
            )
            result["target_rtg"] = float(target)
            seed_results.append(result)
            metric_rows.append(
                {
                    "seed": int(seed),
                    "target_rtg": float(target),
                    **compute_performance_metrics(result["daily_returns"]),
                }
            )
            policy_rows.append(
                {
                    "seed": int(seed),
                    "target_rtg": float(target),
                    **compute_policy_diagnostics(result["weights"]),
                }
            )
        ordered = sorted(seed_results, key=lambda item: item["target_rtg"])
        low, high = ordered[0], ordered[-1]
        seed_metrics = pd.DataFrame([row for row in metric_rows if row["seed"] == int(seed)])
        seed_policy = pd.DataFrame([row for row in policy_rows if row["seed"] == int(seed)])
        response_rows.append(
            {
                "seed": int(seed),
                "rtg_endpoint_action_l1": float(
                    np.abs(low["weights"].to_numpy() - high["weights"].to_numpy())
                    .sum(axis=1).mean()
                ),
                "rtg_return_delta": float(
                    seed_metrics.iloc[-1]["annualized_return"]
                    - seed_metrics.iloc[0]["annualized_return"]
                ),
                "rtg_volatility_delta": float(
                    seed_metrics.iloc[-1]["annualized_volatility"]
                    - seed_metrics.iloc[0]["annualized_volatility"]
                ),
                "rtg_return_spearman": float(
                    seed_metrics["target_rtg"].corr(seed_metrics["annualized_return"], method="spearman")
                ),
                "rtg_volatility_spearman": float(
                    seed_metrics["target_rtg"].corr(seed_metrics["annualized_volatility"], method="spearman")
                ),
                "rtg_effective_assets_spearman": float(
                    seed_policy["target_rtg"].corr(seed_policy["avg_effective_assets"], method="spearman")
                ),
            }
        )
        results_by_seed[int(seed)] = seed_results
    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(policy_rows),
        pd.DataFrame(response_rows),
        results_by_seed,
    )


def evaluate_lambda_grid(
    study: dict[str, Any],
    config: dict[str, Any],
    dates: tuple[str, str],
    period_name: str,
) -> dict[str, Any]:
    metric_rows = []
    policy_rows = []
    yearly_rows = []
    results_by_seed = {}
    for seed, run in study["seed_runs"].items():
        results = backtest_masked_lambda_grid(
            model=run["model"],
            bundle=study["bundle"],
            normalizer=run["dataset"].normalizer,
            config=config,
            start_date=dates[0],
            end_date=dates[1],
            device=torch.device(run["device"]),
            lambda_values=list(V16_LAMBDAS),
            family="lambda_dt",
            model_name_prefix="lambda_dt",
        )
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
    return {
        "period_name": period_name,
        "start_date": dates[0],
        "end_date": dates[1],
        "all_metrics": all_metrics,
        "all_policy_diagnostics": all_policy,
        "yearly_metrics": yearly,
        "summary_metrics": summary_metrics,
        "summary_policy_diagnostics": summary_policy,
        "lambda_monotonicity": lambda_monotonicity(summary_metrics, summary_policy),
        "results_by_seed": results_by_seed,
    }


def evaluate_lambda_rtg_interaction(
    study: dict[str, Any],
    config: dict[str, Any],
    dates: tuple[str, str],
    rtg_targets: list[float],
    lambda_values: tuple[float, ...] = (0.05, 20.0),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected_targets = [rtg_targets[0], rtg_targets[len(rtg_targets) // 2], rtg_targets[-1]]
    metric_rows = []
    action_rows = []
    for seed, run in study["seed_runs"].items():
        results: dict[tuple[float, float], dict[str, Any]] = {}
        for target in selected_targets:
            for lambda_value in lambda_values:
                result = backtest_masked_model(
                    model=run["model"],
                    bundle=study["bundle"],
                    normalizer=run["dataset"].normalizer,
                    config=_target_config(config, target),
                    start_date=dates[0],
                    end_date=dates[1],
                    device=torch.device(run["device"]),
                    model_name=f"lambda_{lambda_value:g}_rtg_{target:+.4f}",
                    family="lambda_dt",
                    lambda_value=float(lambda_value),
                )
                results[(float(target), float(lambda_value))] = result
                metric_rows.append(
                    {
                        "seed": int(seed),
                        "target_rtg": float(target),
                        "lambda_value": float(lambda_value),
                        **compute_performance_metrics(result["daily_returns"]),
                    }
                )
        for target in selected_targets:
            low = results[(float(target), float(lambda_values[0]))]["weights"].to_numpy()
            high = results[(float(target), float(lambda_values[-1]))]["weights"].to_numpy()
            action_rows.append(
                {
                    "seed": int(seed),
                    "axis": "lambda",
                    "held_constant": float(target),
                    "endpoint_action_l1": float(np.abs(low - high).sum(axis=1).mean()),
                }
            )
        for lambda_value in lambda_values:
            low = results[(float(selected_targets[0]), float(lambda_value))]["weights"].to_numpy()
            high = results[(float(selected_targets[-1]), float(lambda_value))]["weights"].to_numpy()
            action_rows.append(
                {
                    "seed": int(seed),
                    "axis": "rtg",
                    "held_constant": float(lambda_value),
                    "endpoint_action_l1": float(np.abs(low - high).sum(axis=1).mean()),
                }
            )
    return pd.DataFrame(metric_rows), pd.DataFrame(action_rows)


def _history_row(study: dict[str, Any]) -> dict[str, Any]:
    history = full_universe_history_summary(study)
    numeric = history.mean(numeric_only=True)
    return {
        "epochs_run": float(numeric.get("epochs_run", np.nan)),
        "best_epoch": float(numeric.get("best_epoch", np.nan)),
        "best_val_selection_score": float(numeric.get("best_selection_score", np.nan)),
        "best_val_loss": float(numeric.get("best_val_loss", np.nan)),
        "final_val_loss": float(numeric.get("final_val_loss", np.nan)),
        "best_train_fixed_loss": float(numeric.get("best_train_fixed_loss", np.nan)),
        "final_train_fixed_loss": float(numeric.get("final_train_fixed_loss", np.nan)),
    }


def _save_lambda_evaluation(evaluation: dict[str, Any], output_dir: Path) -> None:
    evaluation["all_metrics"].to_csv(output_dir / "lambda_metrics.csv", index=False)
    evaluation["summary_metrics"].to_csv(output_dir / "lambda_metrics_summary.csv", index=False)
    evaluation["all_policy_diagnostics"].to_csv(output_dir / "lambda_policy.csv", index=False)
    evaluation["summary_policy_diagnostics"].to_csv(
        output_dir / "lambda_policy_summary.csv", index=False
    )
    evaluation["lambda_monotonicity"].to_csv(
        output_dir / "lambda_monotonicity.csv", index=False
    )


def _load_cached_evidence(path: Path, fingerprint: str) -> dict[str, Any] | None:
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
    stage: str,
    dates: tuple[str, str],
    seeds: list[int],
    rtg_targets: list[float],
    force: bool = False,
) -> dict[str, Any]:
    config = deepcopy(spec["config"])
    config["study"]["seeds"] = list(seeds)
    # Keep the training config identical across stages so confirmation reuses
    # the completed seed-42 checkpoint. The requested period is evaluated below.
    fingerprint = _config_fingerprint(config, spec["model_type"])
    config["study"]["resume_checkpoints"] = not bool(force)
    output_dir = V16_OUTPUT_DIR / spec["id"] / stage
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = output_dir / "evidence.json"
    if not force:
        cached = _load_cached_evidence(evidence_path, fingerprint)
        if cached is not None:
            print(f"Skipping completed {stage} result for {spec['id']}.")
            return cached

    print(f"\nRunning {stage} / {spec['id']}: {spec['question']}")
    study = run_masked_full_universe_study(config, spec["id"], spec["model_type"])
    history = _history_row(study)
    row: dict[str, Any] = {
        "study": spec["id"],
        "group": spec["group"],
        "stage": stage,
        "question": spec["question"],
        "model_type": spec["model_type"],
        "seed_count": len(seeds),
        "config_fingerprint": fingerprint,
        **history,
    }

    if spec["model_type"] == "standard":
        metrics, policy, response, _ = evaluate_standard_rtg_grid(
            study, config, dates, rtg_targets
        )
        metrics.to_csv(output_dir / "rtg_metrics.csv", index=False)
        policy.to_csv(output_dir / "rtg_policy.csv", index=False)
        response.to_csv(output_dir / "rtg_response.csv", index=False)
        for column in response.columns:
            if column != "seed":
                row[column] = float(response[column].mean())
        median_target = rtg_targets[len(rtg_targets) // 2]
        selected = metrics[np.isclose(metrics["target_rtg"], median_target)]
        for column in [
            "annualized_return",
            "annualized_volatility",
            "downside_deviation",
            "max_drawdown",
        ]:
            row[column] = float(selected[column].mean())
    else:
        evaluation = evaluate_lambda_grid(study, config, dates, stage)
        _save_lambda_evaluation(evaluation, output_dir)
        evidence, ex_ante, ex_ante_summary = v13.frontier_evidence(
            spec["id"], evaluation, study["bundle"]
        )
        ex_ante.to_csv(output_dir / "ex_ante_by_seed.csv", index=False)
        ex_ante_summary.to_csv(output_dir / "ex_ante_summary.csv", index=False)
        sleeve_metrics, sleeve_policy, sleeve_endpoints = v14.portfolio_sleeve_diagnostics(
            evaluation, study["bundle"], fixed_cash_weight=0.05
        )
        sleeve_metrics.to_csv(output_dir / "sleeve_metrics.csv", index=False)
        sleeve_policy.to_csv(output_dir / "sleeve_policy.csv", index=False)
        sleeve_endpoints.to_csv(output_dir / "sleeve_endpoints.csv", index=False)
        row.update(evidence)
        risky = sleeve_endpoints.query("sleeve == 'risky_sleeve_only'")
        if not risky.empty:
            row["risky_sleeve_action_l1"] = float(risky["endpoint_action_l1"].mean())
            row["risky_sleeve_volatility_delta"] = float(risky["volatility_delta"].mean())
        if spec["id"] in {
            "0B_flexible_real_plus_control",
            "0C_flexible_no_rtg",
            "2A_endpoint_full",
            "2E_fixed_cash_endpoint_full",
            "2F_endpoint_full_no_rtg",
        }:
            interaction_metrics, interaction_actions = evaluate_lambda_rtg_interaction(
                study, config, dates, rtg_targets
            )
            interaction_metrics.to_csv(output_dir / "lambda_rtg_metrics.csv", index=False)
            interaction_actions.to_csv(output_dir / "lambda_rtg_action_response.csv", index=False)
        if (
            str(stage).startswith("confirmation")
            and spec["id"] in V16_CONFIRMATION_IDS
        ):
            bootstrap = paired_endpoint_block_bootstrap(
                evaluation, resamples=500, block_length=21, seed=314159
            )
            bootstrap.to_csv(output_dir / "paired_endpoint_bootstrap.csv", index=False)
            v13.export_representative_weights(
                evaluation,
                output_dir / "portfolio_weights",
                lambdas=(min(V16_LAMBDAS), 1.0, max(V16_LAMBDAS)),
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
    stage: str = "screen_2019",
    dates: tuple[str, str] = V16_SCREEN_DATES,
    seeds: list[int] | None = None,
    rtg_targets: list[float],
    force: bool = False,
) -> pd.DataFrame:
    seeds = [V16_SCREEN_SEED] if seeds is None else list(seeds)
    rows = []
    master_path = V16_OUTPUT_DIR / f"{stage}_evidence.csv"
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
        new_rows = pd.DataFrame(rows)
        prior = pd.read_csv(master_path) if master_path.exists() else pd.DataFrame()
        combined = pd.concat([prior, new_rows], ignore_index=True)
        combined = combined.drop_duplicates(
            ["study", "stage", "config_fingerprint"], keep="last"
        )
        V16_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        combined.to_csv(master_path, index=False)
    return pd.DataFrame(rows)


def selected_specs(
    specs: Iterable[dict[str, Any]],
    ids: Iterable[str],
) -> list[dict[str, Any]]:
    lookup = {spec["id"]: spec for spec in specs}
    missing = [identifier for identifier in ids if identifier not in lookup]
    if missing:
        raise KeyError(f"Unknown V16 studies: {missing}")
    return [lookup[identifier] for identifier in ids]


def load_stage_evidence(stage: str) -> pd.DataFrame:
    path = V16_OUTPUT_DIR / f"{stage}_evidence.csv"
    if not path.exists():
        return pd.DataFrame()
    frame = pd.read_csv(path)
    subset = [column for column in ["study", "stage"] if column in frame.columns]
    return frame.drop_duplicates(subset, keep="last") if subset else frame


def mechanism_contrasts(evidence: pd.DataFrame) -> pd.DataFrame:
    if evidence.empty:
        return pd.DataFrame()
    indexed = evidence.drop_duplicates("study", keep="last").set_index("study")

    def mean_rows(prefix: str, column: str) -> float:
        selected = indexed.loc[indexed.index.str.startswith(prefix), column]
        return float(pd.to_numeric(selected, errors="coerce").mean())

    rows = []
    if {"0A_standard_dt_with_rtg", "1A_no_rtg_behavior_cloning"}.issubset(indexed.index):
        for metric in [
            "best_val_loss",
            "best_val_selection_score",
            "rtg_endpoint_action_l1",
            "annualized_return",
        ]:
            treatment = float(indexed.loc["0A_standard_dt_with_rtg", metric])
            control = float(indexed.loc["1A_no_rtg_behavior_cloning", metric])
            rows.append(
                {
                    "question": "RTG versus state-only behavior cloning",
                    "metric": metric,
                    "treatment": treatment,
                    "control": control,
                    "difference": treatment - control,
                }
            )
    if "1D_real_labels_no_control" in indexed.index:
        for metric in ["endpoint_action_l1", "volatility_delta", "ex_ante_volatility_delta"]:
            treatment = float(indexed.loc["1D_real_labels_no_control", metric])
            control = mean_rows("1E_shuffled_labels_no_control_", metric)
            rows.append(
                {
                    "question": "Meaningful lambda labels versus shuffled-label null",
                    "metric": metric,
                    "treatment": treatment,
                    "control": control,
                    "difference": treatment - control,
                }
            )
    if {"0B_flexible_real_plus_control", "0C_flexible_no_rtg"}.issubset(indexed.index):
        for metric in ["endpoint_action_l1", "volatility_delta", "return_delta"]:
            treatment = float(indexed.loc["0B_flexible_real_plus_control", metric])
            control = float(indexed.loc["0C_flexible_no_rtg", metric])
            rows.append(
                {
                    "question": "RTG contribution inside lambda-DT",
                    "metric": metric,
                    "treatment": treatment,
                    "control": control,
                    "difference": treatment - control,
                }
            )
    if {"2A_endpoint_full", "2D_endpoint_imitation_only"}.issubset(indexed.index):
        for metric in ["endpoint_action_l1", "volatility_delta", "risky_sleeve_action_l1"]:
            treatment = float(indexed.loc["2A_endpoint_full", metric])
            control = float(indexed.loc["2D_endpoint_imitation_only", metric])
            rows.append(
                {
                    "question": "Auxiliary objectives beyond endpoint architecture",
                    "metric": metric,
                    "treatment": treatment,
                    "control": control,
                    "difference": treatment - control,
                }
            )
    if {"2A_endpoint_full", "2F_endpoint_full_no_rtg"}.issubset(indexed.index):
        for metric in ["endpoint_action_l1", "volatility_delta", "return_delta"]:
            treatment = float(indexed.loc["2A_endpoint_full", metric])
            control = float(indexed.loc["2F_endpoint_full_no_rtg", metric])
            rows.append(
                {
                    "question": "RTG contribution inside endpoint lambda-DT",
                    "metric": metric,
                    "treatment": treatment,
                    "control": control,
                    "difference": treatment - control,
                }
            )
    return pd.DataFrame(rows)


def claim_scorecard(evidence: pd.DataFrame) -> pd.DataFrame:
    if evidence.empty:
        return pd.DataFrame()
    indexed = evidence.drop_duplicates("study", keep="last").set_index("study")
    shuffle = indexed[indexed.index.str.startswith("1E_shuffled_labels_no_control_")]

    def value(study: str, column: str, default: float = np.nan) -> float:
        if study not in indexed.index or column not in indexed.columns:
            return float(default)
        return float(indexed.loc[study, column])

    label_effect = value("1D_real_labels_no_control", "endpoint_action_l1")
    shuffle_effect = float(shuffle["endpoint_action_l1"].mean()) if not shuffle.empty else np.nan
    return pd.DataFrame(
        [
            {
                "claim": "Standard DT output responds to requested RTG",
                "passed": value("0A_standard_dt_with_rtg", "rtg_endpoint_action_l1", 0.0) >= 0.02,
                "evidence": value("0A_standard_dt_with_rtg", "rtg_endpoint_action_l1"),
            },
            {
                "claim": "RTG-off behavior cloning is invariant to the requested RTG",
                "passed": value("1A_no_rtg_behavior_cloning", "rtg_endpoint_action_l1", 1.0) <= 1e-5,
                "evidence": value("1A_no_rtg_behavior_cloning", "rtg_endpoint_action_l1"),
            },
            {
                "claim": "Meaningful labels produce more action separation than shuffled labels",
                "passed": bool(np.isfinite(label_effect) and np.isfinite(shuffle_effect) and label_effect > shuffle_effect),
                "evidence": label_effect - shuffle_effect,
            },
            {
                "claim": "Main endpoint lambda-DT lowers realized volatility at high lambda",
                "passed": value("2A_endpoint_full", "volatility_delta", 1.0) < 0.0,
                "evidence": value("2A_endpoint_full", "volatility_delta"),
            },
            {
                "claim": "Lambda changes the risky sleeve when cash is fixed",
                "passed": value("2E_fixed_cash_endpoint_full", "risky_sleeve_action_l1", 0.0) >= 0.05,
                "evidence": value("2E_fixed_cash_endpoint_full", "risky_sleeve_action_l1"),
            },
            {
                "claim": "A researcher-unseen 2025+ holdout has been evaluated",
                "passed": False,
                "evidence": np.nan,
            },
        ]
    )


def plot_rtg_comparison(stage: str = "screen_2019") -> plt.Figure:
    figure, axes = plt.subplots(1, 3, figsize=(16, 4.2))
    colors = {"0A_standard_dt_with_rtg": "#176b87", "1A_no_rtg_behavior_cloning": "#c2410c"}
    for study, label in [
        ("0A_standard_dt_with_rtg", "standard DT with RTG"),
        ("1A_no_rtg_behavior_cloning", "RTG-off behavior cloning"),
    ]:
        path = V16_OUTPUT_DIR / study / stage / "rtg_metrics.csv"
        policy_path = V16_OUTPUT_DIR / study / stage / "rtg_policy.csv"
        if not path.exists() or not policy_path.exists():
            continue
        metrics = pd.read_csv(path).groupby("target_rtg", as_index=False).mean(numeric_only=True)
        policy = pd.read_csv(policy_path).groupby("target_rtg", as_index=False).mean(numeric_only=True)
        axes[0].plot(metrics["target_rtg"], metrics["annualized_return"], marker="o", label=label, color=colors[study])
        axes[1].plot(metrics["target_rtg"], metrics["annualized_volatility"], marker="o", label=label, color=colors[study])
        axes[2].plot(policy["target_rtg"], policy["avg_effective_assets"], marker="o", label=label, color=colors[study])
    for axis, title, ylabel in zip(
        axes,
        ["Return response", "Risk response", "Portfolio response"],
        ["Annualized return", "Annualized volatility", "Effective assets"],
    ):
        axis.set(title=title, xlabel="Requested raw RTG", ylabel=ylabel)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
    figure.tight_layout()
    V16_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(V16_OUTPUT_DIR / f"{stage}_rtg_comparison.png", dpi=180, bbox_inches="tight")
    return figure


def plot_lambda_comparison(
    studies: tuple[str, ...] = (
        "1D_real_labels_no_control",
        "2A_endpoint_full",
        "2E_fixed_cash_endpoint_full",
    ),
    stage: str = "screen_2019",
) -> plt.Figure:
    figure, axes = plt.subplots(1, 4, figsize=(21, 4.2))
    panels = [
        ("annualized_return_mean", "Return vs lambda", "Annualized return"),
        ("annualized_volatility_mean", "Volatility vs lambda", "Annualized volatility"),
        ("max_drawdown_mean", "Drawdown vs lambda", "Max drawdown"),
        ("avg_effective_assets_mean", "Diversification vs lambda", "Effective assets"),
    ]
    for study in studies:
        metric_path = V16_OUTPUT_DIR / study / stage / "lambda_metrics_summary.csv"
        policy_path = V16_OUTPUT_DIR / study / stage / "lambda_policy_summary.csv"
        if not metric_path.exists() or not policy_path.exists():
            continue
        frame = pd.read_csv(metric_path).query("family == 'lambda_dt'")
        policy = pd.read_csv(policy_path).query("family == 'lambda_dt'")
        merged = frame.merge(policy, on=["model_name", "family", "lambda_value"], how="left")
        for axis, (column, _, _) in zip(axes, panels):
            axis.plot(merged["lambda_value"], merged[column], marker="o", label=study)
    for axis, (_, title, ylabel) in zip(axes, panels):
        axis.set_xscale("log")
        axis.set(title=title, xlabel="lambda", ylabel=ylabel)
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=7)
    figure.tight_layout()
    V16_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(V16_OUTPUT_DIR / f"{stage}_lambda_comparison.png", dpi=180, bbox_inches="tight")
    return figure


def plot_ablation_evidence(evidence: pd.DataFrame, stage: str = "screen_2019") -> plt.Figure:
    lambda_rows = evidence[evidence["model_type"] == "lambda"].copy()
    lambda_rows = lambda_rows.drop_duplicates("study", keep="last")
    figure, axes = plt.subplots(1, 3, figsize=(18, max(5, 0.38 * len(lambda_rows))))
    for axis, column, title in [
        (axes[0], "endpoint_action_l1", "Endpoint action separation"),
        (axes[1], "volatility_delta", "High-minus-low realized volatility"),
        (axes[2], "risky_sleeve_action_l1", "Risky-sleeve action separation"),
    ]:
        values = pd.to_numeric(lambda_rows.get(column), errors="coerce")
        axis.barh(lambda_rows["study"], values, color="#176b87")
        axis.axvline(0.0, color="black", linewidth=0.8)
        axis.set_title(title)
        axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    V16_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(V16_OUTPUT_DIR / f"{stage}_ablation_evidence.png", dpi=180, bbox_inches="tight")
    return figure


__all__ = [
    "V16_CONFIRMATION_DATES",
    "V16_CONFIRMATION_CONTROL_IDS",
    "V16_CONFIRMATION_IDS",
    "V16_CONFIRMATION_SEEDS",
    "V16_LAMBDAS",
    "V16_OUTPUT_DIR",
    "V16_RESEARCH_HOLDOUT_DATES",
    "V16_SCREEN_DATES",
    "calibrate_rtg_targets",
    "claim_scorecard",
    "load_stage_evidence",
    "make_screen_specs",
    "make_v16_base_config",
    "mechanism_contrasts",
    "plot_ablation_evidence",
    "plot_lambda_comparison",
    "plot_rtg_comparison",
    "prepare_masked_full_universe_data",
    "protocol_table",
    "rtg_teacher_signal_diagnostics",
    "run_suite",
    "selected_specs",
    "specification_table",
    "v13",
    "v15",
]

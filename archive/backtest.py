from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch

from dataset import Normalizer, normalize_array, transform_lambda_values
from strategies import run_reference_strategy


def select_target_rtg(trajectories: list[dict[str, Any]], quantile: float) -> float:
    initial_returns = np.asarray([trajectory["returns_to_go"][0] for trajectory in trajectories], dtype=float)
    return float(np.quantile(initial_returns, quantile))


def resolve_target_rtg(
    trajectories: list[dict[str, Any]],
    backtest_config: dict[str, Any],
) -> float:
    target_mode = backtest_config.get("target_rtg_mode", "quantile")

    if target_mode == "wealth_multiple":
        wealth_multiple = float(backtest_config["target_wealth_multiple"])
        if wealth_multiple <= 0.0:
            raise ValueError("target_wealth_multiple must be positive.")

        # Rewards in this demo are simple daily returns, so RTG is modeled as the
        # sum of future simple returns. A target of $1 -> $1.20 is therefore
        # approximated here by RTG = 0.20.
        return wealth_multiple - 1.0

    if target_mode == "quantile":
        return select_target_rtg(
            trajectories=trajectories,
            quantile=float(backtest_config["target_rtg_quantile"]),
        )

    raise ValueError(f"Unsupported target_rtg_mode: {target_mode}")


def _prepare_standard_dt_context_tensors(
    states_history: list[np.ndarray],
    actions_history: list[np.ndarray],
    rtg_history: list[float],
    context_length: int,
    normalizer: Normalizer,
    device: torch.device,
    action_dim: int,
) -> dict[str, torch.Tensor]:
    seq_len = min(len(states_history), context_length)
    start = len(states_history) - seq_len
    states = np.asarray(states_history[start:], dtype=np.float32)
    returns_to_go = np.asarray(rtg_history[start:], dtype=np.float32).reshape(-1, 1)
    timesteps = np.arange(start, start + seq_len, dtype=np.int64)

    action_inputs = []
    for global_index in range(start, start + seq_len):
        if global_index < len(actions_history):
            action_inputs.append(actions_history[global_index])
        else:
            action_inputs.append(np.zeros(action_dim, dtype=np.float32))
    action_inputs = np.asarray(action_inputs, dtype=np.float32)

    states = normalize_array(states, normalizer.state_mean, normalizer.state_std)
    returns_to_go = normalize_array(returns_to_go, normalizer.rtg_mean, normalizer.rtg_std)

    tensors: dict[str, np.ndarray] = {
        "states": states,
        "actions": action_inputs,
        "returns_to_go": returns_to_go,
        "timesteps": timesteps,
        "attention_mask": np.ones(seq_len, dtype=np.float32),
    }

    return {key: torch.tensor(value, device=device).unsqueeze(0) for key, value in tensors.items()}


def _prepare_lambda_dt_context_tensors(
    states_history: list[np.ndarray],
    actions_history: list[np.ndarray],
    rtg_history: list[float],
    context_length: int,
    normalizer: Normalizer,
    device: torch.device,
    lambda_value: float,
    action_dim: int,
) -> dict[str, torch.Tensor]:
    seq_len = min(len(states_history), context_length)
    start = len(states_history) - seq_len
    states = np.asarray(states_history[start:], dtype=np.float32)
    returns_to_go = np.asarray(rtg_history[start:], dtype=np.float32).reshape(-1, 1)
    timesteps = np.arange(start, start + seq_len, dtype=np.int64)

    prev_actions = []
    for global_index in range(start, start + seq_len):
        if global_index == 0 or global_index - 1 >= len(actions_history):
            prev_actions.append(np.zeros(action_dim, dtype=np.float32))
        else:
            prev_actions.append(actions_history[global_index - 1])
    prev_actions = np.asarray(prev_actions, dtype=np.float32)

    states = normalize_array(states, normalizer.state_mean, normalizer.state_std)
    returns_to_go = normalize_array(returns_to_go, normalizer.rtg_mean, normalizer.rtg_std)

    lambda_array = np.full((seq_len, 1), lambda_value, dtype=np.float32)
    lambda_array = transform_lambda_values(lambda_array)
    lambda_array = normalize_array(lambda_array, normalizer.lambda_mean, normalizer.lambda_std)

    tensors = {
        "states": states,
        "prev_actions": prev_actions,
        "returns_to_go": returns_to_go,
        "timesteps": timesteps,
        "attention_mask": np.ones(seq_len, dtype=np.float32),
        "lambdas": lambda_array,
    }

    return {key: torch.tensor(value, device=device).unsqueeze(0) for key, value in tensors.items()}


@torch.no_grad()
def backtest_model(
    model: torch.nn.Module,
    bundle: dict[str, pd.DataFrame],
    normalizer: Normalizer,
    config: dict[str, Any],
    start_date: str,
    end_date: str,
    target_rtg: float,
    device: torch.device,
    model_name: str,
    family: str,
    lambda_value: float | None = None,
) -> dict[str, Any]:
    states = bundle["states"].loc[start_date:end_date]
    forward_returns = bundle["forward_returns"].loc[states.index]
    tickers = list(forward_returns.columns)
    context_length = int(config["model"]["context_length"])

    model.eval()
    states_history: list[np.ndarray] = []
    actions_history: list[np.ndarray] = []
    rtg_history: list[float] = []
    realized_returns = []
    weight_history = []

    remaining_rtg = target_rtg
    for _, (date, state_row) in enumerate(states.iterrows()):
        states_history.append(state_row.to_numpy(dtype=np.float32))
        rtg_history.append(float(remaining_rtg))

        if lambda_value is None:
            context = _prepare_standard_dt_context_tensors(
                states_history=states_history,
                actions_history=actions_history,
                rtg_history=rtg_history,
                context_length=context_length,
                normalizer=normalizer,
                device=device,
                action_dim=len(tickers),
            )
            predicted = model(
                states=context["states"],
                actions=context["actions"],
                returns_to_go=context["returns_to_go"],
                timesteps=context["timesteps"],
                attention_mask=context["attention_mask"],
            )
        else:
            context = _prepare_lambda_dt_context_tensors(
                states_history=states_history,
                actions_history=actions_history,
                rtg_history=rtg_history,
                context_length=context_length,
                normalizer=normalizer,
                device=device,
                lambda_value=lambda_value,
                action_dim=len(tickers),
            )
            predicted = model(
                states=context["states"],
                prev_actions=context["prev_actions"],
                returns_to_go=context["returns_to_go"],
                timesteps=context["timesteps"],
                attention_mask=context["attention_mask"],
                lambdas=context["lambdas"],
            )

        weights = predicted[0, -1].detach().cpu().numpy().astype(np.float32)
        weight_history.append(weights)

        portfolio_return = float(np.dot(weights, forward_returns.loc[date].to_numpy(dtype=np.float32)))
        realized_returns.append(portfolio_return)
        remaining_rtg -= portfolio_return
        actions_history.append(weights.copy())

    returns_series = pd.Series(realized_returns, index=states.index, name=model_name)
    weights_frame = pd.DataFrame(weight_history, index=states.index, columns=tickers)

    return {
        "model_name": model_name,
        "family": family,
        "lambda_value": lambda_value,
        "daily_returns": returns_series,
        "weights": weights_frame,
    }


def run_standard_dt_backtests(
    standard_model: torch.nn.Module,
    bundle: dict[str, pd.DataFrame],
    normalizer: Normalizer,
    experiment_config: dict[str, Any],
    trajectories: list[dict[str, Any]],
    device: torch.device,
) -> list[dict[str, Any]]:
    split_config = experiment_config["split"]
    target_rtg = resolve_target_rtg(
        trajectories=trajectories,
        backtest_config=experiment_config["backtest"],
    )

    results = [
        backtest_model(
            model=standard_model,
            bundle=bundle,
            normalizer=normalizer,
            config=experiment_config,
            start_date=split_config["test_start_date"],
            end_date=bundle["states"].index.max().strftime("%Y-%m-%d"),
            target_rtg=target_rtg,
            device=device,
            model_name="standard_dt",
            family="standard_dt",
            lambda_value=None,
        )
    ]

    for strategy_name in experiment_config["backtest"]["benchmark_strategies"]:
        results.append(
            run_reference_strategy(
                strategy_name=strategy_name,
                bundle=bundle,
                config=experiment_config["trajectories"],
                start_date=split_config["test_start_date"],
                end_date=bundle["states"].index.max().strftime("%Y-%m-%d"),
            )
        )

    return results


def run_lambda_dt_backtests(
    lambda_model: torch.nn.Module,
    bundle: dict[str, pd.DataFrame],
    normalizer: Normalizer,
    experiment_config: dict[str, Any],
    trajectories: list[dict[str, Any]],
    device: torch.device,
) -> list[dict[str, Any]]:
    split_config = experiment_config["split"]
    target_rtg = resolve_target_rtg(
        trajectories=trajectories,
        backtest_config=experiment_config["backtest"],
    )

    results: list[dict[str, Any]] = []
    for lambda_value in experiment_config["backtest"]["lambda_values"]:
        results.append(
            backtest_model(
                model=lambda_model,
                bundle=bundle,
                normalizer=normalizer,
                config=experiment_config,
                start_date=split_config["test_start_date"],
                end_date=bundle["states"].index.max().strftime("%Y-%m-%d"),
                target_rtg=target_rtg,
                device=device,
                model_name=f"lambda_dt_{lambda_value}",
                family="lambda_dt",
                lambda_value=float(lambda_value),
            )
        )

    for strategy_name in experiment_config["backtest"]["benchmark_strategies"]:
        results.append(
            run_reference_strategy(
                strategy_name=strategy_name,
                bundle=bundle,
                config=experiment_config["trajectories"],
                start_date=split_config["test_start_date"],
                end_date=bundle["states"].index.max().strftime("%Y-%m-%d"),
            )
        )

    return results

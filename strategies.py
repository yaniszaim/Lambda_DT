from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def normalize_long_only(weights: np.ndarray) -> np.ndarray:
    clipped = np.clip(weights.astype(float), 0.0, None)
    total = clipped.sum()
    if total <= 0:
        return np.full_like(clipped, 1.0 / len(clipped), dtype=float)
    return clipped / total


def softmax_weights(scores: np.ndarray, temperature: float = 6.0) -> np.ndarray:
    scaled = np.asarray(scores, dtype=float) * temperature
    scaled -= scaled.max()
    weights = np.exp(scaled)
    return normalize_long_only(weights)


def equal_weight_strategy(index: pd.Index, n_assets: int, **_: Any) -> pd.DataFrame:
    weights = np.full((len(index), n_assets), 1.0 / n_assets, dtype=float)
    return pd.DataFrame(weights, index=index)


def buy_and_hold_strategy(
    index: pd.Index,
    prices: pd.DataFrame,
    lookback: int = 60,
    **_: Any,
) -> pd.DataFrame:
    first_date = index[min(lookback, len(index) - 1)]
    trailing_slice = prices.loc[:first_date].tail(lookback + 1)
    scores = trailing_slice.iloc[-1] / trailing_slice.iloc[0] - 1.0
    initial_weights = softmax_weights(scores.to_numpy(), temperature=5.0)
    weights = np.repeat(initial_weights[None, :], len(index), axis=0)
    return pd.DataFrame(weights, index=index, columns=prices.columns)


def random_long_only_strategy(
    index: pd.Index,
    n_assets: int,
    rebalance_window: int,
    seed: int,
    **_: Any,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    weights = np.zeros((len(index), n_assets), dtype=float)
    current = normalize_long_only(rng.dirichlet(np.ones(n_assets)))
    for step in range(len(index)):
        if step == 0 or step % rebalance_window == 0:
            current = normalize_long_only(rng.dirichlet(np.ones(n_assets)))
        weights[step] = current
    return pd.DataFrame(weights, index=index)


def momentum_strategy(
    index: pd.Index,
    prices: pd.DataFrame,
    lookback: int,
    **_: Any,
) -> pd.DataFrame:
    weights = []
    for date in index:
        trailing = prices.loc[:date].tail(lookback + 1)
        scores = trailing.iloc[-1] / trailing.iloc[0] - 1.0
        weights.append(softmax_weights(scores.to_numpy(), temperature=8.0))
    return pd.DataFrame(weights, index=index, columns=prices.columns)


def mean_variance_strategy(
    index: pd.Index,
    returns: pd.DataFrame,
    window: int,
    risk_aversion: float = 4.0,
    **_: Any,
) -> pd.DataFrame:
    weights = []
    n_assets = returns.shape[1]
    fallback = np.full(n_assets, 1.0 / n_assets, dtype=float)

    for date in index:
        trailing = returns.loc[:date].tail(window).dropna()
        if len(trailing) < max(15, window // 2):
            weights.append(fallback)
            continue
        mu = trailing.mean().to_numpy() * 252.0
        covariance = trailing.cov().to_numpy() * 252.0
        covariance += np.eye(n_assets) * 1e-4
        raw = np.linalg.pinv(covariance) @ mu / max(risk_aversion, 1e-6)
        weights.append(normalize_long_only(raw))

    return pd.DataFrame(weights, index=index, columns=returns.columns)


def risk_parity_strategy(
    index: pd.Index,
    returns: pd.DataFrame,
    window: int,
    power: float = 1.0,
    **_: Any,
) -> pd.DataFrame:
    weights = []
    n_assets = returns.shape[1]
    fallback = np.full(n_assets, 1.0 / n_assets, dtype=float)

    for date in index:
        trailing = returns.loc[:date].tail(window).dropna()
        if len(trailing) < max(10, window // 2):
            weights.append(fallback)
            continue
        vol = trailing.std().to_numpy()
        inv_vol = 1.0 / np.clip(vol, 1e-6, None)
        weights.append(normalize_long_only(inv_vol**power))

    return pd.DataFrame(weights, index=index, columns=returns.columns)


def low_volatility_strategy(
    index: pd.Index,
    returns: pd.DataFrame,
    window: int,
    **kwargs: Any,
) -> pd.DataFrame:
    return risk_parity_strategy(index=index, returns=returns, window=window, power=2.0, **kwargs)


def empirical_lambda_labels(
    rewards: pd.Series,
    lambda_values: list[float],
    window: int,
) -> np.ndarray:
    realized_vol = rewards.rolling(window).std().bfill()
    lower, upper = realized_vol.quantile([0.33, 0.67]).tolist()
    labels = np.full(len(realized_vol), lambda_values[1], dtype=float)
    labels[realized_vol <= lower] = lambda_values[0]
    labels[realized_vol >= upper] = lambda_values[2]
    return labels


STRATEGY_REGISTRY = {
    "equal_weight": equal_weight_strategy,
    "buy_and_hold": buy_and_hold_strategy,
    "random_long_only": random_long_only_strategy,
    "momentum": momentum_strategy,
    "mean_variance": mean_variance_strategy,
    "risk_parity": risk_parity_strategy,
    "low_volatility": low_volatility_strategy,
}


def _build_strategy_weights(
    strategy_name: str,
    index: pd.Index,
    prices: pd.DataFrame,
    trailing_returns: pd.DataFrame,
    config: dict[str, Any],
    seed_offset: int = 0,
) -> pd.DataFrame:
    strategy = STRATEGY_REGISTRY[strategy_name]
    n_assets = prices.shape[1]

    if strategy_name == "equal_weight":
        weights = strategy(index=index, n_assets=n_assets)
        weights.columns = prices.columns
    elif strategy_name == "buy_and_hold":
        weights = strategy(index=index, prices=prices, lookback=config["mean_variance_window"])
    elif strategy_name == "random_long_only":
        weights = strategy(
            index=index,
            n_assets=n_assets,
            rebalance_window=int(config["random_rebalance_window"]),
            seed=seed_offset,
        )
    elif strategy_name == "momentum":
        weights = strategy(index=index, prices=prices, lookback=int(config["momentum_lookback"]))
    elif strategy_name == "mean_variance":
        weights = strategy(index=index, returns=trailing_returns, window=int(config["mean_variance_window"]))
    else:
        weights = strategy(index=index, returns=trailing_returns, window=int(config["risk_window"]))

    weights.columns = prices.columns
    normalized = weights.apply(lambda row: normalize_long_only(row.to_numpy()), axis=1, result_type="expand")
    normalized.columns = prices.columns
    normalized.index = index
    return normalized


def generate_strategy_trajectories(
    bundle: dict[str, pd.DataFrame],
    config: dict[str, Any],
    start_date: str,
    end_date: str,
) -> list[dict[str, Any]]:
    states = bundle["states"].loc[start_date:end_date]
    forward_returns = bundle["forward_returns"].loc[states.index]
    prices = bundle["prices"].loc[states.index]
    trailing_returns = bundle["trailing_returns"].loc[states.index]

    trajectories: list[dict[str, Any]] = []
    lambda_mode = config.get("lambda_label_mode", "synthetic")
    strategy_lambdas = config["strategy_lambdas"]

    for strategy_name in config["strategies"]:
        copies = int(config["random_long_only_copies"]) if strategy_name == "random_long_only" else 1
        for copy_idx in range(copies):
            strategy_id = f"{strategy_name}_{copy_idx}" if copies > 1 else strategy_name
            weights = _build_strategy_weights(
                strategy_name=strategy_name,
                index=states.index,
                prices=prices,
                trailing_returns=trailing_returns,
                config=config,
                seed_offset=copy_idx + 11,
            )
            weights.index = states.index
            rewards = (weights * forward_returns).sum(axis=1)
            risk_proxy = np.square(np.minimum(rewards.to_numpy(), 0.0))
            returns_to_go = rewards.iloc[::-1].cumsum().iloc[::-1].to_numpy()

            if lambda_mode == "empirical":
                lambdas = empirical_lambda_labels(
                    rewards=rewards,
                    lambda_values=list(config["empirical_lambda_values"]),
                    window=int(config["empirical_window"]),
                )
            else:
                lambdas = np.full(len(rewards), float(strategy_lambdas[strategy_name]), dtype=float)

            trajectories.append(
                {
                    "id": strategy_id,
                    "strategy_name": strategy_name,
                    "dates": states.index.to_numpy(),
                    "states": states.to_numpy(dtype=np.float32),
                    "actions": weights.to_numpy(dtype=np.float32),
                    "rewards": rewards.to_numpy(dtype=np.float32),
                    "returns_to_go": returns_to_go.astype(np.float32),
                    "risk_proxy": risk_proxy.astype(np.float32),
                    "lambdas": lambdas.astype(np.float32),
                    "tickers": list(weights.columns),
                }
            )

    return trajectories


def run_reference_strategy(
    strategy_name: str,
    bundle: dict[str, pd.DataFrame],
    config: dict[str, Any],
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    states = bundle["states"].loc[start_date:end_date]
    prices = bundle["prices"].loc[states.index]
    trailing_returns = bundle["trailing_returns"].loc[states.index]
    forward_returns = bundle["forward_returns"].loc[states.index]

    weights = _build_strategy_weights(
        strategy_name=strategy_name,
        index=states.index,
        prices=prices,
        trailing_returns=trailing_returns,
        config=config,
        seed_offset=17,
    )
    weights.index = states.index
    rewards = (weights * forward_returns).sum(axis=1)

    return {
        "model_name": strategy_name,
        "family": "benchmark",
        "lambda_value": np.nan,
        "daily_returns": rewards,
        "weights": weights,
    }

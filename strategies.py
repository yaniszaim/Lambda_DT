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
    scaled = np.nan_to_num(scaled, nan=0.0, posinf=0.0, neginf=0.0)
    scaled -= scaled.max()
    weights = np.exp(scaled)
    return normalize_long_only(weights)


def top_k_normalize(scores: np.ndarray, top_k: int | None = None) -> np.ndarray:
    scores = np.nan_to_num(np.asarray(scores, dtype=float), nan=0.0, posinf=0.0, neginf=0.0)
    positive = np.clip(scores, 0.0, None)
    if top_k is not None and 0 < top_k < len(positive):
        threshold_indices = np.argpartition(positive, -top_k)[:-top_k]
        positive[threshold_indices] = 0.0
    return normalize_long_only(positive)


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
    method: str = "diagonal",
    top_k: int | None = 75,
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
        if method == "full" and n_assets <= max(100, len(trailing) * 2):
            covariance = trailing.cov().to_numpy() * 252.0
            covariance += np.eye(n_assets) * 1e-4
            raw = np.linalg.pinv(covariance) @ mu / max(risk_aversion, 1e-6)
            weights.append(normalize_long_only(raw))
        else:
            variance = np.square(trailing.std().to_numpy()) * 252.0
            raw = mu / np.clip(variance * max(risk_aversion, 1e-6), 1e-6, None)
            weights.append(top_k_normalize(raw, top_k=top_k))

    return pd.DataFrame(weights, index=index, columns=returns.columns)


def minimum_variance_strategy(
    index: pd.Index,
    returns: pd.DataFrame,
    window: int,
    method: str = "diagonal",
    top_k: int | None = 100,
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

        if method == "full" and n_assets <= max(100, len(trailing) * 2):
            covariance = trailing.cov().to_numpy() * 252.0
            covariance += np.eye(n_assets) * 1e-4
            raw = np.linalg.pinv(covariance) @ np.ones(n_assets)
            weights.append(normalize_long_only(raw))
        else:
            variance = np.square(trailing.std().to_numpy()) * 252.0
            inv_variance = 1.0 / np.clip(variance, 1e-8, None)
            weights.append(top_k_normalize(inv_variance, top_k=top_k))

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
    power: float = 2.0,
    **kwargs: Any,
) -> pd.DataFrame:
    return risk_parity_strategy(index=index, returns=returns, window=window, power=power, **kwargs)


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


def objective_lambda_labels(
    rewards: pd.Series,
    lambda_values: list[float],
    window: int,
) -> np.ndarray:
    values = np.asarray(sorted(float(value) for value in lambda_values), dtype=float)
    if len(values) == 0:
        raise ValueError("objective lambda labeling requires at least one lambda value.")
    if len(values) == 1:
        return np.full(len(rewards), values[0], dtype=float)

    min_periods = max(5, min(window, window // 3))
    rolling_return = rewards.rolling(window, min_periods=min_periods).mean().bfill().fillna(0.0)
    downside = rewards.clip(upper=0.0)
    downside_risk = np.sqrt(
        downside.pow(2).rolling(window, min_periods=min_periods).mean().bfill().fillna(0.0)
    )
    denominator = rolling_return.abs() + downside_risk + 1e-8

    # Higher pressure means the local utility return - lambda * downside risk
    # would need a higher risk penalty to prefer conservative behavior.
    risk_pressure = (
        downside_risk / denominator
        + np.maximum(-rolling_return, 0.0) / denominator
    )
    ranked_pressure = pd.Series(risk_pressure, index=rewards.index).rank(method="first")
    try:
        bucket = pd.qcut(ranked_pressure, q=len(values), labels=False, duplicates="drop")
    except ValueError:
        bucket = pd.cut(ranked_pressure, bins=len(values), labels=False, include_lowest=True)
    bucket = pd.Series(bucket, index=rewards.index).fillna(len(values) // 2).astype(int)
    bucket = bucket.clip(lower=0, upper=len(values) - 1)
    return values[bucket.to_numpy()]


def trajectory_objective_lambda_label(
    rewards: pd.Series,
    lambda_values: list[float],
) -> float:
    values = np.asarray(sorted(float(value) for value in lambda_values), dtype=float)
    if len(values) == 0:
        raise ValueError("trajectory objective lambda labeling requires at least one lambda value.")
    if len(values) == 1:
        return float(values[0])

    mean_return = float(rewards.mean()) * 252.0
    downside = rewards.clip(upper=0.0)
    downside_risk = float(np.sqrt(np.mean(np.square(downside)))) * np.sqrt(252.0)
    denominator = abs(mean_return) + downside_risk + 1e-8
    risk_pressure = downside_risk / denominator + max(-mean_return, 0.0) / denominator
    bucket = int(np.clip(round(risk_pressure * (len(values) - 1)), 0, len(values) - 1))
    return float(values[bucket])


STRATEGY_REGISTRY = {
    "equal_weight": equal_weight_strategy,
    "buy_and_hold": buy_and_hold_strategy,
    "random_long_only": random_long_only_strategy,
    "momentum": momentum_strategy,
    "mean_variance": mean_variance_strategy,
    "minimum_variance": minimum_variance_strategy,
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
    variant: dict[str, Any] | None = None,
) -> pd.DataFrame:
    strategy = STRATEGY_REGISTRY[strategy_name]
    n_assets = prices.shape[1]
    variant = variant or {}

    if strategy_name == "equal_weight":
        weights = strategy(index=index, n_assets=n_assets)
        weights.columns = prices.columns
    elif strategy_name == "buy_and_hold":
        weights = strategy(
            index=index,
            prices=prices,
            lookback=int(variant.get("lookback", config["mean_variance_window"])),
        )
    elif strategy_name == "random_long_only":
        weights = strategy(
            index=index,
            n_assets=n_assets,
            rebalance_window=int(variant.get("rebalance_window", config["random_rebalance_window"])),
            seed=int(variant.get("seed", seed_offset)),
        )
    elif strategy_name == "momentum":
        weights = strategy(
            index=index,
            prices=prices,
            lookback=int(variant.get("lookback", config["momentum_lookback"])),
        )
    elif strategy_name == "mean_variance":
        weights = strategy(
            index=index,
            returns=trailing_returns,
            window=int(variant.get("window", config["mean_variance_window"])),
            risk_aversion=float(variant.get("risk_aversion", 4.0)),
            method=str(config.get("mean_variance_method", "diagonal")),
            top_k=int(variant.get("top_k", config.get("mean_variance_top_k", 75))),
        )
    elif strategy_name == "minimum_variance":
        weights = strategy(
            index=index,
            returns=trailing_returns,
            window=int(variant.get("window", config["minimum_variance_window"])),
            method=str(config.get("minimum_variance_method", "diagonal")),
            top_k=int(variant.get("top_k", config.get("minimum_variance_top_k", 100))),
        )
    elif strategy_name == "risk_parity":
        weights = strategy(
            index=index,
            returns=trailing_returns,
            window=int(variant.get("window", config["risk_window"])),
            power=float(variant.get("power", 1.0)),
        )
    elif strategy_name == "low_volatility":
        weights = strategy(
            index=index,
            returns=trailing_returns,
            window=int(variant.get("window", config["risk_window"])),
            power=float(variant.get("power", 2.0)),
        )
    else:
        weights = strategy(index=index, returns=trailing_returns, window=int(config["risk_window"]))

    weights.columns = prices.columns
    normalized = weights.apply(lambda row: normalize_long_only(row.to_numpy()), axis=1, result_type="expand")
    normalized.columns = prices.columns
    normalized.index = index
    return normalized


def _as_list(config: dict[str, Any], plural_key: str, singular_key: str) -> list[Any]:
    if plural_key in config:
        return list(config[plural_key])
    return [config[singular_key]]


def _variant_id_parts(variant: dict[str, Any]) -> str:
    if not variant:
        return ""
    parts = []
    for key in sorted(variant):
        value = variant[key]
        if isinstance(value, float):
            value = f"{value:g}"
        parts.append(f"{key}-{value}")
    return "_" + "_".join(parts)


def _strategy_variants(strategy_name: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    if strategy_name == "equal_weight":
        return [{}]
    if strategy_name == "buy_and_hold":
        return [{"lookback": lookback} for lookback in _as_list(config, "buy_and_hold_lookbacks", "mean_variance_window")]
    if strategy_name == "random_long_only":
        variants = []
        windows = _as_list(config, "random_rebalance_windows", "random_rebalance_window")
        copies = int(config["random_long_only_copies"])
        for window in windows:
            for copy_idx in range(copies):
                variants.append(
                    {
                        "rebalance_window": window,
                        "copy": copy_idx,
                        "seed": 10_000 + int(window) * 100 + copy_idx,
                    }
                )
        return variants
    if strategy_name == "momentum":
        return [{"lookback": lookback} for lookback in _as_list(config, "momentum_lookbacks", "momentum_lookback")]
    if strategy_name == "mean_variance":
        variants = []
        for window in _as_list(config, "mean_variance_windows", "mean_variance_window"):
            for top_k in _as_list(config, "mean_variance_top_ks", "mean_variance_top_k"):
                for risk_aversion in config.get("mean_variance_risk_aversions", [4.0]):
                    variants.append({"window": window, "top_k": top_k, "risk_aversion": risk_aversion})
        return variants
    if strategy_name == "minimum_variance":
        return [
            {"window": window, "top_k": top_k}
            for window in _as_list(config, "minimum_variance_windows", "minimum_variance_window")
            for top_k in _as_list(config, "minimum_variance_top_ks", "minimum_variance_top_k")
        ]
    if strategy_name == "risk_parity":
        return [
            {"window": window, "power": power}
            for window in _as_list(config, "risk_windows", "risk_window")
            for power in config.get("risk_parity_powers", [1.0])
        ]
    if strategy_name == "low_volatility":
        return [
            {"window": window, "power": power}
            for window in _as_list(config, "risk_windows", "risk_window")
            for power in config.get("low_volatility_powers", [2.0])
        ]
    return [{}]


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
    lambda_mode = str(config.get("lambda_label_mode", "synthetic")).lower()
    strategy_lambdas = config["strategy_lambdas"]

    for strategy_name in config["strategies"]:
        for variant_index, variant in enumerate(_strategy_variants(strategy_name, config)):
            strategy_id = f"{strategy_name}{_variant_id_parts(variant)}"
            if strategy_id == strategy_name and variant_index > 0:
                strategy_id = f"{strategy_name}_{variant_index}"
            weights = _build_strategy_weights(
                strategy_name=strategy_name,
                index=states.index,
                prices=prices,
                trailing_returns=trailing_returns,
                config=config,
                seed_offset=variant_index + 11,
                variant=variant,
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
            elif lambda_mode in {"objective", "objective_utility", "objective_quantile", "stepwise_objective"}:
                lambdas = objective_lambda_labels(
                    rewards=rewards,
                    lambda_values=list(config.get("objective_lambda_values", config["empirical_lambda_values"])),
                    window=int(config.get("objective_window", config.get("empirical_window", 20))),
                )
            elif lambda_mode in {"trajectory_objective", "trajectory_utility", "objective_constant"}:
                trajectory_lambda = trajectory_objective_lambda_label(
                    rewards=rewards,
                    lambda_values=list(config.get("objective_lambda_values", config["empirical_lambda_values"])),
                )
                lambdas = np.full(len(rewards), trajectory_lambda, dtype=float)
            elif lambda_mode in {"synthetic", "trajectory_synthetic", "strategy", "strategy_constant"}:
                lambdas = np.full(len(rewards), float(strategy_lambdas[strategy_name]), dtype=float)
            else:
                raise ValueError(
                    "Unsupported lambda_label_mode. Use 'trajectory_synthetic' for one "
                    "strategy-level lambda per trajectory, 'empirical' for rolling-vol labels, "
                    "'trajectory_objective' for full-trajectory objective labels, "
                    "or 'objective' for step-wise return-minus-lambda-downside-risk labels."
                )

            trajectory_lambda = float(lambdas[0]) if np.allclose(lambdas, lambdas[0]) else np.nan

            trajectories.append(
                {
                    "id": strategy_id,
                    "strategy_name": strategy_name,
                    "variant": variant,
                    "lambda_label_mode": lambda_mode,
                    "trajectory_lambda": trajectory_lambda,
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

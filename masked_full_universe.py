from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from metrics import compute_performance_metrics, compute_policy_diagnostics
from utils import ensure_dir, resolve_device, set_seed


def _is_lfs_pointer(path: Path) -> bool:
    if not path.exists() or path.stat().st_size > 1024:
        return False
    try:
        return path.read_text(encoding="utf-8", errors="ignore").startswith("version https://git-lfs.github.com/spec")
    except OSError:
        return False


def assert_materialized_file(path: str | Path, description: str) -> None:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")
    if _is_lfs_pointer(path):
        raise RuntimeError(
            f"{description} at {path} is a Git LFS pointer, not the materialized data file. "
            "Run `git lfs pull` for the WRDS data files, or rerun `sp500_crsp.ipynb` to rebuild them."
        )


def _membership_permnos(path: str | Path) -> list[int]:
    assert_materialized_file(path, "S&P 500 membership file")
    membership = pd.read_csv(path)
    columns = {column.lower().strip(): column for column in membership.columns}
    permno_column = columns.get("permno")
    if permno_column is None:
        raise ValueError(f"Could not find a PERMNO column in {path}")
    return sorted(membership[permno_column].dropna().astype(int).unique().tolist())


def _safe_numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce")


def _read_membership_long_slice(
    path: str | Path,
    permnos: list[int],
    start_date: str,
    end_date: str,
    chunksize: int = 500_000,
) -> pd.DataFrame:
    assert_materialized_file(path, "point-in-time CRSP/S&P 500 daily membership file")
    start = pd.Timestamp(start_date)
    end = pd.Timestamp(end_date)
    frames = []
    usecols = None

    for chunk in pd.read_csv(path, chunksize=chunksize, usecols=usecols, low_memory=False):
        chunk.columns = [column.lower().strip() for column in chunk.columns]
        required = {"date", "permno"}
        if not required.issubset(chunk.columns):
            raise ValueError(f"{path} must contain at least date and permno columns.")
        if "ret" not in chunk.columns:
            raise ValueError(f"{path} must contain CRSP daily ret.")
        if "adj_prc" not in chunk.columns and "prc" not in chunk.columns:
            raise ValueError(f"{path} must contain adj_prc or prc.")

        chunk["date"] = pd.to_datetime(chunk["date"])
        chunk = chunk[(chunk["date"] >= start) & (chunk["date"] <= end)]
        if chunk.empty:
            continue
        chunk["permno"] = chunk["permno"].astype(int)
        chunk = chunk[chunk["permno"].isin(permnos)]
        if chunk.empty:
            continue

        price_column = "adj_prc" if "adj_prc" in chunk.columns else "prc"
        frame = chunk[["date", "permno", "ret", price_column]].copy()
        frame = frame.rename(columns={price_column: "price"})
        frame["ret"] = _safe_numeric(frame["ret"]).clip(lower=-0.95, upper=5.0)
        frame["price"] = _safe_numeric(frame["price"]).abs()
        frame["_tradable"] = 1.0
        frames.append(frame)

    if not frames:
        raise ValueError(
            f"No point-in-time S&P 500 rows found between {start_date} and {end_date}. "
            "Check the WRDS file and date range."
        )

    return pd.concat(frames, ignore_index=True)


def _rolling_compounded_returns(returns: pd.DataFrame, window: int) -> pd.DataFrame:
    clipped = returns.clip(lower=-0.95, upper=5.0)
    min_periods = min(int(window), max(1, int(window) // 2))
    return np.expm1(np.log1p(clipped).rolling(window, min_periods=min_periods).sum())


def _build_masked_feature_arrays(
    returns: pd.DataFrame,
    prices: pd.DataFrame,
    tradable_mask: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[np.ndarray, list[str]]:
    mask_bool = tradable_mask.astype(bool)
    blocks = []
    block_names = []

    for lag in config.get("return_lags", [1, 5, 20]):
        block = _rolling_compounded_returns(returns, int(lag)).where(mask_bool, 0.0).fillna(0.0)
        blocks.append(block.to_numpy(dtype=np.float32))
        block_names.append(f"ret_{lag}d")

    vol_window = int(config.get("volatility_window", 20))
    vol = returns.where(mask_bool).rolling(vol_window, min_periods=max(5, vol_window // 2)).std()
    blocks.append(vol.where(mask_bool, 0.0).fillna(0.0).to_numpy(dtype=np.float32))
    block_names.append(f"vol_{vol_window}d")

    for window in config.get("moving_average_windows", [5, 20, 60]):
        moving_average = prices.where(mask_bool).rolling(int(window), min_periods=max(2, int(window) // 2)).mean()
        ma_gap = (prices / moving_average - 1.0).clip(lower=-5.0, upper=5.0)
        blocks.append(ma_gap.where(mask_bool, 0.0).fillna(0.0).to_numpy(dtype=np.float32))
        block_names.append(f"ma_gap_{window}d")

    blocks.append(tradable_mask.to_numpy(dtype=np.float32))
    block_names.append("tradable_mask")
    states = np.concatenate(blocks, axis=1).astype(np.float32)
    return states, block_names


def load_or_build_full_universe_bundle(config: dict[str, Any]) -> dict[str, Any]:
    data_config = config["data"]
    cache_dir = ensure_dir(data_config.get("processed_cache_dir", "data/processed/full_universe_masked"))
    cache_name = data_config.get(
        "cache_name",
        f"full_universe_{data_config['start_date']}_{data_config['end_date']}".replace("-", ""),
    )
    npz_path = cache_dir / f"{cache_name}.npz"
    meta_path = cache_dir / f"{cache_name}_metadata.json"

    if data_config.get("use_processed_cache", True) and npz_path.exists() and meta_path.exists():
        arrays = np.load(npz_path, allow_pickle=False)
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
        return {
            "dates": pd.to_datetime(metadata["dates"]),
            "permnos": [str(value) for value in metadata["permnos"]],
            "feature_blocks": metadata["feature_blocks"],
            "states": arrays["states"].astype(np.float32),
            "returns": arrays["returns"].astype(np.float32),
            "forward_returns": arrays["forward_returns"].astype(np.float32),
            "prices": arrays["prices"].astype(np.float32),
            "tradable_mask": arrays["tradable_mask"].astype(np.float32),
        }

    permnos = _membership_permnos(data_config["membership_path"])
    rows = _read_membership_long_slice(
        path=data_config["membership_daily_path"],
        permnos=permnos,
        start_date=data_config["start_date"],
        end_date=data_config["end_date"],
        chunksize=int(data_config.get("read_chunksize", 500_000)),
    )

    columns = [str(permno) for permno in permnos]
    returns = (
        rows.pivot_table(index="date", columns="permno", values="ret", aggfunc="last")
        .sort_index()
        .reindex(columns=permnos)
    )
    prices = (
        rows.pivot_table(index="date", columns="permno", values="price", aggfunc="last")
        .sort_index()
        .reindex(index=returns.index, columns=permnos)
    )
    tradable_mask = (
        rows.pivot_table(index="date", columns="permno", values="_tradable", aggfunc="max")
        .sort_index()
        .reindex(index=returns.index, columns=permnos)
        .fillna(0.0)
    )

    returns = returns.reindex(index=tradable_mask.index, columns=permnos).fillna(0.0)
    returns = returns.where(tradable_mask.astype(bool), 0.0).fillna(0.0)
    prices = prices.reindex(index=tradable_mask.index, columns=permnos)
    prices = prices.where(tradable_mask.astype(bool))

    states, feature_blocks = _build_masked_feature_arrays(
        returns=returns,
        prices=prices,
        tradable_mask=tradable_mask,
        config=config["features"],
    )
    forward_returns = returns.shift(-1).fillna(0.0).to_numpy(dtype=np.float32)

    max_warmup = max(
        [int(value) for value in config["features"].get("return_lags", [1])]
        + [int(config["features"].get("volatility_window", 20))]
        + [int(value) for value in config["features"].get("moving_average_windows", [5, 20, 60])]
    )
    valid_start = min(max_warmup, len(returns) - 2)
    valid_end = len(returns) - 1
    valid_slice = slice(valid_start, valid_end)

    bundle = {
        "dates": returns.index[valid_slice],
        "permnos": columns,
        "feature_blocks": feature_blocks,
        "states": states[valid_slice].astype(np.float32),
        "returns": returns.to_numpy(dtype=np.float32)[valid_slice],
        "forward_returns": forward_returns[valid_slice],
        "prices": prices.fillna(0.0).to_numpy(dtype=np.float32)[valid_slice],
        "tradable_mask": tradable_mask.to_numpy(dtype=np.float32)[valid_slice],
    }

    if data_config.get("save_processed_cache", True):
        np.savez_compressed(
            npz_path,
            states=bundle["states"],
            returns=bundle["returns"],
            forward_returns=bundle["forward_returns"],
            prices=bundle["prices"],
            tradable_mask=bundle["tradable_mask"],
        )
        meta_path.write_text(
            json.dumps(
                {
                    "dates": [pd.Timestamp(date).strftime("%Y-%m-%d") for date in bundle["dates"]],
                    "permnos": columns,
                    "feature_blocks": feature_blocks,
                    "start_date": data_config["start_date"],
                    "end_date": data_config["end_date"],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return bundle


def _normalize_masked(raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = mask > 0.5
    weights = np.where(valid, np.clip(raw, 0.0, None), 0.0).astype(np.float64)
    total = float(weights.sum())
    if total <= 1e-12:
        valid_count = max(int(valid.sum()), 1)
        return np.where(valid, 1.0 / valid_count, 0.0).astype(np.float32)
    return (weights / total).astype(np.float32)


def _top_k_normalize_masked(raw: np.ndarray, mask: np.ndarray, top_k: int | None) -> np.ndarray:
    valid = mask > 0.5
    scores = np.where(valid, np.clip(raw, 0.0, None), 0.0).astype(np.float64)
    if top_k is not None and 0 < int(top_k) < int(valid.sum()):
        valid_scores = scores[valid]
        threshold = np.partition(valid_scores, -int(top_k))[-int(top_k)]
        scores = np.where(scores >= threshold, scores, 0.0)
    return _normalize_masked(scores, mask)


def _softmax_masked(scores: np.ndarray, mask: np.ndarray, temperature: float = 6.0, top_k: int | None = None) -> np.ndarray:
    valid = mask > 0.5
    if int(valid.sum()) == 0:
        return np.zeros_like(scores, dtype=np.float32)
    scaled = np.where(valid, np.nan_to_num(scores, nan=0.0) * temperature, -1e9)
    if top_k is not None and 0 < int(top_k) < int(valid.sum()):
        valid_scaled = scaled[valid]
        threshold = np.partition(valid_scaled, -int(top_k))[-int(top_k)]
        scaled = np.where(scaled >= threshold, scaled, -1e9)
    scaled = scaled - np.max(scaled[scaled > -1e8])
    exp = np.where(scaled > -1e8, np.exp(scaled), 0.0)
    return _normalize_masked(exp, mask)


def _rolling_arrays(bundle: dict[str, Any], windows: list[int]) -> dict[int, dict[str, np.ndarray]]:
    returns = pd.DataFrame(bundle["returns"], index=bundle["dates"], columns=bundle["permnos"])
    mask = pd.DataFrame(bundle["tradable_mask"], index=bundle["dates"], columns=bundle["permnos"]).astype(bool)
    masked_returns = returns.where(mask)
    out = {}
    for window in sorted({int(value) for value in windows}):
        min_periods = max(5, window // 2)
        out[window] = {
            "mean": masked_returns.rolling(window, min_periods=min_periods).mean().fillna(0.0).to_numpy(dtype=np.float32),
            "std": masked_returns.rolling(window, min_periods=min_periods).std().fillna(0.0).to_numpy(dtype=np.float32),
            "momentum": _rolling_compounded_returns(returns, window).where(mask, 0.0).fillna(0.0).to_numpy(dtype=np.float32),
        }
    return out


def _as_list(config: dict[str, Any], plural: str, singular: str) -> list[Any]:
    if plural in config:
        return list(config[plural])
    return [config[singular]]


def _strategy_variants(strategy_name: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    if strategy_name == "equal_weight":
        return [{}]
    if strategy_name == "buy_and_hold":
        return [{"lookback": lookback} for lookback in _as_list(config, "buy_and_hold_lookbacks", "buy_and_hold_lookback")]
    if strategy_name == "momentum":
        return [{"lookback": lookback} for lookback in _as_list(config, "momentum_lookbacks", "momentum_lookback")]
    if strategy_name == "minimum_variance":
        return [
            {"window": window, "top_k": top_k}
            for window in _as_list(config, "minimum_variance_windows", "minimum_variance_window")
            for top_k in _as_list(config, "minimum_variance_top_ks", "minimum_variance_top_k")
        ]
    if strategy_name == "mean_variance":
        return [
            {"window": window, "top_k": top_k, "risk_aversion": risk_aversion}
            for window in _as_list(config, "mean_variance_windows", "mean_variance_window")
            for top_k in _as_list(config, "mean_variance_top_ks", "mean_variance_top_k")
            for risk_aversion in config.get("mean_variance_risk_aversions", [4.0])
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


def _variant_suffix(variant: dict[str, Any]) -> str:
    if not variant:
        return ""
    return "_" + "_".join(f"{key}-{value:g}" if isinstance(value, float) else f"{key}-{value}" for key, value in sorted(variant.items()))


def _weights_for_strategy(
    strategy_name: str,
    variant: dict[str, Any],
    bundle: dict[str, Any],
    rolling: dict[int, dict[str, np.ndarray]],
) -> np.ndarray:
    returns = bundle["returns"]
    mask = bundle["tradable_mask"]
    n_steps, n_assets = returns.shape
    weights = np.zeros((n_steps, n_assets), dtype=np.float32)

    if strategy_name == "equal_weight":
        for step in range(n_steps):
            weights[step] = _normalize_masked(mask[step], mask[step])
        return weights

    if strategy_name == "buy_and_hold":
        lookback = int(variant.get("lookback", 60))
        first_scores = rolling[lookback]["momentum"][0]
        initial = _softmax_masked(first_scores, mask[0], temperature=5.0, top_k=int(variant.get("top_k", 250)))
        for step in range(n_steps):
            weights[step] = _normalize_masked(initial, mask[step])
        return weights

    if strategy_name == "momentum":
        lookback = int(variant.get("lookback", 60))
        top_k = int(variant.get("top_k", 150))
        for step in range(n_steps):
            weights[step] = _softmax_masked(rolling[lookback]["momentum"][step], mask[step], temperature=8.0, top_k=top_k)
        return weights

    if strategy_name == "minimum_variance":
        window = int(variant.get("window", 120))
        top_k = int(variant.get("top_k", 100))
        variance = np.square(rolling[window]["std"]) * 252.0
        raw = 1.0 / np.clip(variance, 1e-8, None)
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "mean_variance":
        window = int(variant.get("window", 120))
        top_k = int(variant.get("top_k", 100))
        risk_aversion = float(variant.get("risk_aversion", 4.0))
        mu = rolling[window]["mean"] * 252.0
        variance = np.square(rolling[window]["std"]) * 252.0
        raw = mu / np.clip(variance * max(risk_aversion, 1e-8), 1e-8, None)
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name in {"risk_parity", "low_volatility"}:
        window = int(variant.get("window", 60))
        default_power = 2.0 if strategy_name == "low_volatility" else 1.0
        power = float(variant.get("power", default_power))
        raw = 1.0 / np.clip(rolling[window]["std"], 1e-6, None) ** power
        for step in range(n_steps):
            weights[step] = _normalize_masked(raw[step], mask[step])
        return weights

    raise ValueError(f"Unsupported masked strategy: {strategy_name}")


def _rolling_reward_objective(rewards: np.ndarray, window: int) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.DataFrame(rewards.T)
    min_periods = max(5, window // 2)
    rolling_return = frame.rolling(window, min_periods=min_periods).mean().bfill().fillna(0.0).to_numpy().T * 252.0
    downside = np.minimum(rewards, 0.0)
    rolling_downside = (
        pd.DataFrame(np.square(downside).T)
        .rolling(window, min_periods=min_periods)
        .mean()
        .bfill()
        .fillna(0.0)
        .to_numpy()
        .T
    )
    downside_risk = np.sqrt(rolling_downside) * math.sqrt(252.0)
    return rolling_return.astype(np.float32), downside_risk.astype(np.float32)


def assign_objective_lambdas(
    trajectories: list[dict[str, Any]],
    lambda_values: list[float],
    mode: str,
    window: int,
) -> None:
    values = np.asarray(sorted(float(value) for value in lambda_values), dtype=np.float32)
    rewards = np.stack([trajectory["rewards"] for trajectory in trajectories], axis=0)
    rolling_return, downside_risk = _rolling_reward_objective(rewards, int(window))
    utilities = rolling_return[:, :, None] - values[None, None, :] * downside_risk[:, :, None]

    if mode in {"trajectory_objective", "trajectory_wise_objective"}:
        trajectory_return = rewards.mean(axis=1) * 252.0
        trajectory_downside = np.sqrt(np.mean(np.square(np.minimum(rewards, 0.0)), axis=1)) * math.sqrt(252.0)
        trajectory_utility = trajectory_return[:, None] - values[None, :] * trajectory_downside[:, None]
        best_by_lambda = trajectory_utility.max(axis=0, keepdims=True)
        regret = best_by_lambda - trajectory_utility
        labels = values[np.argmin(regret, axis=1)]
        for trajectory, label in zip(trajectories, labels):
            trajectory["lambdas"] = np.full(len(trajectory["rewards"]), float(label), dtype=np.float32)
            trajectory["trajectory_lambda"] = float(label)
        return

    if mode in {"objective", "stepwise_objective", "step_wise_objective"}:
        best_by_time_lambda = utilities.max(axis=0, keepdims=True)
        regret = best_by_time_lambda - utilities
        label_indices = np.argmin(regret, axis=2)
        for trajectory, indices in zip(trajectories, label_indices):
            trajectory["lambdas"] = values[indices].astype(np.float32)
            trajectory["trajectory_lambda"] = np.nan
        return

    raise ValueError(f"Unsupported objective lambda mode: {mode}")


def generate_masked_trajectories(bundle: dict[str, Any], config: dict[str, Any], start_date: str, end_date: str) -> list[dict[str, Any]]:
    dates = pd.DatetimeIndex(bundle["dates"])
    date_mask = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    indices = np.flatnonzero(date_mask)
    if len(indices) == 0:
        raise ValueError(f"No dates found for trajectory range {start_date} to {end_date}.")

    sliced_bundle = {**bundle}
    for key in ["dates", "states", "returns", "forward_returns", "prices", "tradable_mask"]:
        sliced_bundle[key] = bundle[key][indices] if key != "dates" else dates[indices]

    windows = []
    for strategy_name in config["strategies"]:
        for variant in _strategy_variants(strategy_name, config):
            for key in ["lookback", "window"]:
                if key in variant:
                    windows.append(int(variant[key]))
    windows = windows or [20, 60, 120]
    rolling = _rolling_arrays(sliced_bundle, windows)

    trajectories = []
    for strategy_name in config["strategies"]:
        for variant_index, variant in enumerate(_strategy_variants(strategy_name, config)):
            weights = _weights_for_strategy(strategy_name, variant, sliced_bundle, rolling)
            rewards = np.sum(weights * sliced_bundle["forward_returns"], axis=1).astype(np.float32)
            trajectory_id = f"{strategy_name}{_variant_suffix(variant)}"
            if trajectory_id == strategy_name and variant_index > 0:
                trajectory_id = f"{strategy_name}_{variant_index}"
            trajectories.append(
                {
                    "id": trajectory_id,
                    "strategy_name": strategy_name,
                    "variant": variant,
                    "dates": np.asarray(sliced_bundle["dates"]),
                    "actions": weights.astype(np.float32),
                    "action_masks": sliced_bundle["tradable_mask"].astype(np.float32),
                    "rewards": rewards,
                    "returns_to_go": rewards[::-1].cumsum()[::-1].astype(np.float32),
                    "risk_proxy": np.square(np.minimum(rewards, 0.0)).astype(np.float32),
                    "lambdas": np.ones_like(rewards, dtype=np.float32),
                    "trajectory_lambda": np.nan,
                    "tickers": list(bundle["permnos"]),
                }
            )

    lambda_mode = str(config.get("lambda_label_mode", "objective")).lower()
    assign_objective_lambdas(
        trajectories=trajectories,
        lambda_values=list(config.get("objective_lambda_values", [0.1, 0.5, 1.0, 2.0, 5.0, 10.0])),
        mode=lambda_mode,
        window=int(config.get("objective_window", 60)),
    )
    return trajectories, sliced_bundle


class MaskedNormalizer:
    def __init__(
        self,
        state_mean: np.ndarray,
        state_std: np.ndarray,
        rtg_mean: np.ndarray,
        rtg_std: np.ndarray,
        lambda_mean: np.ndarray,
        lambda_std: np.ndarray,
    ) -> None:
        self.state_mean = state_mean.astype(np.float32)
        self.state_std = state_std.astype(np.float32)
        self.rtg_mean = rtg_mean.astype(np.float32)
        self.rtg_std = rtg_std.astype(np.float32)
        self.lambda_mean = lambda_mean.astype(np.float32)
        self.lambda_std = lambda_std.astype(np.float32)


def _safe_stats(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = values.mean(axis=0)
    std = values.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def transform_lambda_values(values: np.ndarray) -> np.ndarray:
    return np.log10(np.clip(values, 1e-6, None)).astype(np.float32)


class MaskedTrajectoryDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        states: np.ndarray,
        trajectories: list[dict[str, Any]],
        context_length: int,
        sample_stride: int,
        normalizer: MaskedNormalizer | None = None,
    ) -> None:
        self.states = states.astype(np.float32)
        self.trajectories = trajectories
        self.context_length = int(context_length)
        self.sample_stride = max(1, int(sample_stride))
        self.normalizer = normalizer or self.fit_normalizer()
        self.strategy_names = sorted({str(trajectory["strategy_name"]) for trajectory in trajectories})
        self.strategy_name_to_index = {name: index for index, name in enumerate(self.strategy_names)}
        self.state_dim = int(states.shape[1])
        self.action_dim = int(trajectories[0]["actions"].shape[1])
        self.samples = []
        for trajectory_index, trajectory in enumerate(trajectories):
            endpoints = list(range(0, len(trajectory["actions"]), self.sample_stride))
            if endpoints[-1] != len(trajectory["actions"]) - 1:
                endpoints.append(len(trajectory["actions"]) - 1)
            self.samples.extend((trajectory_index, endpoint) for endpoint in endpoints)

    def fit_normalizer(self) -> MaskedNormalizer:
        state_mean, state_std = _safe_stats(self.states)
        rtg = np.concatenate([trajectory["returns_to_go"] for trajectory in self.trajectories]).reshape(-1, 1)
        lambdas = np.concatenate([trajectory["lambdas"] for trajectory in self.trajectories]).reshape(-1, 1)
        rtg_mean, rtg_std = _safe_stats(rtg)
        lambda_mean, lambda_std = _safe_stats(transform_lambda_values(lambdas))
        return MaskedNormalizer(state_mean, state_std, rtg_mean, rtg_std, lambda_mean, lambda_std)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        trajectory_index, end_step = self.samples[index]
        trajectory = self.trajectories[trajectory_index]
        start_step = max(0, end_step - self.context_length + 1)
        seq_len = end_step - start_step + 1

        states = self.states[start_step : end_step + 1]
        actions = trajectory["actions"][start_step : end_step + 1]
        action_masks = trajectory["action_masks"][start_step : end_step + 1]
        returns_to_go = trajectory["returns_to_go"][start_step : end_step + 1].reshape(-1, 1)
        lambdas = trajectory["lambdas"][start_step : end_step + 1].reshape(-1, 1)
        timesteps = np.arange(start_step, end_step + 1, dtype=np.int64)

        prev_actions = np.zeros_like(actions)
        if start_step == 0:
            prev_actions[1:] = actions[:-1]
        else:
            prev_actions[:] = trajectory["actions"][start_step - 1 : end_step]

        states = (states - self.normalizer.state_mean) / self.normalizer.state_std
        returns_to_go = (returns_to_go - self.normalizer.rtg_mean) / self.normalizer.rtg_std
        lambdas = (transform_lambda_values(lambdas) - self.normalizer.lambda_mean) / self.normalizer.lambda_std

        pad = self.context_length - seq_len
        batch = {
            "states": np.vstack([np.zeros((pad, self.state_dim), dtype=np.float32), states.astype(np.float32)]),
            "actions": np.vstack([np.zeros((pad, self.action_dim), dtype=np.float32), actions.astype(np.float32)]),
            "prev_actions": np.vstack([np.zeros((pad, self.action_dim), dtype=np.float32), prev_actions.astype(np.float32)]),
            "action_mask": np.vstack([np.zeros((pad, self.action_dim), dtype=np.float32), action_masks.astype(np.float32)]),
            "returns_to_go": np.vstack([np.zeros((pad, 1), dtype=np.float32), returns_to_go.astype(np.float32)]),
            "lambdas": np.vstack([np.zeros((pad, 1), dtype=np.float32), lambdas.astype(np.float32)]),
            "timesteps": np.concatenate([np.zeros(pad, dtype=np.int64), timesteps]),
            "attention_mask": np.concatenate([np.zeros(pad, dtype=np.float32), np.ones(seq_len, dtype=np.float32)]),
            "trajectory_index": np.asarray(trajectory_index, dtype=np.int64),
            "strategy_index": np.asarray(self.strategy_name_to_index[str(trajectory["strategy_name"])], dtype=np.int64),
            "end_step": np.asarray(end_step, dtype=np.int64),
        }
        return {key: torch.tensor(value) for key, value in batch.items()}


def masked_softmax(logits: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    safe_mask = action_mask.float()
    valid_count = safe_mask.sum(dim=-1, keepdim=True)
    fallback_mask = torch.ones_like(safe_mask)
    safe_mask = torch.where(valid_count > 0.0, safe_mask, fallback_mask)
    masked_logits = logits.masked_fill(safe_mask <= 0.0, -1e9)
    weights = torch.softmax(masked_logits, dim=-1) * safe_mask
    return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)


class MaskedDecisionTransformer(nn.Module):
    sequence_width = 3
    state_token_index = 1

    def __init__(self, state_dim: int, action_dim: int, config: dict[str, Any]) -> None:
        super().__init__()
        hidden = int(config["hidden_size"])
        self.context_length = int(config["context_length"])
        self.hidden_size = hidden
        self.state_embed = nn.Linear(state_dim, hidden)
        self.action_embed = nn.Linear(action_dim, hidden)
        self.return_embed = nn.Linear(1, hidden)
        self.time_embed = nn.Embedding(int(config["max_timestep"]), hidden)
        self.modality_embed = nn.Parameter(torch.zeros(self.sequence_width, hidden))
        self.embed_ln = nn.LayerNorm(hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=int(config["n_head"]),
            dim_feedforward=4 * hidden,
            dropout=float(config["dropout"]),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=int(config["n_layer"]))
        self.action_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, action_dim))
        self.max_timestep = int(config["max_timestep"])

    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.time_embed(timesteps.clamp(max=self.max_timestep - 1))

    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, context_length, _ = states.shape
        time_embed = self._time_embedding(timesteps)
        tokens = torch.stack(
            [
                self.return_embed(returns_to_go) + time_embed + self.modality_embed[0],
                self.state_embed(states) + time_embed + self.modality_embed[1],
                self.action_embed(actions) + time_embed + self.modality_embed[2],
            ],
            dim=2,
        ).reshape(batch_size, context_length * self.sequence_width, self.hidden_size)
        tokens = self.embed_ln(tokens)
        expanded_mask = attention_mask.repeat_interleave(self.sequence_width, dim=1).bool()
        sequence_length = tokens.size(1)
        causal_mask = torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=tokens.device), diagonal=1)
        encoded = self.transformer(tokens, mask=causal_mask, src_key_padding_mask=~expanded_mask)
        encoded = encoded.reshape(batch_size, context_length, self.sequence_width, self.hidden_size)
        logits = self.action_head(encoded[:, :, self.state_token_index, :])
        return masked_softmax(logits, action_mask)


class MaskedLambdaDecisionTransformer(MaskedDecisionTransformer):
    def __init__(self, state_dim: int, action_dim: int, config: dict[str, Any], conditioning: str = "token") -> None:
        self.conditioning = conditioning
        super().__init__(state_dim, action_dim, config)
        hidden = int(config["hidden_size"])
        if conditioning in {"return_concat", "rtg_concat", "concat"}:
            self.sequence_width = 3
            self.return_lambda_embed = nn.Linear(2, hidden)
            self.modality_embed = nn.Parameter(torch.zeros(self.sequence_width, hidden))
        else:
            self.sequence_width = 4
            self.lambda_embed = nn.Linear(1, hidden)
            self.modality_embed = nn.Parameter(torch.zeros(self.sequence_width, hidden))

    def forward(
        self,
        states: torch.Tensor,
        prev_actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        action_mask: torch.Tensor,
        lambdas: torch.Tensor,
    ) -> torch.Tensor:
        batch_size, context_length, _ = states.shape
        time_embed = self._time_embedding(timesteps)
        if self.conditioning in {"return_concat", "rtg_concat", "concat"}:
            tokens = torch.stack(
                [
                    self.return_lambda_embed(torch.cat([returns_to_go, lambdas], dim=-1)) + time_embed + self.modality_embed[0],
                    self.state_embed(states) + time_embed + self.modality_embed[1],
                    self.action_embed(prev_actions) + time_embed + self.modality_embed[2],
                ],
                dim=2,
            )
            action_token_index = 2
        else:
            tokens = torch.stack(
                [
                    self.lambda_embed(lambdas) + time_embed + self.modality_embed[0],
                    self.return_embed(returns_to_go) + time_embed + self.modality_embed[1],
                    self.state_embed(states) + time_embed + self.modality_embed[2],
                    self.action_embed(prev_actions) + time_embed + self.modality_embed[3],
                ],
                dim=2,
            )
            action_token_index = 3

        tokens = tokens.reshape(batch_size, context_length * self.sequence_width, self.hidden_size)
        tokens = self.embed_ln(tokens)
        expanded_mask = attention_mask.repeat_interleave(self.sequence_width, dim=1).bool()
        sequence_length = tokens.size(1)
        causal_mask = torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=tokens.device), diagonal=1)
        encoded = self.transformer(tokens, mask=causal_mask, src_key_padding_mask=~expanded_mask)
        action_hidden = encoded[:, action_token_index :: self.sequence_width, :]
        logits = self.action_head(action_hidden)
        return masked_softmax(logits, action_mask)


def masked_action_loss_components(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    attention_mask: torch.Tensor,
    action_mask: torch.Tensor,
    loss_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    mask = action_mask.float()
    valid_assets = mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
    smoothing = float(loss_config.get("label_smoothing", 0.0))
    if smoothing > 0.0:
        uniform_valid = mask / valid_assets
        targets = (1.0 - smoothing) * targets + smoothing * uniform_valid

    predictions = predictions * mask
    predictions = predictions / predictions.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    targets = targets * mask
    targets = targets / targets.sum(dim=-1, keepdim=True).clamp_min(1e-8)

    mse_per_step = (torch.square(predictions - targets) * mask).sum(dim=-1) / valid_assets.squeeze(-1)
    beta = float(loss_config.get("huber_beta", 0.01))
    smooth_l1 = F.smooth_l1_loss(predictions, targets, reduction="none", beta=max(beta, 1e-8))
    surrogate_per_step = (smooth_l1 * mask).sum(dim=-1) / valid_assets.squeeze(-1)

    mixture = (0.5 * (predictions + targets)).clamp_min(1e-8)
    safe_targets = targets.clamp_min(1e-8)
    safe_predictions = predictions.clamp_min(1e-8)
    target_kl = (targets * (safe_targets.log() - mixture.log()) * mask).sum(dim=-1)
    prediction_kl = (predictions * (safe_predictions.log() - mixture.log()) * mask).sum(dim=-1)
    distribution_per_step = 0.5 * (target_kl + prediction_kl)

    entropy = -(safe_predictions * safe_predictions.log() * mask).sum(dim=-1)
    entropy = entropy / torch.log(valid_assets.squeeze(-1).clamp_min(2.0))
    entropy_penalty = 1.0 - entropy

    step_weights = attention_mask.float()
    denom = step_weights.sum().clamp_min(1.0)
    surrogate = (surrogate_per_step * step_weights).sum() / denom
    mse = (mse_per_step * step_weights).sum() / denom
    distribution = (distribution_per_step * step_weights).sum() / denom
    entropy_value = (entropy * step_weights).sum() / denom
    entropy_penalty_value = (entropy_penalty * step_weights).sum() / denom

    loss = (
        float(loss_config.get("surrogate", 0.2)) * surrogate
        + float(loss_config.get("distribution", 0.8)) * distribution
        + float(loss_config.get("entropy", 0.01)) * entropy_penalty_value
    )
    return {
        "loss": loss,
        "surrogate_loss": surrogate,
        "mse_loss": mse,
        "distribution_loss": distribution,
        "entropy": entropy_value,
        "entropy_penalty": entropy_penalty_value,
    }


def build_masked_dataloaders(dataset: MaskedTrajectoryDataset, train_config: dict[str, Any], seed: int) -> tuple[DataLoader, DataLoader]:
    val_fraction = float(train_config.get("validation_fraction", 0.2))
    train_indices = []
    val_indices = []
    by_traj: dict[int, list[tuple[int, int]]] = {}
    for sample_position, (trajectory_index, end_step) in enumerate(dataset.samples):
        by_traj.setdefault(trajectory_index, []).append((sample_position, end_step))
    for trajectory_index, samples in sorted(by_traj.items()):
        samples = sorted(samples, key=lambda item: item[1])
        val_size = max(1, int(len(samples) * val_fraction))
        split = max(1, len(samples) - val_size)
        train_indices.extend(position for position, _ in samples[:split])
        val_indices.extend(position for position, _ in samples[split:])

    kwargs = {"batch_size": int(train_config["batch_size"]), "num_workers": int(train_config.get("num_workers", 0))}
    generator = torch.Generator().manual_seed(int(seed))
    train_loader = DataLoader(Subset(dataset, train_indices), shuffle=True, generator=generator, **kwargs)
    val_loader = DataLoader(Subset(dataset, val_indices), shuffle=False, **kwargs)
    return train_loader, val_loader


def _predict(model: nn.Module, batch: dict[str, torch.Tensor], use_lambda: bool) -> torch.Tensor:
    if use_lambda:
        return model(
            states=batch["states"],
            prev_actions=batch["prev_actions"],
            returns_to_go=batch["returns_to_go"],
            timesteps=batch["timesteps"],
            attention_mask=batch["attention_mask"],
            action_mask=batch["action_mask"],
            lambdas=batch["lambdas"],
        )
    return model(
        states=batch["states"],
        actions=batch["actions"],
        returns_to_go=batch["returns_to_go"],
        timesteps=batch["timesteps"],
        attention_mask=batch["attention_mask"],
        action_mask=batch["action_mask"],
    )


@torch.no_grad()
def evaluate_loss(model: nn.Module, loader: DataLoader, train_config: dict[str, Any], device: torch.device, use_lambda: bool) -> dict[str, float]:
    model.eval()
    rows = []
    for batch in loader:
        batch = {key: value.to(device) for key, value in batch.items()}
        predictions = _predict(model, batch, use_lambda=use_lambda)
        components = masked_action_loss_components(
            predictions=predictions,
            targets=batch["actions"],
            attention_mask=batch["attention_mask"],
            action_mask=batch["action_mask"],
            loss_config=train_config["loss_weights"],
        )
        rows.append({key: float(value.item()) for key, value in components.items()})
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def train_masked_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_config: dict[str, Any],
    device: torch.device,
    use_lambda: bool,
) -> tuple[nn.Module, list[dict[str, float]]]:
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config.get("weight_decay", 5e-4)),
    )
    best_state = deepcopy(model.state_dict())
    best_val = float("inf")
    history = []
    final_epoch = int(train_config["epochs"])

    initial = evaluate_loss(model, val_loader, train_config, device, use_lambda)
    history.append({"epoch": 0, "train_loss": np.nan, "val_loss": initial["loss"], **{f"val_{k}": v for k, v in initial.items()}})

    for epoch in range(1, final_epoch + 1):
        model.train()
        train_rows = []
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            predictions = _predict(model, batch, use_lambda=use_lambda)
            components = masked_action_loss_components(
                predictions=predictions,
                targets=batch["actions"],
                attention_mask=batch["attention_mask"],
                action_mask=batch["action_mask"],
                loss_config=train_config["loss_weights"],
            )
            components["loss"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(train_config.get("grad_clip_norm", 1.0)))
            optimizer.step()
            train_rows.append({key: float(value.item()) for key, value in components.items()})

        train_metrics = {key: float(np.mean([row[key] for row in train_rows])) for key in train_rows[0]}
        val_metrics = evaluate_loss(model, val_loader, train_config, device, use_lambda)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        history.append(row)
        if row["val_loss"] < best_val:
            best_val = row["val_loss"]
            best_state = deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    return model, history


def _prepare_context(
    states_history: list[np.ndarray],
    actions_history: list[np.ndarray],
    rtg_history: list[float],
    mask_history: list[np.ndarray],
    normalizer: MaskedNormalizer,
    context_length: int,
    device: torch.device,
    lambda_value: float | None,
) -> dict[str, torch.Tensor]:
    seq_len = min(len(states_history), context_length)
    start = len(states_history) - seq_len
    states = np.asarray(states_history[start:], dtype=np.float32)
    masks = np.asarray(mask_history[start:], dtype=np.float32)
    rtg = np.asarray(rtg_history[start:], dtype=np.float32).reshape(-1, 1)
    timesteps = np.arange(start, start + seq_len, dtype=np.int64)
    action_dim = masks.shape[1]

    actions = []
    prev_actions = []
    for global_index in range(start, start + seq_len):
        if global_index < len(actions_history):
            actions.append(actions_history[global_index])
        else:
            actions.append(np.zeros(action_dim, dtype=np.float32))
        if global_index == 0 or global_index - 1 >= len(actions_history):
            prev_actions.append(np.zeros(action_dim, dtype=np.float32))
        else:
            prev_actions.append(actions_history[global_index - 1])

    states = (states - normalizer.state_mean) / normalizer.state_std
    rtg = (rtg - normalizer.rtg_mean) / normalizer.rtg_std
    tensors = {
        "states": states,
        "actions": np.asarray(actions, dtype=np.float32),
        "prev_actions": np.asarray(prev_actions, dtype=np.float32),
        "returns_to_go": rtg.astype(np.float32),
        "timesteps": timesteps,
        "attention_mask": np.ones(seq_len, dtype=np.float32),
        "action_mask": masks,
    }
    if lambda_value is not None:
        lambdas = np.full((seq_len, 1), float(lambda_value), dtype=np.float32)
        lambdas = (transform_lambda_values(lambdas) - normalizer.lambda_mean) / normalizer.lambda_std
        tensors["lambdas"] = lambdas.astype(np.float32)
    return {key: torch.tensor(value, device=device).unsqueeze(0) for key, value in tensors.items()}


@torch.no_grad()
def backtest_masked_model(
    model: nn.Module,
    bundle: dict[str, Any],
    normalizer: MaskedNormalizer,
    config: dict[str, Any],
    start_date: str,
    end_date: str,
    device: torch.device,
    model_name: str,
    family: str,
    lambda_value: float | None,
) -> dict[str, Any]:
    dates = pd.DatetimeIndex(bundle["dates"])
    date_mask = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    indices = np.flatnonzero(date_mask)
    target_rtg = float(config["backtest"].get("target_wealth_multiple", 1.3)) - 1.0
    context_length = int(config["model"]["context_length"])

    model.eval()
    states_history = []
    actions_history = []
    masks_history = []
    rtg_history = []
    returns = []
    weights = []
    remaining_rtg = target_rtg

    for local_index, idx in enumerate(indices):
        states_history.append(bundle["states"][idx])
        masks_history.append(bundle["tradable_mask"][idx])
        rtg_history.append(float(remaining_rtg))
        context = _prepare_context(
            states_history=states_history,
            actions_history=actions_history,
            rtg_history=rtg_history,
            mask_history=masks_history,
            normalizer=normalizer,
            context_length=context_length,
            device=device,
            lambda_value=lambda_value,
        )
        if lambda_value is None:
            predicted = model(
                states=context["states"],
                actions=context["actions"],
                returns_to_go=context["returns_to_go"],
                timesteps=context["timesteps"],
                attention_mask=context["attention_mask"],
                action_mask=context["action_mask"],
            )
        else:
            predicted = model(
                states=context["states"],
                prev_actions=context["prev_actions"],
                returns_to_go=context["returns_to_go"],
                timesteps=context["timesteps"],
                attention_mask=context["attention_mask"],
                action_mask=context["action_mask"],
                lambdas=context["lambdas"],
            )
        action = predicted[0, -1].detach().cpu().numpy().astype(np.float32)
        reward = float(np.dot(action, bundle["forward_returns"][idx]))
        returns.append(reward)
        weights.append(action)
        actions_history.append(action.copy())
        remaining_rtg -= reward

    index = dates[indices]
    return {
        "model_name": model_name,
        "family": family,
        "lambda_value": lambda_value,
        "daily_returns": pd.Series(returns, index=index, name=model_name),
        "weights": pd.DataFrame(weights, index=index, columns=bundle["permnos"]),
    }


def backtest_reference_strategy(
    strategy_name: str,
    variant: dict[str, Any],
    bundle: dict[str, Any],
    config: dict[str, Any],
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    dates = pd.DatetimeIndex(bundle["dates"])
    date_mask = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    indices = np.flatnonzero(date_mask)
    sliced = {**bundle}
    for key in ["dates", "states", "returns", "forward_returns", "prices", "tradable_mask"]:
        sliced[key] = bundle[key][indices] if key != "dates" else dates[indices]
    windows = []
    for key in ["lookback", "window"]:
        if key in variant:
            windows.append(int(variant[key]))
    rolling = _rolling_arrays(sliced, windows or [60, 120])
    weights = _weights_for_strategy(strategy_name, variant, sliced, rolling)
    rewards = np.sum(weights * sliced["forward_returns"], axis=1)
    return {
        "model_name": strategy_name,
        "family": "benchmark",
        "lambda_value": np.nan,
        "daily_returns": pd.Series(rewards, index=sliced["dates"], name=strategy_name),
        "weights": pd.DataFrame(weights, index=sliced["dates"], columns=bundle["permnos"]),
    }


def results_to_tables(results: list[dict[str, Any]]) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics_rows = []
    policy_rows = []
    for result in results:
        metrics_rows.append(
            {
                "model_name": result["model_name"],
                "family": result["family"],
                "lambda_value": result["lambda_value"],
                **compute_performance_metrics(result["daily_returns"]),
            }
        )
        policy_rows.append(
            {
                "model_name": result["model_name"],
                "family": result["family"],
                "lambda_value": result["lambda_value"],
                **compute_policy_diagnostics(result["weights"]),
            }
        )
    metrics = pd.DataFrame(metrics_rows).sort_values(["family", "lambda_value", "model_name"], na_position="last")
    policy = pd.DataFrame(policy_rows).sort_values(["family", "lambda_value", "model_name"], na_position="last")
    return metrics, policy


def yearly_metrics_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for result in results:
        returns = result["daily_returns"]
        for year, year_returns in returns.groupby(returns.index.year):
            rows.append(
                {
                    "model_name": result["model_name"],
                    "family": result["family"],
                    "lambda_value": result["lambda_value"],
                    "year": int(year),
                    **compute_performance_metrics(year_returns),
                }
            )
    return pd.DataFrame(rows)


def aggregate_table(frame: pd.DataFrame) -> pd.DataFrame:
    keys = ["model_name", "family", "lambda_value"]
    metric_columns = [column for column in frame.columns if column not in {"seed", *keys}]
    grouped = frame.groupby(keys, dropna=False)[metric_columns].agg(["mean", "std"]).reset_index()
    grouped.columns = [
        "_".join(str(part) for part in column if str(part)) if isinstance(column, tuple) else str(column)
        for column in grouped.columns
    ]
    return grouped.rename(columns={"model_name_": "model_name", "family_": "family", "lambda_value_": "lambda_value"})


def lambda_monotonicity(summary_metrics: pd.DataFrame, summary_policy: pd.DataFrame) -> pd.DataFrame:
    merged = summary_metrics.merge(summary_policy, on=["model_name", "family", "lambda_value"], how="left")
    lambdas = merged[merged["family"] == "lambda_dt"].copy()
    rows = []
    if lambdas.empty:
        return pd.DataFrame()
    for column in [
        "annualized_return_mean",
        "annualized_volatility_mean",
        "downside_deviation_mean",
        "max_drawdown_mean",
        "sharpe_mean",
        "avg_effective_assets_mean",
        "avg_top10_mass_mean",
        "avg_turnover_mean",
    ]:
        if column in lambdas.columns:
            rows.append(
                {
                    "metric": column,
                    "spearman_corr_with_lambda": float(lambdas["lambda_value"].corr(lambdas[column], method="spearman")),
                }
            )
    return pd.DataFrame(rows)


def run_masked_full_universe_experiment(config: dict[str, Any], experiment_name: str, model_type: str) -> dict[str, Any]:
    set_seed(int(config["seed"]))
    device = resolve_device(str(config["train"].get("device", "auto")))
    full_bundle = load_or_build_full_universe_bundle(config)
    trajectories, train_bundle = generate_masked_trajectories(
        bundle=full_bundle,
        config=config["trajectories"],
        start_date=config["data"]["start_date"],
        end_date=config["split"]["train_end_date"],
    )
    dataset = MaskedTrajectoryDataset(
        states=train_bundle["states"],
        trajectories=trajectories,
        context_length=int(config["model"]["context_length"]),
        sample_stride=int(config["dataset"].get("sample_stride", 8)),
    )
    train_loader, val_loader = build_masked_dataloaders(dataset, config["train"], int(config["seed"]))

    if model_type == "standard":
        model = MaskedDecisionTransformer(dataset.state_dim, dataset.action_dim, config["model"])
        use_lambda = False
    else:
        model = MaskedLambdaDecisionTransformer(
            dataset.state_dim,
            dataset.action_dim,
            config["model"],
            conditioning=str(config["model"].get("lambda_conditioning", "token")).lower(),
        )
        use_lambda = True

    model, history = train_masked_model(model, train_loader, val_loader, config["train"], device, use_lambda)

    results = []
    if model_type == "standard":
        results.append(
            backtest_masked_model(
                model=model,
                bundle=full_bundle,
                normalizer=dataset.normalizer,
                config=config,
                start_date=config["split"]["test_start_date"],
                end_date=config["data"]["end_date"],
                device=device,
                model_name="standard_dt_masked",
                family="standard_dt",
                lambda_value=None,
            )
        )
    else:
        for lambda_value in config["backtest"]["lambda_values"]:
            results.append(
                backtest_masked_model(
                    model=model,
                    bundle=full_bundle,
                    normalizer=dataset.normalizer,
                    config=config,
                    start_date=config["split"]["test_start_date"],
                    end_date=config["data"]["end_date"],
                    device=device,
                    model_name=f"lambda_dt_{lambda_value}",
                    family="lambda_dt",
                    lambda_value=float(lambda_value),
                )
            )

    benchmark_variants = {
        "equal_weight": {},
        "buy_and_hold": {"lookback": 60},
        "momentum": {"lookback": 60, "top_k": 150},
        "minimum_variance": {"window": 120, "top_k": 100},
        "mean_variance": {"window": 120, "top_k": 100, "risk_aversion": 4.0},
        "risk_parity": {"window": 60, "power": 1.0},
        "low_volatility": {"window": 60, "power": 2.0},
    }
    for strategy_name in config["backtest"]["benchmark_strategies"]:
        results.append(
            backtest_reference_strategy(
                strategy_name=strategy_name,
                variant=benchmark_variants[strategy_name],
                bundle=full_bundle,
                config=config,
                start_date=config["split"]["test_start_date"],
                end_date=config["data"]["end_date"],
            )
        )

    metrics, policy = results_to_tables(results)
    yearly = yearly_metrics_table(results)
    return {
        "experiment_name": experiment_name,
        "config": deepcopy(config),
        "bundle": full_bundle,
        "train_bundle": train_bundle,
        "trajectories": trajectories,
        "dataset": dataset,
        "train_loader": train_loader,
        "val_loader": val_loader,
        "model": model,
        "history": history,
        "metrics": metrics,
        "policy_diagnostics": policy,
        "yearly_metrics": yearly,
        "backtest_results": results,
        "device": str(device),
    }


def _config_for_seed(config: dict[str, Any], seed: int) -> dict[str, Any]:
    seeded = deepcopy(config)
    seeded["seed"] = int(seed)
    return seeded


def run_masked_full_universe_study(config: dict[str, Any], experiment_name: str, model_type: str) -> dict[str, Any]:
    study_config = config["study"]
    seed_runs = {}
    all_metrics = []
    all_policy = []
    all_yearly = []
    for seed in study_config["seeds"]:
        run = run_masked_full_universe_experiment(_config_for_seed(config, int(seed)), experiment_name, model_type)
        seed_runs[int(seed)] = run
        metrics = run["metrics"].copy()
        metrics.insert(0, "seed", int(seed))
        policy = run["policy_diagnostics"].copy()
        policy.insert(0, "seed", int(seed))
        yearly = run["yearly_metrics"].copy()
        yearly.insert(0, "seed", int(seed))
        all_metrics.append(metrics)
        all_policy.append(policy)
        all_yearly.append(yearly)

    all_metrics_frame = pd.concat(all_metrics, ignore_index=True)
    all_policy_frame = pd.concat(all_policy, ignore_index=True)
    all_yearly_frame = pd.concat(all_yearly, ignore_index=True)
    summary_metrics = aggregate_table(all_metrics_frame)
    summary_policy = aggregate_table(all_policy_frame)
    monotonicity = lambda_monotonicity(summary_metrics, summary_policy)

    output_dir = None
    if study_config.get("save_outputs", True):
        output_dir = ensure_dir(Path(study_config.get("output_dir", "data/outputs/lambda_dt_full_universe_masked")) / study_config["run_name"])
        all_metrics_frame.to_csv(output_dir / "all_metrics.csv", index=False)
        summary_metrics.to_csv(output_dir / "summary_metrics.csv", index=False)
        all_policy_frame.to_csv(output_dir / "all_policy_diagnostics.csv", index=False)
        summary_policy.to_csv(output_dir / "summary_policy_diagnostics.csv", index=False)
        all_yearly_frame.to_csv(output_dir / "yearly_metrics.csv", index=False)
        monotonicity.to_csv(output_dir / "lambda_monotonicity.csv", index=False)
        with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
        for seed, run in seed_runs.items():
            seed_dir = ensure_dir(output_dir / f"seed_{seed}")
            pd.DataFrame(run["history"]).to_csv(seed_dir / "training_history.csv", index=False)
            returns = pd.concat([result["daily_returns"].rename(result["model_name"]) for result in run["backtest_results"]], axis=1)
            returns.to_csv(seed_dir / "backtest_returns.csv")

    return {
        "experiment_name": experiment_name,
        "config": deepcopy(config),
        "seed_runs": seed_runs,
        "all_metrics": all_metrics_frame,
        "summary_metrics": summary_metrics,
        "all_policy_diagnostics": all_policy_frame,
        "summary_policy_diagnostics": summary_policy,
        "yearly_metrics": all_yearly_frame,
        "lambda_monotonicity": monotonicity,
        "output_dir": output_dir,
    }


def full_universe_history_summary(study: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for seed, run in study["seed_runs"].items():
        history = pd.DataFrame(run["history"])
        best = history.loc[history["val_loss"].idxmin()]
        rows.append(
            {
                "experiment": study["experiment_name"],
                "seed": seed,
                "epochs_run": int(history["epoch"].max()),
                "best_epoch": int(best["epoch"]),
                "best_val_loss": float(best["val_loss"]),
                "final_val_loss": float(history["val_loss"].iloc[-1]),
                "train_windows": len(run["train_loader"].dataset),
                "val_windows": len(run["val_loader"].dataset),
                "batches_per_epoch": len(run["train_loader"]),
                "assets": run["dataset"].action_dim,
                "state_dim": run["dataset"].state_dim,
                "trajectories": len(run["trajectories"]),
            }
        )
    return pd.DataFrame(rows)


def plot_full_universe_lambda_frontier(studies: dict[str, dict[str, Any]]) -> None:
    figure, axes = plt.subplots(1, 4, figsize=(22, 4))
    for name, study in studies.items():
        summary = study["summary_metrics"]
        lambdas = summary[summary["family"] == "lambda_dt"].sort_values("lambda_value")
        if lambdas.empty:
            continue
        axes[0].plot(lambdas["lambda_value"], lambdas["annualized_return_mean"], marker="o", label=name)
        axes[1].plot(lambdas["lambda_value"], lambdas["annualized_volatility_mean"], marker="o", label=name)
        axes[2].plot(lambdas["lambda_value"], lambdas["max_drawdown_mean"], marker="o", label=name)
        policy = study["summary_policy_diagnostics"]
        lambda_policy = policy[policy["family"] == "lambda_dt"].sort_values("lambda_value")
        if not lambda_policy.empty:
            axes[3].plot(lambda_policy["lambda_value"], lambda_policy["avg_effective_assets_mean"], marker="o", label=name)
    axes[0].set_title("Return vs lambda")
    axes[1].set_title("Volatility vs lambda")
    axes[2].set_title("Max Drawdown vs lambda")
    axes[3].set_title("Effective Assets vs lambda")
    for axis in axes:
        axis.set_xlabel("lambda")
        axis.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_full_universe_risk_return(studies: dict[str, dict[str, Any]]) -> None:
    figure, axis = plt.subplots(figsize=(9, 6))
    for name, study in studies.items():
        summary = study["summary_metrics"]
        for family, marker in [("benchmark", "x"), ("standard_dt", "s"), ("lambda_dt", "o")]:
            subset = summary[summary["family"] == family]
            if subset.empty:
                continue
            axis.scatter(
                subset["annualized_volatility_mean"],
                subset["annualized_return_mean"],
                marker=marker,
                label=f"{name}: {family}",
                alpha=0.8,
            )
    axis.set_xlabel("Annualized volatility")
    axis.set_ylabel("Annualized return")
    axis.set_title("Full-Universe Masked Risk/Return")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=7)
    plt.tight_layout()
    plt.show()

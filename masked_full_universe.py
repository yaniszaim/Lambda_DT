from __future__ import annotations

from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable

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


def _as_list_default(config: dict[str, Any], plural: str, singular: str, default: list[Any]) -> list[Any]:
    if plural in config:
        return list(config[plural])
    if singular in config:
        return [config[singular]]
    return list(default)


def _strategy_variants(strategy_name: str, config: dict[str, Any]) -> list[dict[str, Any]]:
    expanded = bool(config.get("expanded_strategy_variants", False))
    if strategy_name == "equal_weight":
        return [{}]
    if strategy_name == "buy_and_hold":
        return [{"lookback": lookback} for lookback in _as_list(config, "buy_and_hold_lookbacks", "buy_and_hold_lookback")]
    if strategy_name == "momentum":
        if not expanded:
            return [{"lookback": lookback} for lookback in _as_list(config, "momentum_lookbacks", "momentum_lookback")]
        return [
            {"lookback": lookback, "top_k": top_k, "temperature": temperature}
            for lookback in _as_list_default(config, "momentum_lookbacks", "momentum_lookback", [20, 60, 120])
            for top_k in _as_list_default(config, "momentum_top_ks", "momentum_top_k", [100, 200])
            for temperature in config.get("momentum_temperatures", [6.0])
        ]
    if strategy_name == "minimum_variance":
        if not expanded:
            return [
                {"window": window, "top_k": top_k}
                for window in _as_list(config, "minimum_variance_windows", "minimum_variance_window")
                for top_k in _as_list(config, "minimum_variance_top_ks", "minimum_variance_top_k")
            ]
        return [
            {"window": window, "top_k": top_k}
            for window in _as_list_default(config, "minimum_variance_windows", "minimum_variance_window", [60, 120])
            for top_k in _as_list_default(config, "minimum_variance_top_ks", "minimum_variance_top_k", [100, 200])
        ]
    if strategy_name == "mean_variance":
        if not expanded:
            return [
                {"window": window, "top_k": top_k, "risk_aversion": risk_aversion}
                for window in _as_list(config, "mean_variance_windows", "mean_variance_window")
                for top_k in _as_list(config, "mean_variance_top_ks", "mean_variance_top_k")
                for risk_aversion in config.get("mean_variance_risk_aversions", [4.0])
            ]
        return [
            {"window": window, "top_k": top_k, "risk_aversion": risk_aversion}
            for window in _as_list_default(config, "mean_variance_windows", "mean_variance_window", [60, 120])
            for top_k in _as_list_default(config, "mean_variance_top_ks", "mean_variance_top_k", [100, 200])
            for risk_aversion in config.get("mean_variance_risk_aversions", [4.0])
        ]
    if strategy_name == "risk_parity":
        if not expanded:
            return [
                {"window": window, "power": power}
                for window in _as_list(config, "risk_windows", "risk_window")
                for power in config.get("risk_parity_powers", [1.0])
            ]
        return [
            {"window": window, "power": power, "top_k": top_k}
            for window in _as_list_default(config, "risk_windows", "risk_window", [60, 120])
            for power in config.get("risk_parity_powers", [1.0])
            for top_k in config.get("risk_parity_top_ks", [None])
        ]
    if strategy_name == "low_volatility":
        if not expanded:
            return [
                {"window": window, "power": power}
                for window in _as_list(config, "risk_windows", "risk_window")
                for power in config.get("low_volatility_powers", [2.0])
            ]
        return [
            {"window": window, "power": power, "top_k": top_k}
            for window in _as_list_default(config, "risk_windows", "risk_window", [60, 120])
            for power in config.get("low_volatility_powers", [2.0])
            for top_k in config.get("low_volatility_top_ks", [None])
        ]
    if strategy_name == "quality":
        return [
            {"window": window, "top_k": top_k}
            for window in config.get("quality_windows", [60, 120])
            for top_k in config.get("factor_top_ks", [100, 200])
        ]
    if strategy_name == "value":
        return [
            {"lookback": lookback, "top_k": top_k}
            for lookback in config.get("value_lookbacks", [120, 252])
            for top_k in config.get("factor_top_ks", [100, 200])
        ]
    if strategy_name == "size":
        return [
            {"top_k": top_k, "price_power": price_power}
            for top_k in config.get("factor_top_ks", [100, 200])
            for price_power in config.get("size_price_powers", [0.5, 1.0])
        ]
    if strategy_name == "low_beta":
        return [
            {"window": window, "top_k": top_k}
            for window in config.get("beta_windows", [60, 120])
            for top_k in config.get("factor_top_ks", [100, 200])
        ]
    if strategy_name == "high_dividend":
        return [
            {"window": window, "top_k": top_k}
            for window in config.get("dividend_proxy_windows", [60, 120])
            for top_k in config.get("factor_top_ks", [100, 200])
        ]
    if strategy_name == "earnings_momentum":
        return [
            {"short_window": short_window, "long_window": long_window, "top_k": top_k}
            for short_window in config.get("earnings_short_windows", [20, 60])
            for long_window in config.get("earnings_long_windows", [120, 252])
            if int(short_window) < int(long_window)
            for top_k in config.get("factor_top_ks", [100, 200])
        ]
    if strategy_name == "sector_momentum":
        return [
            {"lookback": lookback, "top_k": top_k, "groups": groups}
            for lookback in config.get("sector_momentum_lookbacks", [60, 120])
            for top_k in config.get("factor_top_ks", [100, 200])
            for groups in config.get("sector_proxy_group_counts", [11])
        ]
    if strategy_name == "random_top_k":
        return [
            {"rebalance": rebalance, "top_k": top_k, "copy": copy}
            for rebalance in config.get("stochastic_rebalance_days", [5, 21, 63])
            for top_k in config.get("stochastic_top_ks", [50, 100, 200])
            for copy in range(int(config.get("stochastic_copies", 3)))
        ]
    if strategy_name == "dirichlet":
        return [
            {"rebalance": rebalance, "alpha": alpha, "copy": copy}
            for rebalance in config.get("stochastic_rebalance_days", [21, 63])
            for alpha in config.get("dirichlet_alphas", [0.3, 1.0])
            for copy in range(int(config.get("stochastic_copies", 3)))
        ]
    if strategy_name == "bootstrapped_momentum":
        return [
            {"lookback": lookback, "top_k": top_k, "noise": noise, "copy": copy}
            for lookback in config.get("momentum_lookbacks", [20, 60, 120])
            for top_k in config.get("stochastic_top_ks", [50, 100, 200])
            for noise in config.get("momentum_noise_levels", [0.25, 0.5])
            for copy in range(int(config.get("bootstrap_copies", 2)))
        ]
    if strategy_name == "noisy_mean_variance":
        return [
            {"window": window, "top_k": top_k, "risk_aversion": risk_aversion, "noise": noise, "copy": copy}
            for window in config.get("mean_variance_windows", [60, 120])
            for top_k in config.get("mean_variance_top_ks", [100, 200])
            for risk_aversion in config.get("mean_variance_risk_aversions", [2.0, 4.0, 8.0])
            for noise in config.get("mean_variance_noise_levels", [0.25])
            for copy in range(int(config.get("noisy_mean_variance_copies", 1)))
        ]
    if strategy_name == "mean_cvar":
        return [
            {"window": window, "top_k": top_k, "risk_aversion": risk_aversion, "alpha": alpha}
            for window in config.get("cvar_windows", [60, 120])
            for top_k in config.get("cvar_top_ks", [100, 200])
            for risk_aversion in config.get("cvar_risk_aversions", [1.0, 2.0, 4.0])
            for alpha in config.get("cvar_alphas", [0.05])
        ]
    if strategy_name == "drawdown_constrained":
        return [
            {"window": window, "top_k": top_k, "penalty": penalty}
            for window in config.get("drawdown_windows", [60, 120])
            for top_k in config.get("drawdown_top_ks", [100, 200])
            for penalty in config.get("drawdown_penalties", [1.0, 2.0])
        ]
    if strategy_name == "vol_targeted":
        return [
            {"window": window, "target_vol": target_vol, "top_k": top_k}
            for window in config.get("vol_target_windows", [60, 120])
            for target_vol in config.get("target_vols", [0.10, 0.15, 0.20])
            for top_k in config.get("vol_target_top_ks", [None, 200])
        ]
    if strategy_name == "turnover_constrained":
        return [
            {"base": base, "window": window, "top_k": top_k, "max_turnover": max_turnover}
            for base in config.get("turnover_bases", ["momentum", "minimum_variance", "mean_variance"])
            for window in config.get("turnover_windows", [60, 120])
            for top_k in config.get("turnover_top_ks", [100, 200])
            for max_turnover in config.get("max_turnovers", [0.05, 0.10])
        ]
    if strategy_name == "crisis_defensive":
        return [
            {"window": window, "top_k": top_k, "vol_threshold": vol_threshold}
            for window in config.get("regime_windows", [60, 120])
            for top_k in config.get("regime_top_ks", [100, 200])
            for vol_threshold in config.get("crisis_vol_thresholds", [0.20, 0.25])
        ]
    if strategy_name == "bull_market_momentum":
        return [
            {"lookback": lookback, "top_k": top_k}
            for lookback in config.get("regime_momentum_lookbacks", [60, 120])
            for top_k in config.get("regime_top_ks", [100, 200])
        ]
    if strategy_name == "inflation_sensitive":
        return [
            {"lookback": lookback, "top_k": top_k, "groups": groups}
            for lookback in config.get("macro_proxy_lookbacks", [60, 120])
            for top_k in config.get("macro_proxy_top_ks", [100, 200])
            for groups in config.get("macro_proxy_group_counts", [5])
        ]
    if strategy_name == "rate_sensitive":
        return [
            {"window": window, "top_k": top_k, "groups": groups}
            for window in config.get("macro_proxy_windows", [60, 120])
            for top_k in config.get("macro_proxy_top_ks", [100, 200])
            for groups in config.get("macro_proxy_group_counts", [5])
        ]
    return [{}]


def _variant_suffix(variant: dict[str, Any]) -> str:
    if not variant:
        return ""
    return "_" + "_".join(f"{key}-{value:g}" if isinstance(value, float) else f"{key}-{value}" for key, value in sorted(variant.items()))


def _stable_seed(*values: Any) -> int:
    payload = json.dumps(values, sort_keys=True, default=str)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8], 16)


def _asset_groups(permnos: list[str], groups: int) -> np.ndarray:
    numeric = np.asarray([int(float(value)) for value in permnos], dtype=np.int64)
    return np.mod(numeric, max(1, int(groups)))


def _group_mean_scores(scores: np.ndarray, mask: np.ndarray, group_ids: np.ndarray) -> np.ndarray:
    out = np.zeros_like(scores, dtype=np.float32)
    for group in np.unique(group_ids):
        group_assets = group_ids == group
        if not group_assets.any():
            continue
        values = scores[:, group_assets]
        valid = mask[:, group_assets] > 0.5
        denom = valid.sum(axis=1).clip(min=1)
        group_score = np.where(valid, values, 0.0).sum(axis=1) / denom
        out[:, group_assets] = group_score[:, None]
    return out


def _rolling_cvar_loss(returns: np.ndarray, mask: np.ndarray, window: int, alpha: float) -> np.ndarray:
    frame = pd.DataFrame(np.where(mask > 0.5, returns, np.nan))
    min_periods = max(10, int(window) // 2)

    def downside_tail(values: np.ndarray) -> float:
        values = values[np.isfinite(values)]
        if len(values) == 0:
            return 0.0
        cutoff = np.quantile(values, float(alpha))
        tail = values[values <= cutoff]
        return float(abs(tail.mean())) if len(tail) else 0.0

    return frame.rolling(int(window), min_periods=min_periods).apply(downside_tail, raw=True).fillna(0.0).to_numpy(dtype=np.float32)


def _rolling_drawdown_loss(returns: np.ndarray, mask: np.ndarray, window: int) -> np.ndarray:
    clipped = np.clip(np.where(mask > 0.5, returns, 0.0), -0.95, 5.0)
    wealth = pd.DataFrame(np.cumprod(1.0 + clipped, axis=0))
    min_periods = max(10, int(window) // 2)

    def max_drawdown(values: np.ndarray) -> float:
        values = values[np.isfinite(values)]
        if len(values) == 0:
            return 0.0
        running_max = np.maximum.accumulate(values)
        drawdown = values / np.clip(running_max, 1e-8, None) - 1.0
        return float(abs(drawdown.min()))

    out = wealth.rolling(int(window), min_periods=min_periods).apply(max_drawdown, raw=True).fillna(0.0).to_numpy(dtype=np.float32)
    return np.where(mask > 0.5, out, 0.0).astype(np.float32)


def _rolling_beta_loss(returns: np.ndarray, mask: np.ndarray, window: int) -> np.ndarray:
    masked_returns = np.where(mask > 0.5, returns, np.nan)
    market = np.nanmean(masked_returns, axis=1)
    market = np.nan_to_num(market, nan=0.0)
    market_frame = pd.Series(market)
    market_mean = market_frame.rolling(int(window), min_periods=max(10, int(window) // 2)).mean()
    market_var = market_frame.rolling(int(window), min_periods=max(10, int(window) // 2)).var().replace(0.0, np.nan)
    betas = np.zeros_like(returns, dtype=np.float32)
    for asset_index in range(returns.shape[1]):
        series = pd.Series(np.where(mask[:, asset_index] > 0.5, returns[:, asset_index], np.nan))
        mean = series.rolling(int(window), min_periods=max(10, int(window) // 2)).mean()
        covariance = ((series - mean) * (market_frame - market_mean)).rolling(
            int(window), min_periods=max(10, int(window) // 2)
        ).mean()
        betas[:, asset_index] = (covariance / market_var).fillna(0.0).abs().to_numpy(dtype=np.float32)
    return np.where(mask > 0.5, betas, 0.0).astype(np.float32)


def _smooth_to_turnover(targets: np.ndarray, mask: np.ndarray, max_turnover: float) -> np.ndarray:
    weights = np.zeros_like(targets, dtype=np.float32)
    for step in range(targets.shape[0]):
        if step == 0:
            weights[step] = _normalize_masked(targets[step], mask[step])
            continue
        previous = _normalize_masked(weights[step - 1], mask[step])
        target = _normalize_masked(targets[step], mask[step])
        turnover = 0.5 * np.abs(target - previous).sum()
        if turnover > max(float(max_turnover), 1e-8):
            blend = max(float(max_turnover), 1e-8) / turnover
            target = previous + blend * (target - previous)
        weights[step] = _normalize_masked(target, mask[step])
    return weights


def _optional_int(value: Any, default: int | None = None) -> int | None:
    if value is None:
        return default
    if isinstance(value, float) and np.isnan(value):
        return default
    return int(value)


def _weights_for_strategy(
    strategy_name: str,
    variant: dict[str, Any],
    bundle: dict[str, Any],
    rolling: dict[int, dict[str, np.ndarray]],
) -> np.ndarray:
    returns = bundle["returns"]
    mask = bundle["tradable_mask"]
    prices = bundle.get("prices", np.ones_like(returns, dtype=np.float32))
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
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        temperature = float(variant.get("temperature", 8.0))
        for step in range(n_steps):
            weights[step] = _softmax_masked(rolling[lookback]["momentum"][step], mask[step], temperature=temperature, top_k=top_k)
        return weights

    if strategy_name == "minimum_variance":
        window = int(variant.get("window", 120))
        top_k = _optional_int(variant.get("top_k", 100), default=100)
        variance = np.square(rolling[window]["std"]) * 252.0
        raw = 1.0 / np.clip(variance, 1e-8, None)
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "mean_variance":
        window = int(variant.get("window", 120))
        top_k = _optional_int(variant.get("top_k", 100), default=100)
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
        top_k = _optional_int(variant.get("top_k"), default=None)
        raw = 1.0 / np.clip(rolling[window]["std"], 1e-6, None) ** power
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "quality":
        window = int(variant.get("window", 120))
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        mu = rolling[window]["mean"] * 252.0
        vol = rolling[window]["std"] * math.sqrt(252.0)
        momentum = rolling[window]["momentum"]
        raw = np.clip(mu, 0.0, None) / np.clip(vol, 1e-6, None) + 0.25 * np.clip(momentum, 0.0, None)
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "value":
        lookback = int(variant.get("lookback", 252))
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        raw = np.clip(-rolling[lookback]["momentum"], 0.0, None)
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "size":
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        price_power = float(variant.get("price_power", 1.0))
        raw = 1.0 / np.clip(prices, 1e-3, None) ** price_power
        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "low_beta":
        window = int(variant.get("window", 120))
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        cache = rolling.setdefault("__cache__", {})
        cache_key = ("beta_loss", window)
        if cache_key not in cache:
            cache[cache_key] = _rolling_beta_loss(returns, mask, window)
        beta_loss = cache[cache_key]
        raw = 1.0 / np.clip(beta_loss, 0.05, None)
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "high_dividend":
        window = int(variant.get("window", 120))
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        vol = rolling[window]["std"] * math.sqrt(252.0)
        stability = 1.0 / np.clip(vol, 1e-6, None)
        positive_income_proxy = np.clip(rolling[window]["mean"] * 252.0, 0.0, None)
        raw = stability + 0.5 * positive_income_proxy
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "earnings_momentum":
        short_window = int(variant.get("short_window", 60))
        long_window = int(variant.get("long_window", 252))
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        raw = np.clip(rolling[short_window]["momentum"] - rolling[long_window]["momentum"], 0.0, None)
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "sector_momentum":
        lookback = int(variant.get("lookback", 120))
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        group_ids = _asset_groups(bundle["permnos"], int(variant.get("groups", 11)))
        group_scores = _group_mean_scores(rolling[lookback]["momentum"], mask, group_ids)
        raw = np.clip(group_scores, 0.0, None) + 0.25 * np.clip(rolling[lookback]["momentum"], 0.0, None)
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "random_top_k":
        rng = np.random.default_rng(_stable_seed(strategy_name, variant))
        rebalance = max(1, int(variant.get("rebalance", 21)))
        top_k = _optional_int(variant.get("top_k", 100), default=100)
        current = np.zeros(n_assets, dtype=np.float32)
        for step in range(n_steps):
            if step % rebalance == 0 or current.sum() <= 1e-8:
                valid = np.flatnonzero(mask[step] > 0.5)
                chosen = rng.choice(valid, size=min(top_k or len(valid), len(valid)), replace=False) if len(valid) else []
                raw = np.zeros(n_assets, dtype=np.float32)
                if len(chosen):
                    raw[chosen] = rng.random(len(chosen)).astype(np.float32) + 1e-3
                current = _normalize_masked(raw, mask[step])
            weights[step] = _normalize_masked(current, mask[step])
        return weights

    if strategy_name == "dirichlet":
        rng = np.random.default_rng(_stable_seed(strategy_name, variant))
        rebalance = max(1, int(variant.get("rebalance", 21)))
        alpha = max(float(variant.get("alpha", 0.3)), 1e-3)
        current = np.zeros(n_assets, dtype=np.float32)
        for step in range(n_steps):
            if step % rebalance == 0 or current.sum() <= 1e-8:
                valid = np.flatnonzero(mask[step] > 0.5)
                raw = np.zeros(n_assets, dtype=np.float32)
                if len(valid):
                    raw[valid] = rng.dirichlet(np.full(len(valid), alpha)).astype(np.float32)
                current = _normalize_masked(raw, mask[step])
            weights[step] = _normalize_masked(current, mask[step])
        return weights

    if strategy_name == "bootstrapped_momentum":
        rng = np.random.default_rng(_stable_seed(strategy_name, variant))
        lookback = int(variant.get("lookback", 60))
        top_k = _optional_int(variant.get("top_k", 100), default=100)
        noise = float(variant.get("noise", 0.25))
        base = rolling[lookback]["momentum"]
        scale = np.nanstd(base, axis=1, keepdims=True)
        noisy = base + rng.normal(0.0, noise, size=base.shape).astype(np.float32) * np.clip(scale, 1e-6, None)
        for step in range(n_steps):
            weights[step] = _softmax_masked(noisy[step], mask[step], temperature=6.0, top_k=top_k)
        return weights

    if strategy_name == "noisy_mean_variance":
        rng = np.random.default_rng(_stable_seed(strategy_name, variant))
        window = int(variant.get("window", 120))
        top_k = _optional_int(variant.get("top_k", 100), default=100)
        risk_aversion = float(variant.get("risk_aversion", 4.0))
        noise = float(variant.get("noise", 0.25))
        mu = rolling[window]["mean"] * 252.0
        variance = np.square(rolling[window]["std"]) * 252.0
        raw = mu / np.clip(variance * max(risk_aversion, 1e-8), 1e-8, None)
        scale = np.nanstd(raw, axis=1, keepdims=True)
        raw = raw + rng.normal(0.0, noise, size=raw.shape).astype(np.float32) * np.clip(scale, 1e-6, None)
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "mean_cvar":
        window = int(variant.get("window", 120))
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        risk_aversion = float(variant.get("risk_aversion", 2.0))
        alpha = float(variant.get("alpha", 0.05))
        mu = rolling[window]["mean"] * 252.0
        cache = rolling.setdefault("__cache__", {})
        cache_key = ("cvar_loss", window, float(alpha))
        if cache_key not in cache:
            cache[cache_key] = _rolling_cvar_loss(returns, mask, window, alpha)
        cvar = cache[cache_key] * math.sqrt(252.0)
        raw = np.clip(mu, 0.0, None) / np.clip(1.0 + risk_aversion * cvar, 1e-6, None)
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "drawdown_constrained":
        window = int(variant.get("window", 120))
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        penalty = float(variant.get("penalty", 1.0))
        cache = rolling.setdefault("__cache__", {})
        cache_key = ("drawdown_loss", window)
        if cache_key not in cache:
            cache[cache_key] = _rolling_drawdown_loss(returns, mask, window)
        drawdown = cache[cache_key]
        raw = np.clip(rolling[window]["momentum"], 0.0, None) / np.clip(1.0 + penalty * drawdown, 1e-6, None)
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "vol_targeted":
        window = int(variant.get("window", 120))
        target_vol = float(variant.get("target_vol", 0.15))
        top_k = _optional_int(variant.get("top_k"), default=None)
        annual_vol = rolling[window]["std"] * math.sqrt(252.0)
        raw = 1.0 / np.clip(np.abs(annual_vol - target_vol) + annual_vol, 1e-6, None)
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "turnover_constrained":
        base = str(variant.get("base", "momentum"))
        base_variant = {
            "window": int(variant.get("window", 120)),
            "lookback": int(variant.get("window", 120)),
            "top_k": _optional_int(variant.get("top_k", 150), default=150),
            "risk_aversion": float(variant.get("risk_aversion", 4.0)),
        }
        if base == "minimum_variance":
            target = _weights_for_strategy("minimum_variance", base_variant, bundle, rolling)
        elif base == "mean_variance":
            target = _weights_for_strategy("mean_variance", base_variant, bundle, rolling)
        else:
            target = _weights_for_strategy("momentum", base_variant, bundle, rolling)
        return _smooth_to_turnover(target, mask, max_turnover=float(variant.get("max_turnover", 0.05)))

    if strategy_name == "crisis_defensive":
        window = int(variant.get("window", 120))
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        threshold = float(variant.get("vol_threshold", 0.25))
        market = np.nanmean(np.where(mask > 0.5, returns, np.nan), axis=1)
        market_vol = pd.Series(np.nan_to_num(market, nan=0.0)).rolling(window, min_periods=max(10, window // 2)).std().fillna(0.0).to_numpy() * math.sqrt(252.0)
        defensive = _weights_for_strategy("minimum_variance", {"window": window, "top_k": top_k}, bundle, rolling)
        risk_on = _weights_for_strategy("momentum", {"lookback": window, "top_k": top_k, "temperature": 6.0}, bundle, rolling)
        for step in range(n_steps):
            weights[step] = defensive[step] if market_vol[step] >= threshold else risk_on[step]
        return weights

    if strategy_name == "bull_market_momentum":
        lookback = int(variant.get("lookback", 120))
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        market_momentum = np.nanmean(np.where(mask > 0.5, rolling[lookback]["momentum"], np.nan), axis=1)
        momentum_weights = _weights_for_strategy("momentum", {"lookback": lookback, "top_k": top_k, "temperature": 8.0}, bundle, rolling)
        risk_parity_weights = _weights_for_strategy("risk_parity", {"window": lookback, "power": 1.0, "top_k": None}, bundle, rolling)
        for step in range(n_steps):
            weights[step] = momentum_weights[step] if market_momentum[step] > 0.0 else risk_parity_weights[step]
        return weights

    if strategy_name == "inflation_sensitive":
        lookback = int(variant.get("lookback", 120))
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        group_ids = _asset_groups(bundle["permnos"], int(variant.get("groups", 5)))
        preferred_groups = {0, 3}
        group_tilt = np.isin(group_ids, list(preferred_groups)).astype(np.float32)
        raw = np.clip(rolling[lookback]["momentum"], 0.0, None) * (1.0 + group_tilt[None, :])
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    if strategy_name == "rate_sensitive":
        window = int(variant.get("window", 120))
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        group_ids = _asset_groups(bundle["permnos"], int(variant.get("groups", 5)))
        defensive_groups = {1, 4}
        group_tilt = np.isin(group_ids, list(defensive_groups)).astype(np.float32)
        low_vol = 1.0 / np.clip(rolling[window]["std"], 1e-6, None)
        raw = low_vol * (1.0 + group_tilt[None, :])
        for step in range(n_steps):
            weights[step] = _top_k_normalize_masked(raw[step], mask[step], top_k=top_k)
        return weights

    raise ValueError(f"Unsupported masked strategy: {strategy_name}")


def _rolling_cvar(losses: np.ndarray, window: int, alpha: float) -> np.ndarray:
    frame = pd.DataFrame(losses.T)
    min_periods = max(5, window // 2)
    tail_fraction = float(np.clip(alpha, 0.01, 0.50))

    def tail_mean(values: np.ndarray) -> float:
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            return 0.0
        k = max(1, int(math.ceil(finite.size * tail_fraction)))
        return float(np.sort(finite)[-k:].mean())

    return (
        frame.rolling(window, min_periods=min_periods)
        .apply(tail_mean, raw=True)
        .bfill()
        .fillna(0.0)
        .to_numpy()
        .T
        .astype(np.float32)
    )


def _rolling_drawdown_risk(rewards: np.ndarray, window: int) -> np.ndarray:
    clipped = np.clip(rewards, -0.95, 5.0)
    wealth = np.cumprod(1.0 + clipped, axis=1)
    wealth_frame = pd.DataFrame(wealth.T)
    min_periods = max(5, window // 2)
    rolling_peak = wealth_frame.rolling(window, min_periods=min_periods).max().bfill().fillna(1.0)
    drawdown = wealth_frame / rolling_peak - 1.0
    return (
        (-drawdown)
        .clip(lower=0.0)
        .rolling(window, min_periods=min_periods)
        .max()
        .bfill()
        .fillna(0.0)
        .to_numpy()
        .T
        .astype(np.float32)
    )


def _rolling_reward_objective(
    rewards: np.ndarray,
    window: int,
    risk_measure: str = "downside",
    cvar_alpha: float = 0.10,
    risk_weights: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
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
    measure = str(risk_measure).lower()
    if measure == "downside":
        risk_score = downside_risk
    elif measure == "cvar":
        risk_score = _rolling_cvar(np.maximum(-rewards, 0.0), window, cvar_alpha) * math.sqrt(252.0)
    elif measure == "drawdown":
        risk_score = _rolling_drawdown_risk(rewards, window)
    elif measure == "composite":
        weights = risk_weights or {}
        risk_score = (
            float(weights.get("downside", 1.0)) * downside_risk
            + float(weights.get("cvar", 0.50)) * _rolling_cvar(np.maximum(-rewards, 0.0), window, cvar_alpha) * math.sqrt(252.0)
            + float(weights.get("drawdown", 0.50)) * _rolling_drawdown_risk(rewards, window)
        )
    else:
        raise ValueError(f"Unsupported objective risk measure: {risk_measure}")
    return rolling_return.astype(np.float32), risk_score.astype(np.float32)


def assign_objective_lambdas(
    trajectories: list[dict[str, Any]],
    lambda_values: list[float],
    mode: str,
    window: int,
    risk_measure: str = "downside",
    cvar_alpha: float = 0.10,
    risk_weights: dict[str, float] | None = None,
) -> None:
    values = np.asarray(sorted(float(value) for value in lambda_values), dtype=np.float32)
    rewards = np.stack([trajectory["rewards"] for trajectory in trajectories], axis=0)
    rolling_return, risk_score = _rolling_reward_objective(
        rewards,
        int(window),
        risk_measure=risk_measure,
        cvar_alpha=cvar_alpha,
        risk_weights=risk_weights,
    )
    utilities = rolling_return[:, :, None] - values[None, None, :] * risk_score[:, :, None]

    if mode in {"trajectory_objective", "trajectory_wise_objective"}:
        trajectory_return = rewards.mean(axis=1) * 252.0
        trajectory_risk = risk_score.mean(axis=1)
        trajectory_utility = trajectory_return[:, None] - values[None, :] * trajectory_risk[:, None]
        best_by_lambda = trajectory_utility.max(axis=0, keepdims=True)
        regret = best_by_lambda - trajectory_utility
        labels = values[np.argmin(regret, axis=1)]
        for trajectory, label in zip(trajectories, labels):
            trajectory["lambdas"] = np.full(len(trajectory["rewards"]), float(label), dtype=np.float32)
            trajectory["trajectory_lambda"] = float(label)
            trajectory["lambda_objective"] = f"return_minus_lambda_{risk_measure}_risk"
        return

    if mode in {"objective", "stepwise_objective", "step_wise_objective"}:
        best_by_time_lambda = utilities.max(axis=0, keepdims=True)
        regret = best_by_time_lambda - utilities
        label_indices = np.argmin(regret, axis=2)
        for trajectory, indices in zip(trajectories, label_indices):
            trajectory["lambdas"] = values[indices].astype(np.float32)
            trajectory["trajectory_lambda"] = np.nan
            trajectory["lambda_objective"] = f"return_minus_lambda_{risk_measure}_risk"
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

    variant_catalog = [
        (strategy_name, variant)
        for strategy_name in config["strategies"]
        for variant in _strategy_variants(strategy_name, config)
    ]
    max_trajectories = config.get("max_trajectories")
    if max_trajectories is not None:
        variant_catalog = variant_catalog[: max(1, int(max_trajectories))]

    windows = []
    for _, variant in variant_catalog:
        for key in ["lookback", "window", "short_window", "long_window"]:
            if key in variant:
                windows.append(int(variant[key]))
    windows = windows or [20, 60, 120]
    rolling = _rolling_arrays(sliced_bundle, windows)

    trajectories = []
    store_action_masks = bool(config.get("store_action_masks", True))
    for variant_index, (strategy_name, variant) in enumerate(variant_catalog):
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
                "action_masks": sliced_bundle["tradable_mask"].astype(np.float32) if store_action_masks else None,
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
        risk_measure=str(config.get("objective_risk_measure", "downside")),
        cvar_alpha=float(config.get("objective_cvar_alpha", 0.10)),
        risk_weights=config.get("objective_risk_weights"),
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
        forward_returns: np.ndarray | None,
        action_masks: np.ndarray | None,
        dates: pd.DatetimeIndex | list[Any] | None,
        trajectories: list[dict[str, Any]],
        context_length: int,
        sample_stride: int,
        normalizer: MaskedNormalizer | None = None,
    ) -> None:
        self.states = states.astype(np.float32)
        self.forward_returns = None if forward_returns is None else forward_returns.astype(np.float32)
        self.action_masks = None if action_masks is None else action_masks.astype(np.float32)
        self.dates = pd.DatetimeIndex(dates) if dates is not None else None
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
        if self.action_masks is None:
            action_masks = trajectory["action_masks"][start_step : end_step + 1]
        else:
            action_masks = self.action_masks[start_step : end_step + 1]
        if self.forward_returns is None:
            forward_returns = np.zeros_like(actions, dtype=np.float32)
        else:
            forward_returns = self.forward_returns[start_step : end_step + 1]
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
            "forward_returns": np.vstack([np.zeros((pad, self.action_dim), dtype=np.float32), forward_returns.astype(np.float32)]),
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


class AssetLevelMaskedDecisionTransformer(nn.Module):
    sequence_width = 3
    action_token_index = 2

    def __init__(self, state_dim: int, action_dim: int, config: dict[str, Any]) -> None:
        super().__init__()
        if state_dim % action_dim != 0:
            raise ValueError(
                f"Asset-level architecture requires state_dim divisible by action_dim, got "
                f"state_dim={state_dim} and action_dim={action_dim}."
            )
        hidden = int(config["hidden_size"])
        dropout = float(config["dropout"])
        self.context_length = int(config["context_length"])
        self.hidden_size = hidden
        self.action_dim = int(action_dim)
        self.asset_feature_dim = int(state_dim // action_dim)
        self.max_timestep = int(config["max_timestep"])

        self.asset_encoder = nn.Sequential(
            nn.Linear(self.asset_feature_dim + 2, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.return_embed = nn.Linear(1, hidden)
        self.time_embed = nn.Embedding(self.max_timestep, hidden)
        self.modality_embed = nn.Parameter(torch.zeros(self.sequence_width, hidden))
        self.embed_ln = nn.LayerNorm(hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=int(config["n_head"]),
            dim_feedforward=4 * hidden,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=int(config["n_layer"]))
        self.asset_score_head = nn.Sequential(
            nn.LayerNorm(2 * hidden + 1),
            nn.Linear(2 * hidden + 1, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.time_embed(timesteps.clamp(max=self.max_timestep - 1))

    def _asset_features(self, states: torch.Tensor) -> torch.Tensor:
        batch_size, context_length, _ = states.shape
        return states.reshape(batch_size, context_length, self.asset_feature_dim, self.action_dim).permute(0, 1, 3, 2)

    def _asset_embeddings(
        self,
        states: torch.Tensor,
        prev_actions: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        asset_features = self._asset_features(states)
        asset_inputs = torch.cat(
            [
                asset_features,
                prev_actions.unsqueeze(-1),
                action_mask.float().unsqueeze(-1),
            ],
            dim=-1,
        )
        embeddings = self.asset_encoder(asset_inputs)
        return embeddings * action_mask.float().unsqueeze(-1)

    def _aggregate_tokens(
        self,
        asset_embeddings: torch.Tensor,
        prev_actions: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        mask = action_mask.float().unsqueeze(-1)
        valid_count = mask.sum(dim=2).clamp_min(1.0)
        state_token = asset_embeddings.sum(dim=2) / valid_count

        previous = prev_actions.float() * action_mask.float()
        previous = previous / previous.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        action_token = (asset_embeddings * previous.unsqueeze(-1)).sum(dim=2)
        return state_token, action_token

    def _encode_tokens(self, tokens: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size = tokens.shape[0]
        tokens = tokens.reshape(batch_size, -1, self.hidden_size)
        tokens = self.embed_ln(tokens)
        expanded_mask = attention_mask.repeat_interleave(self.sequence_width, dim=1).bool()
        sequence_length = tokens.size(1)
        causal_mask = torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=tokens.device), diagonal=1)
        encoded = self.transformer(tokens, mask=causal_mask, src_key_padding_mask=~expanded_mask)
        return encoded.reshape(batch_size, -1, self.sequence_width, self.hidden_size)

    def _score_assets(
        self,
        asset_embeddings: torch.Tensor,
        context_hidden: torch.Tensor,
        prev_actions: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        expanded_context = context_hidden.unsqueeze(2).expand(-1, -1, self.action_dim, -1)
        score_inputs = torch.cat([asset_embeddings, expanded_context, prev_actions.unsqueeze(-1)], dim=-1)
        logits = self.asset_score_head(score_inputs).squeeze(-1)
        return masked_softmax(logits, action_mask)

    def forward(
        self,
        states: torch.Tensor,
        actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        time_embed = self._time_embedding(timesteps)
        asset_embeddings = self._asset_embeddings(states, actions, action_mask)
        state_token, action_token = self._aggregate_tokens(asset_embeddings, actions, action_mask)
        tokens = torch.stack(
            [
                self.return_embed(returns_to_go) + time_embed + self.modality_embed[0],
                state_token + time_embed + self.modality_embed[1],
                action_token + time_embed + self.modality_embed[2],
            ],
            dim=2,
        )
        encoded = self._encode_tokens(tokens, attention_mask)
        context_hidden = encoded[:, :, self.action_token_index, :]
        return self._score_assets(asset_embeddings, context_hidden, actions, action_mask)


class AssetLevelMaskedLambdaDecisionTransformer(AssetLevelMaskedDecisionTransformer):
    def __init__(self, state_dim: int, action_dim: int, config: dict[str, Any], conditioning: str = "token") -> None:
        self.conditioning = conditioning
        super().__init__(state_dim, action_dim, config)
        hidden = int(config["hidden_size"])
        if conditioning in {"return_concat", "rtg_concat", "concat"}:
            self.sequence_width = 3
            self.action_token_index = 2
            self.return_lambda_embed = nn.Linear(2, hidden)
            self.modality_embed = nn.Parameter(torch.zeros(self.sequence_width, hidden))
        else:
            self.sequence_width = 4
            self.action_token_index = 3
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
        time_embed = self._time_embedding(timesteps)
        asset_embeddings = self._asset_embeddings(states, prev_actions, action_mask)
        state_token, action_token = self._aggregate_tokens(asset_embeddings, prev_actions, action_mask)
        if self.conditioning in {"return_concat", "rtg_concat", "concat"}:
            tokens = torch.stack(
                [
                    self.return_lambda_embed(torch.cat([returns_to_go, lambdas], dim=-1)) + time_embed + self.modality_embed[0],
                    state_token + time_embed + self.modality_embed[1],
                    action_token + time_embed + self.modality_embed[2],
                ],
                dim=2,
            )
        else:
            tokens = torch.stack(
                [
                    self.lambda_embed(lambdas) + time_embed + self.modality_embed[0],
                    self.return_embed(returns_to_go) + time_embed + self.modality_embed[1],
                    state_token + time_embed + self.modality_embed[2],
                    action_token + time_embed + self.modality_embed[3],
                ],
                dim=2,
            )
        encoded = self._encode_tokens(tokens, attention_mask)
        context_hidden = encoded[:, :, self.action_token_index, :]
        return self._score_assets(asset_embeddings, context_hidden, prev_actions, action_mask)


def masked_action_loss_components(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    attention_mask: torch.Tensor,
    action_mask: torch.Tensor,
    loss_config: dict[str, Any],
    forward_returns: torch.Tensor | None = None,
    prev_actions: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    mask = action_mask.float()
    valid_step_mask = (attention_mask.float() > 0.0) & (mask.sum(dim=-1) > 0.0)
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

    surrogate_per_step = torch.where(valid_step_mask, torch.nan_to_num(surrogate_per_step), torch.zeros_like(surrogate_per_step))
    mse_per_step = torch.where(valid_step_mask, torch.nan_to_num(mse_per_step), torch.zeros_like(mse_per_step))
    distribution_per_step = torch.where(valid_step_mask, torch.nan_to_num(distribution_per_step), torch.zeros_like(distribution_per_step))
    entropy = torch.where(valid_step_mask, torch.nan_to_num(entropy), torch.zeros_like(entropy))
    entropy_penalty = torch.where(valid_step_mask, torch.nan_to_num(entropy_penalty), torch.zeros_like(entropy_penalty))

    step_weights = attention_mask.float() * valid_step_mask.float()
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
    portfolio_return = torch.zeros((), dtype=loss.dtype, device=loss.device)
    portfolio_downside = torch.zeros((), dtype=loss.dtype, device=loss.device)
    portfolio_turnover = torch.zeros((), dtype=loss.dtype, device=loss.device)
    portfolio_concentration = torch.zeros((), dtype=loss.dtype, device=loss.device)
    portfolio_utility = torch.zeros((), dtype=loss.dtype, device=loss.device)
    objective_loss = torch.zeros((), dtype=loss.dtype, device=loss.device)

    objective_config = loss_config.get("portfolio_objective", {})
    if objective_config.get("enabled", False) and forward_returns is not None:
        valid_returns = forward_returns.float() * mask
        predicted_step_returns = (predictions * valid_returns).sum(dim=-1)
        downside_per_step = torch.square(torch.clamp(-predicted_step_returns, min=0.0))
        concentration_per_step = torch.square(predictions).sum(dim=-1)
        if prev_actions is None:
            turnover_per_step = torch.zeros_like(predicted_step_returns)
        else:
            previous = prev_actions.float() * mask
            previous = previous / previous.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            turnover_per_step = 0.5 * torch.abs(predictions - previous).sum(dim=-1)

        predicted_step_returns = torch.where(valid_step_mask, torch.nan_to_num(predicted_step_returns), torch.zeros_like(predicted_step_returns))
        downside_per_step = torch.where(valid_step_mask, torch.nan_to_num(downside_per_step), torch.zeros_like(downside_per_step))
        concentration_per_step = torch.where(valid_step_mask, torch.nan_to_num(concentration_per_step), torch.zeros_like(concentration_per_step))
        turnover_per_step = torch.where(valid_step_mask, torch.nan_to_num(turnover_per_step), torch.zeros_like(turnover_per_step))

        annualization = float(objective_config.get("annualization", 252.0))
        portfolio_return = (predicted_step_returns * step_weights).sum() / denom * annualization
        portfolio_downside = (downside_per_step * step_weights).sum() / denom * annualization
        portfolio_turnover = (turnover_per_step * step_weights).sum() / denom
        portfolio_concentration = (concentration_per_step * step_weights).sum() / denom

        return_weight = float(objective_config.get("return_weight", 0.02))
        downside_weight = float(objective_config.get("downside_weight", 0.05))
        turnover_weight = float(objective_config.get("turnover_weight", 0.02))
        concentration_weight = float(objective_config.get("concentration_weight", 0.02))
        portfolio_utility = portfolio_return - downside_weight * portfolio_downside
        objective_loss = (
            -return_weight * portfolio_return
            + downside_weight * portfolio_downside
            + turnover_weight * portfolio_turnover
            + concentration_weight * portfolio_concentration
        )
        loss = loss + objective_loss

    return {
        "loss": loss,
        "surrogate_loss": surrogate,
        "mse_loss": mse,
        "distribution_loss": distribution,
        "entropy": entropy_value,
        "entropy_penalty": entropy_penalty_value,
        "portfolio_objective_loss": objective_loss,
        "portfolio_return": portfolio_return,
        "portfolio_downside": portfolio_downside,
        "portfolio_turnover": portfolio_turnover,
        "portfolio_concentration": portfolio_concentration,
        "portfolio_utility": portfolio_utility,
    }


def _append_chronological_split(
    train_indices: list[int],
    val_indices: list[int],
    samples: list[tuple[int, int]],
    val_fraction: float,
    embargo_steps: int,
) -> None:
    samples = sorted(samples, key=lambda item: item[1])
    val_size = max(1, int(len(samples) * val_fraction))
    split = max(1, len(samples) - val_size)
    val_start_step = samples[split][1]
    train_cutoff = max(0, val_start_step - max(0, int(embargo_steps)))
    train_indices.extend(position for position, end_step in samples[:split] if end_step < train_cutoff)
    val_indices.extend(position for position, _ in samples[split:])


def _append_year_blocked_split(
    dataset: MaskedTrajectoryDataset,
    train_indices: list[int],
    val_indices: list[int],
    samples: list[tuple[int, int]],
    validation_years: set[int],
    embargo_steps: int,
) -> None:
    if dataset.dates is None:
        raise ValueError("year_blocked validation requires dataset dates.")
    first_validation_year = min(validation_years)
    first_validation_step = int(np.searchsorted(dataset.dates.year.to_numpy(), first_validation_year, side="left"))
    train_cutoff = max(0, first_validation_step - max(0, int(embargo_steps)))

    for position, end_step in sorted(samples, key=lambda item: item[1]):
        year = int(dataset.dates[end_step].year)
        if year in validation_years:
            val_indices.append(position)
        elif end_step < train_cutoff:
            train_indices.append(position)


def build_masked_dataloaders(dataset: MaskedTrajectoryDataset, train_config: dict[str, Any], seed: int) -> tuple[DataLoader, DataLoader]:
    val_fraction = float(train_config.get("validation_fraction", 0.2))
    split_mode = str(train_config.get("validation_split", "chronological")).lower()
    embargo_steps = int(train_config.get("validation_embargo_steps", 0))
    train_indices = []
    val_indices = []
    by_traj: dict[int, list[tuple[int, int]]] = {}
    for sample_position, (trajectory_index, end_step) in enumerate(dataset.samples):
        by_traj.setdefault(trajectory_index, []).append((sample_position, end_step))
    for trajectory_index, samples in sorted(by_traj.items()):
        if split_mode in {"year_blocked", "blocked_years", "regime_blocked"}:
            validation_years = {int(year) for year in train_config.get("validation_years", [])}
            if not validation_years:
                raise ValueError("year_blocked validation requires train.validation_years.")
            _append_year_blocked_split(dataset, train_indices, val_indices, samples, validation_years, embargo_steps)
        elif split_mode in {"purged_chronological", "chronological_purged"}:
            _append_chronological_split(train_indices, val_indices, samples, val_fraction, embargo_steps)
        else:
            _append_chronological_split(train_indices, val_indices, samples, val_fraction, embargo_steps=0)

    if not train_indices or not val_indices:
        raise ValueError(
            f"Validation split produced train={len(train_indices)} and val={len(val_indices)} samples. "
            "Check validation_split, validation_years, validation_fraction, and validation_embargo_steps."
        )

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
        actions=batch.get("prev_actions", batch["actions"]),
        returns_to_go=batch["returns_to_go"],
        timesteps=batch["timesteps"],
        attention_mask=batch["attention_mask"],
        action_mask=batch["action_mask"],
    )


def _normalized_lambda_tensor(
    reference: torch.Tensor,
    raw_lambda: float,
    normalizer: MaskedNormalizer,
) -> torch.Tensor:
    transformed = math.log10(max(float(raw_lambda), 1e-6))
    mean = float(np.asarray(normalizer.lambda_mean).reshape(-1)[0])
    std = max(float(np.asarray(normalizer.lambda_std).reshape(-1)[0]), 1e-6)
    return torch.full_like(reference, (transformed - mean) / std)


def _portfolio_batch_stats(
    weights: torch.Tensor,
    batch: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    mask = batch["action_mask"].float()
    attention = batch["attention_mask"].float()
    denom = attention.sum().clamp_min(1.0)
    weights = weights * mask
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    forward_returns = batch["forward_returns"].float() * mask
    step_returns = (weights * forward_returns).sum(dim=-1)
    downside = torch.square(torch.clamp(-step_returns, min=0.0))
    second_moment = torch.square(step_returns)
    concentration = torch.square(weights).sum(dim=-1)
    previous = batch["prev_actions"].float() * mask
    previous = previous / previous.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    turnover = 0.5 * torch.abs(weights - previous).sum(dim=-1)
    annualization = 252.0
    return {
        "return": (step_returns * attention).sum() / denom * annualization,
        "downside": (downside * attention).sum() / denom * annualization,
        "second_moment": (second_moment * attention).sum() / denom * annualization,
        "concentration": (concentration * attention).sum() / denom,
        "turnover": (turnover * attention).sum() / denom,
    }


def lambda_control_components(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    train_config: dict[str, Any],
    normalizer: MaskedNormalizer | None,
    use_lambda: bool,
) -> dict[str, torch.Tensor]:
    control_config = train_config.get("lambda_control", {})
    reference_loss = torch.zeros((), dtype=batch["states"].dtype, device=batch["states"].device)
    if not use_lambda or normalizer is None or not control_config.get("enabled", False):
        return {
            "lambda_control_loss": reference_loss,
            "lambda_control_penalty": reference_loss,
            "lambda_control_risk_gap": reference_loss,
            "lambda_control_return_gap": reference_loss,
            "lambda_control_action_l1": reference_loss,
            "lambda_control_low_return": reference_loss,
            "lambda_control_high_return": reference_loss,
            "lambda_control_low_risk": reference_loss,
            "lambda_control_high_risk": reference_loss,
        }

    low_lambda = float(control_config.get("low_lambda", 0.05))
    high_lambda = float(control_config.get("high_lambda", 20.0))
    low_batch = dict(batch)
    high_batch = dict(batch)
    low_batch["lambdas"] = _normalized_lambda_tensor(batch["lambdas"], low_lambda, normalizer)
    high_batch["lambdas"] = _normalized_lambda_tensor(batch["lambdas"], high_lambda, normalizer)

    low_weights = _predict(model, low_batch, use_lambda=True)
    high_weights = _predict(model, high_batch, use_lambda=True)
    low_stats = _portfolio_batch_stats(low_weights, batch)
    high_stats = _portfolio_batch_stats(high_weights, batch)

    risk_weights = control_config.get("risk_weights", {})
    low_risk = (
        float(risk_weights.get("downside", 1.0)) * low_stats["downside"]
        + float(risk_weights.get("second_moment", 0.25)) * low_stats["second_moment"]
        + float(risk_weights.get("concentration", 0.10)) * low_stats["concentration"]
        + float(risk_weights.get("turnover", 0.05)) * low_stats["turnover"]
    )
    high_risk = (
        float(risk_weights.get("downside", 1.0)) * high_stats["downside"]
        + float(risk_weights.get("second_moment", 0.25)) * high_stats["second_moment"]
        + float(risk_weights.get("concentration", 0.10)) * high_stats["concentration"]
        + float(risk_weights.get("turnover", 0.05)) * high_stats["turnover"]
    )

    risk_margin = float(control_config.get("risk_margin", 0.0))
    risk_penalty = torch.relu(high_risk - low_risk + risk_margin)
    turnover_penalty = torch.relu(high_stats["turnover"] - low_stats["turnover"])
    concentration_penalty = torch.relu(high_stats["concentration"] - low_stats["concentration"])
    return_penalty = torch.relu(high_stats["return"] - low_stats["return"])

    action_l1_per_step = torch.abs(low_weights - high_weights).sum(dim=-1)
    attention = batch["attention_mask"].float()
    action_l1 = (action_l1_per_step * attention).sum() / attention.sum().clamp_min(1.0)
    separation_penalty = torch.relu(float(control_config.get("min_action_l1", 0.03)) - action_l1)

    penalty = (
        float(control_config.get("risk_order_weight", 1.0)) * risk_penalty
        + float(control_config.get("turnover_order_weight", 0.25)) * turnover_penalty
        + float(control_config.get("concentration_order_weight", 0.25)) * concentration_penalty
        + float(control_config.get("return_order_weight", 0.05)) * return_penalty
        + float(control_config.get("separation_weight", 0.05)) * separation_penalty
    )
    return {
        "lambda_control_loss": float(control_config.get("weight", 0.05)) * penalty,
        "lambda_control_penalty": penalty,
        "lambda_control_risk_gap": high_risk - low_risk,
        "lambda_control_return_gap": low_stats["return"] - high_stats["return"],
        "lambda_control_action_l1": action_l1,
        "lambda_control_low_return": low_stats["return"],
        "lambda_control_high_return": high_stats["return"],
        "lambda_control_low_risk": low_risk,
        "lambda_control_high_risk": high_risk,
    }


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    train_config: dict[str, Any],
    device: torch.device,
    use_lambda: bool,
    normalizer: MaskedNormalizer | None = None,
    max_batches: int | None = None,
) -> dict[str, float]:
    model.eval()
    rows = []
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= int(max_batches):
            break
        batch = {key: value.to(device) for key, value in batch.items()}
        predictions = _predict(model, batch, use_lambda=use_lambda)
        components = masked_action_loss_components(
            predictions=predictions,
            targets=batch["actions"],
            attention_mask=batch["attention_mask"],
            action_mask=batch["action_mask"],
            loss_config=train_config["loss_weights"],
            forward_returns=batch.get("forward_returns"),
            prev_actions=batch.get("prev_actions"),
        )
        control = lambda_control_components(model, batch, train_config, normalizer, use_lambda)
        if train_config.get("lambda_control", {}).get("enabled", False) and use_lambda:
            components["loss"] = components["loss"] + control["lambda_control_loss"]
        components.update(control)
        rows.append({key: float(value.item()) for key, value in components.items()})
    if not rows:
        raise ValueError("Cannot evaluate loss on an empty dataloader.")
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def _deep_update_loss_value(loss_config: dict[str, Any], key_path: str, value: float) -> None:
    cursor = loss_config
    parts = key_path.split(".")
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = float(value)


def _scheduled_loss_config(train_config: dict[str, Any], epoch: int) -> dict[str, Any]:
    loss_config = deepcopy(train_config["loss_weights"])
    curriculum = train_config.get("loss_curriculum", {})
    if not curriculum.get("enabled", False):
        return loss_config

    start_epoch = int(curriculum.get("start_epoch", 1))
    ramp_epochs = max(1, int(curriculum.get("ramp_epochs", 40)))
    progress = np.clip((int(epoch) - start_epoch) / ramp_epochs, 0.0, 1.0)

    for key_path, endpoints in curriculum.get("linear", {}).items():
        start_value = float(endpoints["start"] if isinstance(endpoints, dict) else endpoints[0])
        end_value = float(endpoints["end"] if isinstance(endpoints, dict) else endpoints[1])
        _deep_update_loss_value(loss_config, key_path, start_value + progress * (end_value - start_value))
    return loss_config


def _flatten_loss_config(loss_config: dict[str, Any], prefix: str = "") -> dict[str, float]:
    rows: dict[str, float] = {}
    for key, value in loss_config.items():
        name = f"{prefix}{key}" if not prefix else f"{prefix}_{key}"
        if isinstance(value, dict):
            rows.update(_flatten_loss_config(value, name))
        elif isinstance(value, (int, float, np.integer, np.floating, bool)):
            rows[name] = float(value)
    return rows


def _selection_score(metrics: dict[str, float], train_config: dict[str, Any]) -> float:
    selection = train_config.get("checkpoint_selection", {})
    if not selection.get("enabled", False):
        return float(metrics["loss"])

    terms = selection.get("terms", {"loss": 1.0})
    score = 0.0
    for metric_name, weight in terms.items():
        if metric_name not in metrics:
            raise KeyError(f"Checkpoint selection metric '{metric_name}' not found. Available metrics: {sorted(metrics)}")
        score += float(weight) * float(metrics[metric_name])
    return float(score)


def train_masked_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_config: dict[str, Any],
    device: torch.device,
    use_lambda: bool,
    normalizer: MaskedNormalizer | None = None,
    test_evaluator: Callable[[nn.Module, int], dict[str, float]] | None = None,
) -> tuple[nn.Module, list[dict[str, float]]]:
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config.get("weight_decay", 5e-4)),
    )
    scheduler = None
    scheduler_config = train_config.get("lr_scheduler", {})
    if scheduler_config.get("type", "").lower() == "reduce_on_plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=float(scheduler_config.get("factor", 0.5)),
            patience=int(scheduler_config.get("patience", 4)),
            min_lr=float(scheduler_config.get("min_lr", 1e-6)),
        )
    best_state = deepcopy(model.state_dict())
    history = []
    final_epoch = int(train_config["epochs"])
    early_config = train_config.get("early_stopping", {})
    early_enabled = bool(early_config.get("enabled", False))
    patience = int(early_config.get("patience", 15))
    min_delta = float(early_config.get("min_delta", 1e-4))
    min_epochs = int(early_config.get("min_epochs", 1))
    bad_epochs = 0
    consecutive_increases = 0
    previous_monitor_value: float | None = None
    state_noise_std = float(train_config.get("state_noise_std", 0.0))
    fixed_log_config = train_config.get("fixed_objective_log", {})
    fixed_log_enabled = bool(fixed_log_config.get("enabled", False))
    fixed_log_interval = max(1, int(fixed_log_config.get("every_epochs", 1)))
    fixed_log_max_batches_value = fixed_log_config.get("max_train_batches")
    fixed_log_max_batches = None if fixed_log_max_batches_value in {None, "none", "None"} else int(fixed_log_max_batches_value)
    fixed_train_loader = train_loader
    if fixed_log_enabled:
        fixed_dataset = train_loader.dataset
        if fixed_log_max_batches is not None:
            fixed_rows = min(len(train_loader.dataset), fixed_log_max_batches * int(train_loader.batch_size or 1))
            fixed_dataset = Subset(train_loader.dataset, list(range(fixed_rows)))
        fixed_train_loader = DataLoader(
            fixed_dataset,
            batch_size=int(train_loader.batch_size or 1),
            shuffle=False,
            num_workers=int(getattr(train_loader, "num_workers", 0)),
        )

    initial = evaluate_loss(model, val_loader, train_config, device, use_lambda, normalizer=normalizer)
    best_val = _selection_score(initial, train_config)
    monitor_name = str(early_config.get("monitor", "val_selection_score"))
    initial_row = {
        "epoch": 0,
        "train_loss": np.nan,
        "val_loss": initial["loss"],
        "train_scheduled_loss": np.nan,
        "train_fixed_loss": np.nan,
        "val_fixed_loss": initial["loss"],
        "val_selection_score": best_val,
        "learning_rate": float(optimizer.param_groups[0]["lr"]),
        **{f"val_{k}": v for k, v in initial.items()},
    }
    if fixed_log_enabled and bool(fixed_log_config.get("include_epoch_zero", True)):
        initial_train_fixed = evaluate_loss(
            model,
            fixed_train_loader,
            train_config,
            device,
            use_lambda,
            normalizer=normalizer,
        )
        initial_row.update({f"train_fixed_{key}": value for key, value in initial_train_fixed.items()})
        initial_row["train_fixed_loss"] = initial_train_fixed["loss"]
    if test_evaluator is not None and bool(train_config.get("on_the_fly_test", {}).get("include_epoch_zero", False)):
        initial_row.update({f"test_{key}": value for key, value in test_evaluator(model, 0).items()})
    history.append(initial_row)
    previous_monitor_value = float(initial_row.get(monitor_name, initial_row.get("val_selection_score", initial_row["val_loss"])))

    for epoch in range(1, final_epoch + 1):
        model.train()
        train_rows = []
        train_loss_config = _scheduled_loss_config(train_config, epoch)
        for batch in train_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            if state_noise_std > 0.0:
                batch = dict(batch)
                noise = torch.randn_like(batch["states"]) * state_noise_std
                batch["states"] = batch["states"] + noise * batch["attention_mask"].unsqueeze(-1)
            optimizer.zero_grad(set_to_none=True)
            predictions = _predict(model, batch, use_lambda=use_lambda)
            components = masked_action_loss_components(
                predictions=predictions,
                targets=batch["actions"],
                attention_mask=batch["attention_mask"],
                action_mask=batch["action_mask"],
                loss_config=train_loss_config,
                forward_returns=batch.get("forward_returns"),
                prev_actions=batch.get("prev_actions"),
            )
            control = lambda_control_components(model, batch, train_config, normalizer, use_lambda)
            if train_config.get("lambda_control", {}).get("enabled", False) and use_lambda:
                components["loss"] = components["loss"] + control["lambda_control_loss"]
            components.update(control)
            components["loss"].backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(train_config.get("grad_clip_norm", 1.0)))
            optimizer.step()
            train_rows.append({key: float(value.item()) for key, value in components.items()})

        train_metrics = {key: float(np.mean([row[key] for row in train_rows])) for key in train_rows[0]}
        val_metrics = evaluate_loss(model, val_loader, train_config, device, use_lambda, normalizer=normalizer)
        train_selection = _selection_score(train_metrics, train_config)
        val_selection = _selection_score(val_metrics, train_config)
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics["loss"],
            "train_scheduled_loss": train_metrics["loss"],
            "train_fixed_loss": np.nan,
            "val_fixed_loss": val_metrics["loss"],
            "train_selection_score": train_selection,
            "val_selection_score": val_selection,
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            **{f"curriculum_{key}": value for key, value in _flatten_loss_config(train_loss_config).items()},
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **{f"val_{key}": value for key, value in val_metrics.items()},
        }
        if fixed_log_enabled and (epoch % fixed_log_interval == 0 or epoch == final_epoch):
            fixed_train_metrics = evaluate_loss(
                model,
                fixed_train_loader,
                train_config,
                device,
                use_lambda,
                normalizer=normalizer,
            )
            row.update({f"train_fixed_{key}": value for key, value in fixed_train_metrics.items()})
            row["train_fixed_loss"] = fixed_train_metrics["loss"]
        test_config = train_config.get("on_the_fly_test", {})
        if test_evaluator is not None and bool(test_config.get("enabled", False)):
            interval = max(1, int(test_config.get("every_epochs", 50)))
            if epoch % interval == 0 or epoch == final_epoch:
                row.update({f"test_{key}": value for key, value in test_evaluator(model, epoch).items()})
        history.append(row)

        if scheduler is not None:
            scheduler.step(val_selection)

        if val_selection < best_val - min_delta:
            best_val = val_selection
            best_state = deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1

        monitor_value = float(row.get(monitor_name, row.get("val_selection_score", row["val_loss"])))
        if previous_monitor_value is not None and monitor_value > previous_monitor_value + min_delta:
            consecutive_increases += 1
        else:
            consecutive_increases = 0
        previous_monitor_value = monitor_value
        row["consecutive_validation_increases"] = float(consecutive_increases)

        if early_enabled and epoch >= min_epochs and bad_epochs >= patience:
            history[-1]["early_stopped"] = 1.0
            history[-1]["best_selection_score"] = best_val
            break
        increase_patience = early_config.get("increase_patience")
        if (
            early_enabled
            and increase_patience is not None
            and epoch >= min_epochs
            and consecutive_increases >= int(increase_patience)
        ):
            history[-1]["early_stopped"] = 1.0
            history[-1]["early_stop_reason"] = "consecutive_validation_increases"
            history[-1]["best_selection_score"] = best_val
            break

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
        forward_returns=train_bundle["forward_returns"],
        action_masks=train_bundle["tradable_mask"],
        dates=train_bundle["dates"],
        trajectories=trajectories,
        context_length=int(config["model"]["context_length"]),
        sample_stride=int(config["dataset"].get("sample_stride", 8)),
    )
    train_loader, val_loader = build_masked_dataloaders(dataset, config["train"], int(config["seed"]))

    architecture = str(config["model"].get("architecture", "flat")).lower()
    use_asset_level = architecture in {"asset", "asset_level", "asset_scorer", "per_asset"}

    if model_type == "standard":
        if use_asset_level:
            model = AssetLevelMaskedDecisionTransformer(dataset.state_dim, dataset.action_dim, config["model"])
        else:
            model = MaskedDecisionTransformer(dataset.state_dim, dataset.action_dim, config["model"])
        use_lambda = False
    else:
        if use_asset_level:
            model = AssetLevelMaskedLambdaDecisionTransformer(
                dataset.state_dim,
                dataset.action_dim,
                config["model"],
                conditioning=str(config["model"].get("lambda_conditioning", "token")).lower(),
            )
        else:
            model = MaskedLambdaDecisionTransformer(
                dataset.state_dim,
                dataset.action_dim,
                config["model"],
                conditioning=str(config["model"].get("lambda_conditioning", "token")).lower(),
            )
        use_lambda = True

    test_evaluator = None
    test_config = config["train"].get("on_the_fly_test", {})
    if bool(test_config.get("enabled", False)) or bool(test_config.get("include_epoch_zero", False)):
        eval_start = str(test_config.get("start_date", config["split"]["test_start_date"]))
        eval_end = str(test_config.get("end_date", config["data"]["end_date"]))
        eval_lambdas = [float(value) for value in test_config.get("lambda_values", config["backtest"].get("lambda_values", []))]

        def test_evaluator(current_model: nn.Module, epoch: int) -> dict[str, float]:
            if model_type == "standard":
                eval_results = [
                    backtest_masked_model(
                        model=current_model,
                        bundle=full_bundle,
                        normalizer=dataset.normalizer,
                        config=config,
                        start_date=eval_start,
                        end_date=eval_end,
                        device=device,
                        model_name=f"standard_dt_epoch_{epoch}",
                        family="standard_dt",
                        lambda_value=None,
                    )
                ]
            else:
                eval_results = [
                    backtest_masked_model(
                        model=current_model,
                        bundle=full_bundle,
                        normalizer=dataset.normalizer,
                        config=config,
                        start_date=eval_start,
                        end_date=eval_end,
                        device=device,
                        model_name=f"lambda_dt_{lambda_value}_epoch_{epoch}",
                        family="lambda_dt",
                        lambda_value=float(lambda_value),
                    )
                    for lambda_value in eval_lambdas
                ]
            metrics, policy = results_to_tables(eval_results)
            out = {
                "annualized_return_mean": float(metrics["annualized_return"].mean()),
                "annualized_volatility_mean": float(metrics["annualized_volatility"].mean()),
                "sharpe_mean": float(metrics["sharpe"].mean()),
                "max_drawdown_mean": float(metrics["max_drawdown"].mean()),
                "avg_turnover_mean": float(policy["avg_turnover"].mean()),
                "avg_effective_assets_mean": float(policy["avg_effective_assets"].mean()),
            }
            if model_type != "standard" and len(metrics) >= 2:
                ordered = metrics.sort_values("lambda_value")
                out["lambda_return_spearman"] = float(ordered["lambda_value"].corr(ordered["annualized_return"], method="spearman"))
                out["lambda_volatility_spearman"] = float(ordered["lambda_value"].corr(ordered["annualized_volatility"], method="spearman"))
                out["lambda_drawdown_spearman"] = float(ordered["lambda_value"].corr(ordered["max_drawdown"], method="spearman"))
            return out

    model, history = train_masked_model(
        model,
        train_loader,
        val_loader,
        config["train"],
        device,
        use_lambda,
        normalizer=dataset.normalizer,
        test_evaluator=test_evaluator,
    )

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
        selection_column = "val_selection_score" if "val_selection_score" in history.columns else "val_loss"
        best = history.loc[history[selection_column].idxmin()]
        fixed_history = history.dropna(subset=["train_fixed_loss"]) if "train_fixed_loss" in history.columns else pd.DataFrame()
        best_fixed = fixed_history.loc[fixed_history["train_fixed_loss"].idxmin()] if not fixed_history.empty else None
        rows.append(
            {
                "experiment": study["experiment_name"],
                "seed": seed,
                "epochs_run": int(history["epoch"].max()),
                "best_epoch": int(best["epoch"]),
                "selection_metric": selection_column,
                "best_selection_score": float(best[selection_column]),
                "best_val_loss": float(best["val_loss"]),
                "final_val_loss": float(history["val_loss"].iloc[-1]),
                "best_train_fixed_epoch": np.nan if best_fixed is None else int(best_fixed["epoch"]),
                "best_train_fixed_loss": np.nan if best_fixed is None else float(best_fixed["train_fixed_loss"]),
                "final_train_fixed_loss": np.nan
                if "train_fixed_loss" not in history.columns or history["train_fixed_loss"].dropna().empty
                else float(history["train_fixed_loss"].dropna().iloc[-1]),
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


def plot_final_full_universe_risk_return(studies: dict[str, dict[str, Any]]) -> None:
    figure, axis = plt.subplots(figsize=(10, 6))
    benchmark_plotted = False
    for name, study in studies.items():
        summary = study["summary_metrics"]
        benchmarks = summary[summary["family"] == "benchmark"]
        if not benchmark_plotted and not benchmarks.empty:
            axis.scatter(
                benchmarks["annualized_volatility_mean"],
                benchmarks["annualized_return_mean"],
                marker="x",
                color="black",
                label="benchmarks",
                alpha=0.75,
            )
            for _, row in benchmarks.iterrows():
                axis.annotate(str(row["model_name"]), (row["annualized_volatility_mean"], row["annualized_return_mean"]), fontsize=7)
            benchmark_plotted = True

        standard = summary[summary["family"] == "standard_dt"]
        if not standard.empty:
            axis.scatter(
                standard["annualized_volatility_mean"],
                standard["annualized_return_mean"],
                marker="s",
                s=80,
                label=name,
            )

        lambdas = summary[summary["family"] == "lambda_dt"].sort_values("lambda_value")
        if not lambdas.empty:
            axis.plot(
                lambdas["annualized_volatility_mean"],
                lambdas["annualized_return_mean"],
                marker="o",
                label=name,
            )
            for _, row in lambdas.iterrows():
                axis.annotate(f"λ={row['lambda_value']:g}", (row["annualized_volatility_mean"], row["annualized_return_mean"]), fontsize=7)

    axis.set_xlabel("Annualized volatility")
    axis.set_ylabel("Annualized return")
    axis.set_title("Final Full-Universe Risk/Return Comparison")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


def plot_full_universe_training_diagnostics(studies: dict[str, dict[str, Any]]) -> None:
    for name, study in studies.items():
        figure, axes = plt.subplots(1, 4, figsize=(22, 4))
        for seed, run in study["seed_runs"].items():
            history = pd.DataFrame(run["history"])
            axes[0].plot(history["epoch"], history["train_loss"], alpha=0.45, label=f"seed {seed} scheduled")
            if "train_fixed_loss" in history.columns and history["train_fixed_loss"].notna().any():
                axes[1].plot(history["epoch"], history["train_fixed_loss"], alpha=0.75, label=f"seed {seed} train fixed")
            if "val_fixed_loss" in history.columns:
                axes[1].plot(history["epoch"], history["val_fixed_loss"], linestyle="--", alpha=0.75, label=f"seed {seed} val fixed")
            axes[2].plot(history["epoch"], history["val_loss"], alpha=0.75, label=f"seed {seed} val loss")
            if "val_selection_score" in history.columns:
                axes[2].plot(history["epoch"], history["val_selection_score"], linestyle="--", alpha=0.55, label=f"seed {seed} selection")
            if "val_lambda_control_action_l1" in history.columns:
                axes[3].plot(history["epoch"], history["val_lambda_control_action_l1"], alpha=0.75, label=f"seed {seed} action L1")
            elif "learning_rate" in history.columns:
                axes[3].plot(history["epoch"], history["learning_rate"], alpha=0.75, label=f"seed {seed} lr")

        axes[0].set_title(f"{name}: scheduled training loss")
        axes[1].set_title("Fixed final objective")
        axes[2].set_title("Validation / selection")
        axes[3].set_title("λ separation or LR")
        for axis in axes:
            axis.set_xlabel("epoch")
            axis.grid(True, alpha=0.25)
            axis.legend(fontsize=6)
        plt.tight_layout()
        plt.show()


def lambda_label_diagnostics(study: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for seed, run in study["seed_runs"].items():
        for trajectory in run["trajectories"]:
            lambdas = np.asarray(trajectory.get("lambdas", []), dtype=np.float32)
            if lambdas.size == 0:
                continue
            rows.append(
                {
                    "seed": int(seed),
                    "trajectory_id": trajectory.get("id"),
                    "strategy_name": trajectory.get("strategy_name"),
                    "variant": str(trajectory.get("variant")),
                    "trajectory_lambda": trajectory.get("trajectory_lambda"),
                    "lambda_min": float(np.nanmin(lambdas)),
                    "lambda_median": float(np.nanmedian(lambdas)),
                    "lambda_max": float(np.nanmax(lambdas)),
                    "lambda_unique_count": int(len(np.unique(lambdas))),
                    "lambda_objective": trajectory.get("lambda_objective"),
                }
            )
    return pd.DataFrame(rows)

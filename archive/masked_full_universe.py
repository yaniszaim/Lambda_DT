from __future__ import annotations

from copy import deepcopy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import random
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler

from metrics import compute_performance_metrics, compute_policy_diagnostics
from utils import ensure_dir, resolve_device, set_seed


_MASKED_TEACHER_CACHE: dict[str, dict[str, Any]] = {}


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


def _apply_training_asset_subset(
    bundle: dict[str, Any],
    data_config: dict[str, Any],
) -> dict[str, Any]:
    """Select a fixed development universe using only pre-validation membership."""
    subset_size_value = data_config.get("asset_subset_size")
    if subset_size_value in {None, "none", "None"}:
        return bundle

    subset_size = int(subset_size_value)
    asset_count = len(bundle["permnos"])
    if subset_size <= 0 or subset_size >= asset_count:
        return bundle

    selection_end_value = data_config.get("asset_subset_selection_end_date")
    if not selection_end_value:
        raise ValueError(
            "data.asset_subset_selection_end_date is required when asset_subset_size is set. "
            "The cutoff prevents validation/test membership from influencing development-universe selection."
        )

    dates = pd.DatetimeIndex(bundle["dates"])
    selection_mask = dates <= pd.Timestamp(selection_end_value)
    selection_start_value = data_config.get("asset_subset_selection_start_date")
    if selection_start_value:
        selection_mask &= dates >= pd.Timestamp(selection_start_value)
    if not bool(selection_mask.any()):
        raise ValueError("The configured asset-subset selection window contains no observations.")

    method = str(data_config.get("asset_subset_method", "training_coverage")).lower()
    if method not in {"training_coverage", "recent_training_coverage"}:
        raise ValueError(f"Unsupported asset subset method: {method}")

    coverage = bundle["tradable_mask"][selection_mask].sum(axis=0).astype(np.float64)
    permnos = np.asarray([str(value) for value in bundle["permnos"]])
    ranked = np.lexsort((permnos, -coverage))
    selected = np.sort(ranked[:subset_size])

    feature_count = len(bundle["feature_blocks"])
    states = np.asarray(bundle["states"])
    expected_state_dim = feature_count * asset_count
    if states.shape[1] != expected_state_dim:
        raise ValueError(
            f"Cannot subset states with shape {states.shape}; expected second dimension "
            f"{feature_count} feature blocks x {asset_count} assets = {expected_state_dim}."
        )

    subset = dict(bundle)
    subset["permnos"] = [bundle["permnos"][int(index)] for index in selected]
    subset["states"] = (
        states.reshape(len(states), feature_count, asset_count)[:, :, selected]
        .reshape(len(states), feature_count * subset_size)
        .astype(np.float32)
    )
    for key in ["returns", "forward_returns", "prices", "tradable_mask"]:
        subset[key] = np.asarray(bundle[key])[:, selected].astype(np.float32)
    subset["asset_subset"] = {
        "method": method,
        "size": subset_size,
        "selection_start_date": selection_start_value,
        "selection_end_date": str(selection_end_value),
    }
    return subset


def append_cash_asset(
    bundle: dict[str, Any],
    cash_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Append a deterministic cash sleeve without changing the cached CRSP arrays."""
    cash_config = cash_config or {}
    if not bool(cash_config.get("enabled", False)):
        return bundle

    label = str(cash_config.get("label", "CASH"))
    if label in {str(value) for value in bundle["permnos"]}:
        return bundle

    annual_return = float(cash_config.get("annual_return", 0.02))
    if annual_return <= -1.0:
        raise ValueError("The synthetic cash annual return must be greater than -100%.")
    daily_return = float(np.expm1(np.log1p(annual_return) / 252.0))

    out = dict(bundle)
    steps = len(bundle["dates"])
    asset_count = len(bundle["permnos"])
    feature_blocks = list(bundle["feature_blocks"])
    states = np.asarray(bundle["states"], dtype=np.float32)
    expected_state_dim = len(feature_blocks) * asset_count
    if states.shape[1] != expected_state_dim:
        raise ValueError(
            f"Cannot append cash to states with shape {states.shape}; expected "
            f"{len(feature_blocks)} x {asset_count} = {expected_state_dim} features."
        )

    cash_features = np.zeros((steps, len(feature_blocks), 1), dtype=np.float32)
    for block_index, block_name in enumerate(feature_blocks):
        if block_name.startswith("ret_") and block_name.endswith("d"):
            try:
                lag = int(block_name[4:-1])
            except ValueError:
                lag = 1
            cash_features[:, block_index, 0] = np.expm1(lag * np.log1p(daily_return))
        elif block_name == "tradable_mask":
            cash_features[:, block_index, 0] = 1.0

    state_blocks = states.reshape(steps, len(feature_blocks), asset_count)
    out["states"] = np.concatenate([state_blocks, cash_features], axis=2).reshape(steps, -1)
    out["permnos"] = [*bundle["permnos"], label]
    out["returns"] = np.column_stack(
        [np.asarray(bundle["returns"], dtype=np.float32), np.full(steps, daily_return, dtype=np.float32)]
    )
    out["forward_returns"] = np.column_stack(
        [
            np.asarray(bundle["forward_returns"], dtype=np.float32),
            np.full(steps, daily_return, dtype=np.float32),
        ]
    )
    out["prices"] = np.column_stack(
        [
            np.asarray(bundle["prices"], dtype=np.float32),
            np.cumprod(np.full(steps, 1.0 + daily_return, dtype=np.float64)).astype(np.float32),
        ]
    )
    out["tradable_mask"] = np.column_stack(
        [np.asarray(bundle["tradable_mask"], dtype=np.float32), np.ones(steps, dtype=np.float32)]
    )
    out["cash_asset"] = {
        "label": label,
        "index": len(out["permnos"]) - 1,
        "annual_return": annual_return,
        "daily_return": daily_return,
    }
    return out


def attach_ex_ante_factor_estimates(
    bundle: dict[str, Any],
    estimator_config: dict[str, Any] | None,
) -> dict[str, Any]:
    """Attach trailing, no-lookahead expected returns and a one-factor covariance model."""
    estimator_config = estimator_config or {}
    if not bool(estimator_config.get("enabled", False)):
        return bundle

    lookback = max(10, int(estimator_config.get("lookback", 126)))
    min_periods = max(5, int(estimator_config.get("min_periods", lookback // 2)))
    annualization = float(estimator_config.get("annualization", 252.0))
    return_shrinkage = float(np.clip(estimator_config.get("return_shrinkage", 0.35), 0.0, 1.0))
    prior_return = float(estimator_config.get("expected_return_prior", 0.06))
    default_volatility = max(float(estimator_config.get("default_volatility", 0.20)), 1e-4)
    minimum_idiosyncratic_variance = max(
        float(estimator_config.get("minimum_idiosyncratic_variance", 1e-4)),
        1e-8,
    )
    beta_clip = max(float(estimator_config.get("beta_clip", 3.0)), 0.1)

    returns = np.asarray(bundle["returns"], dtype=np.float64)
    mask = np.asarray(bundle["tradable_mask"], dtype=np.float64) > 0.5
    columns = [str(value) for value in bundle["permnos"]]
    cash_label = str(bundle.get("cash_asset", {}).get("label", "CASH"))
    cash_index = columns.index(cash_label) if cash_label in columns else None
    risky_columns = np.ones(len(columns), dtype=bool)
    if cash_index is not None:
        risky_columns[cash_index] = False

    masked = np.where(mask, returns, np.nan)
    risky_masked = masked[:, risky_columns]
    market_returns = np.nanmean(risky_masked, axis=1)
    market_returns = np.nan_to_num(market_returns, nan=prior_return / annualization)
    market_series = pd.Series(market_returns)
    market_variance = market_series.rolling(lookback, min_periods=min_periods).var(ddof=0)
    default_daily_variance = (default_volatility**2) / annualization
    market_variance = market_variance.fillna(default_daily_variance).clip(lower=1e-10)

    frame = pd.DataFrame(masked)
    rolling = frame.rolling(lookback, min_periods=min_periods)
    asset_mean = rolling.mean()
    asset_variance = rolling.var(ddof=0)
    return_lookbacks = [
        max(5, int(value))
        for value in estimator_config.get("return_lookbacks", [lookback])
    ]
    configured_return_weights = estimator_config.get("return_lookback_weights")
    if configured_return_weights is None:
        return_weights = np.full(len(return_lookbacks), 1.0 / len(return_lookbacks), dtype=np.float64)
    else:
        return_weights = np.asarray(configured_return_weights, dtype=np.float64)
        if return_weights.shape != (len(return_lookbacks),) or np.any(return_weights < 0.0):
            raise ValueError("return_lookback_weights must be non-negative and match return_lookbacks.")
        if float(return_weights.sum()) <= 0.0:
            raise ValueError("return_lookback_weights must contain at least one positive value.")
        return_weights = return_weights / return_weights.sum()
    return_means = [
        frame.rolling(window, min_periods=min(min_periods, window)).mean().to_numpy(dtype=np.float64)
        for window in return_lookbacks
    ]
    stacked_return_means = np.stack(return_means, axis=0)
    finite_return_means = np.isfinite(stacked_return_means)
    weighted_return_means = np.where(
        finite_return_means,
        stacked_return_means * return_weights[:, None, None],
        0.0,
    )
    available_return_weight = np.sum(
        finite_return_means * return_weights[:, None, None],
        axis=0,
    )
    blended_asset_mean = np.divide(
        weighted_return_means.sum(axis=0),
        available_return_weight,
        out=np.full_like(weighted_return_means[0], np.nan),
        where=available_return_weight > 0.0,
    )
    aligned_market = pd.DataFrame(
        np.where(np.isfinite(masked), market_returns[:, None], np.nan),
        index=frame.index,
        columns=frame.columns,
    )
    aligned_market_mean = aligned_market.rolling(lookback, min_periods=min_periods).mean()
    cross_mean = frame.mul(market_returns, axis=0).rolling(
        lookback,
        min_periods=min_periods,
    ).mean()
    covariance = cross_mean - asset_mean * aligned_market_mean

    raw_expected = blended_asset_mean * annualization
    raw_expected = np.nan_to_num(raw_expected, nan=prior_return, posinf=prior_return, neginf=prior_return)
    expected_returns = prior_return + return_shrinkage * (raw_expected - prior_return)
    expected_returns = np.clip(
        expected_returns,
        float(estimator_config.get("expected_return_floor", -0.25)),
        float(estimator_config.get("expected_return_ceiling", 0.50)),
    )

    factor_variance = market_variance.to_numpy(dtype=np.float64)[:, None] * annualization
    covariance_values = covariance.to_numpy(dtype=np.float64)
    daily_factor_variance = market_variance.to_numpy(dtype=np.float64)[:, None]
    beta = np.divide(
        covariance_values,
        daily_factor_variance,
        out=np.zeros_like(covariance_values),
        where=daily_factor_variance > 1e-12,
    )
    beta = np.clip(np.nan_to_num(beta, nan=0.0, posinf=beta_clip, neginf=-beta_clip), -beta_clip, beta_clip)
    annual_asset_variance = np.nan_to_num(
        asset_variance.to_numpy(dtype=np.float64) * annualization,
        nan=default_volatility**2,
        posinf=default_volatility**2,
        neginf=default_volatility**2,
    )
    idiosyncratic_variance = annual_asset_variance - np.square(beta) * factor_variance
    idiosyncratic_variance = np.clip(idiosyncratic_variance, minimum_idiosyncratic_variance, None)

    expected_returns = np.where(mask, expected_returns, 0.0)
    beta = np.where(mask, beta, 0.0)
    idiosyncratic_variance = np.where(mask, idiosyncratic_variance, 0.0)
    if cash_index is not None:
        cash_return = float(bundle["cash_asset"]["annual_return"])
        expected_returns[:, cash_index] = cash_return
        beta[:, cash_index] = 0.0
        idiosyncratic_variance[:, cash_index] = 0.0

    out = dict(bundle)
    out["ex_ante_expected_returns"] = expected_returns.astype(np.float32)
    out["ex_ante_idiosyncratic_variance"] = idiosyncratic_variance.astype(np.float32)
    out["ex_ante_factor_beta"] = beta.astype(np.float32)
    out["ex_ante_factor_variance"] = factor_variance.astype(np.float32)
    if bool(estimator_config.get("include_in_state", False)):
        feature_blocks = list(out["feature_blocks"])
        asset_count = len(out["permnos"])
        state_values = np.asarray(out["states"], dtype=np.float32)
        if state_values.shape[1] != len(feature_blocks) * asset_count:
            raise ValueError("Cannot append ex-ante state blocks because the state layout is inconsistent.")
        existing = state_values.reshape(len(state_values), len(feature_blocks), asset_count)
        factor_volatility = np.sqrt(np.clip(factor_variance, 0.0, None))
        factor_volatility = np.repeat(factor_volatility, asset_count, axis=1) * mask
        additions = np.stack(
            [
                expected_returns,
                np.sqrt(np.clip(idiosyncratic_variance, 0.0, None)),
                beta,
                factor_volatility,
            ],
            axis=1,
        ).astype(np.float32)
        out["states"] = np.concatenate([existing, additions], axis=1).reshape(len(state_values), -1)
        out["feature_blocks"] = [
            *feature_blocks,
            "ex_ante_expected_return",
            "ex_ante_idiosyncratic_volatility",
            "ex_ante_factor_beta",
            "ex_ante_factor_volatility",
        ]
    out["ex_ante_estimator"] = {
        "lookback": lookback,
        "return_lookbacks": return_lookbacks,
        "return_lookback_weights": return_weights.tolist(),
        "min_periods": min_periods,
        "annualization": annualization,
        "return_shrinkage": return_shrinkage,
        "expected_return_prior": prior_return,
        "default_volatility": default_volatility,
        "included_in_state": bool(estimator_config.get("include_in_state", False)),
    }
    return out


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
        bundle = {
            "dates": pd.to_datetime(metadata["dates"]),
            "permnos": [str(value) for value in metadata["permnos"]],
            "feature_blocks": metadata["feature_blocks"],
            "states": arrays["states"].astype(np.float32),
            "returns": arrays["returns"].astype(np.float32),
            "forward_returns": arrays["forward_returns"].astype(np.float32),
            "prices": arrays["prices"].astype(np.float32),
            "tradable_mask": arrays["tradable_mask"].astype(np.float32),
        }
        return _apply_training_asset_subset(bundle, data_config)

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

    return _apply_training_asset_subset(bundle, data_config)


def _normalize_masked(raw: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = mask > 0.5
    weights = np.where(valid, np.clip(raw, 0.0, None), 0.0).astype(np.float64)
    total = float(weights.sum())
    if total <= 1e-12:
        valid_count = max(int(valid.sum()), 1)
        return np.where(valid, 1.0 / valid_count, 0.0).astype(np.float32)
    return (weights / total).astype(np.float32)


def _project_capped_simplex(values: np.ndarray, caps: np.ndarray) -> np.ndarray:
    """Euclidean projection onto {w: sum(w)=1, 0<=w<=caps}."""
    values = np.asarray(values, dtype=np.float64)
    caps = np.clip(np.asarray(caps, dtype=np.float64), 0.0, None)
    if float(caps.sum()) < 1.0 - 1e-10:
        raise ValueError("Portfolio caps are infeasible: their sum is below one.")
    lower = float(np.min(values - caps)) - 1.0
    upper = float(np.max(values)) + 1.0
    for _ in range(64):
        midpoint = 0.5 * (lower + upper)
        projected = np.clip(values - midpoint, 0.0, caps)
        if float(projected.sum()) > 1.0:
            lower = midpoint
        else:
            upper = midpoint
    projected = np.clip(values - upper, 0.0, caps)
    total = float(projected.sum())
    if total <= 1e-12:
        valid = caps > 0.0
        projected[valid] = 1.0 / max(int(valid.sum()), 1)
        projected = np.minimum(projected, caps)
        total = float(projected.sum())
    residual = 1.0 - total
    if abs(residual) > 1e-8:
        room = np.clip(caps - projected, 0.0, None)
        if residual > 0.0 and float(room.sum()) > 0.0:
            projected += residual * room / float(room.sum())
        elif residual < 0.0 and float(projected.sum()) > 0.0:
            projected += residual * projected / float(projected.sum())
    return np.clip(projected, 0.0, caps).astype(np.float32)


def _solve_factor_utility_portfolio(
    expected_returns: np.ndarray,
    idiosyncratic_variance: np.ndarray,
    factor_beta: np.ndarray,
    factor_variance: float,
    risk_aversion: float,
    caps: np.ndarray,
    initial: np.ndarray,
    iterations: int,
    tolerance: float,
) -> np.ndarray:
    """Solve max mu'w-lambda*w'Sigma*w by projected gradient descent."""
    mu = np.asarray(expected_returns, dtype=np.float64)
    idio = np.clip(np.asarray(idiosyncratic_variance, dtype=np.float64), 0.0, None)
    beta = np.asarray(factor_beta, dtype=np.float64)
    factor_var = max(float(factor_variance), 0.0)
    lam = max(float(risk_aversion), 1e-8)
    caps = np.asarray(caps, dtype=np.float64)
    weights = _project_capped_simplex(np.asarray(initial, dtype=np.float64), caps).astype(np.float64)
    accelerated = weights.copy()
    momentum = 1.0
    lipschitz = 2.0 * lam * (float(idio.max(initial=0.0)) + factor_var * float(np.dot(beta, beta)))
    step_size = 1.0 / max(lipschitz, 1e-4)

    for _ in range(max(1, int(iterations))):
        factor_exposure = float(np.dot(beta, accelerated))
        gradient = 2.0 * lam * (idio * accelerated + factor_var * beta * factor_exposure) - mu
        updated = _project_capped_simplex(accelerated - step_size * gradient, caps).astype(np.float64)
        if float(np.abs(updated - weights).sum()) <= float(tolerance):
            weights = updated
            break
        next_momentum = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * momentum * momentum))
        accelerated = updated + ((momentum - 1.0) / next_momentum) * (updated - weights)
        weights = updated
        momentum = next_momentum
    return weights.astype(np.float32)


def _single_factor_utility_frontier_weights(
    variant: dict[str, Any],
    bundle: dict[str, Any],
) -> np.ndarray:
    required = {
        "ex_ante_expected_returns",
        "ex_ante_idiosyncratic_variance",
        "ex_ante_factor_beta",
        "ex_ante_factor_variance",
    }
    missing = sorted(required.difference(bundle))
    if missing:
        raise ValueError(
            "factor_utility requires trailing ex-ante estimates; missing " + ", ".join(missing)
        )

    mask = np.asarray(bundle["tradable_mask"], dtype=np.float32)
    expected = np.asarray(bundle["ex_ante_expected_returns"], dtype=np.float32)
    idio = np.asarray(bundle["ex_ante_idiosyncratic_variance"], dtype=np.float32)
    beta = np.asarray(bundle["ex_ante_factor_beta"], dtype=np.float32)
    factor_variance = np.asarray(bundle["ex_ante_factor_variance"], dtype=np.float32).reshape(-1)
    n_steps, n_assets = mask.shape
    weights = np.zeros((n_steps, n_assets), dtype=np.float32)
    risk_aversion = float(variant.get("risk_aversion", 1.0)) * float(variant.get("risk_scale", 1.0))
    rebalance = max(1, int(variant.get("rebalance", 21)))
    max_equity_weight = float(variant.get("max_equity_weight", 0.08))
    cash_cap = float(variant.get("cash_cap", 0.90))
    iterations = max(5, int(variant.get("optimizer_iterations", 60)))
    tolerance = max(float(variant.get("optimizer_tolerance", 1e-6)), 0.0)
    cash_label = str(bundle.get("cash_asset", {}).get("label", "CASH"))
    permnos = [str(value) for value in bundle["permnos"]]
    cash_index = permnos.index(cash_label) if cash_label in permnos else None

    current = np.zeros(n_assets, dtype=np.float32)
    for step in range(n_steps):
        active = mask[step] > 0.5
        if not bool(active.any()):
            continue
        if step % rebalance == 0 or float(current[active].sum()) <= 1e-8:
            caps = np.where(active, max_equity_weight, 0.0).astype(np.float64)
            if cash_index is not None and active[cash_index]:
                caps[cash_index] = cash_cap
            if float(caps.sum()) < 1.0:
                caps[active] = np.maximum(caps[active], 1.0 / int(active.sum()))
            if float(current[active].sum()) <= 1e-8:
                initial = np.where(active, 1.0 / int(active.sum()), 0.0)
            else:
                initial = _normalize_masked(current, mask[step])
            current = _solve_factor_utility_portfolio(
                expected_returns=expected[step],
                idiosyncratic_variance=idio[step],
                factor_beta=beta[step],
                factor_variance=float(factor_variance[step]),
                risk_aversion=risk_aversion,
                caps=caps,
                initial=initial,
                iterations=iterations,
                tolerance=tolerance,
            )
        current = _normalize_masked(current, mask[step])
        weights[step] = current
    return weights


def _factor_utility_frontier_weights(
    variant: dict[str, Any],
    bundle: dict[str, Any],
) -> np.ndarray:
    """Generate each estimator/constraint frontier once, then reuse it across lambdas."""
    lambda_grid = tuple(
        sorted(
            {
                float(value)
                for value in variant.get("lambda_grid", [variant.get("risk_aversion", 1.0)])
            }
        )
    )
    base_key = (
        int(len(bundle["dates"])),
        str(pd.Timestamp(bundle["dates"][0]).date()),
        str(pd.Timestamp(bundle["dates"][-1]).date()),
        float(variant.get("max_equity_weight", 0.08)),
        float(variant.get("cash_cap", 0.90)),
        float(variant.get("risk_scale", 1.0)),
        int(variant.get("rebalance", 21)),
        int(variant.get("optimizer_iterations", 60)),
        float(variant.get("optimizer_tolerance", 1e-6)),
        lambda_grid,
    )
    cache = bundle.setdefault("_factor_utility_weights_cache", {})
    if base_key not in cache:
        cache[base_key] = {
            lambda_value: _single_factor_utility_frontier_weights(
                {**variant, "risk_aversion": lambda_value},
                bundle,
            )
            for lambda_value in lambda_grid
        }
    requested = float(variant.get("risk_aversion", 1.0))
    if requested not in cache[base_key]:
        raise ValueError(f"Requested lambda {requested:g} is not in the factor-utility lambda grid.")
    return cache[base_key][requested]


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


def _cross_sectional_standardize(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    valid = mask > 0.5
    if int(valid.sum()) < 2:
        return np.zeros_like(values, dtype=np.float32)
    selected = np.nan_to_num(values[valid], nan=0.0, posinf=0.0, neginf=0.0).astype(np.float64)
    lower, upper = np.quantile(selected, [0.02, 0.98])
    selected = np.clip(selected, lower, upper)
    scale = max(float(selected.std(ddof=0)), 1e-6)
    standardized = np.zeros_like(values, dtype=np.float64)
    standardized[valid] = (selected - float(selected.mean())) / scale
    return standardized.astype(np.float32)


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
    if strategy_name == "factor_utility":
        lambda_grid = tuple(
            float(value)
            for value in config.get(
                "factor_utility_lambdas",
                config.get("objective_lambda_values", [0.05, 0.2, 1.0, 5.0, 20.0]),
            )
        )
        base_variants = config.get("factor_utility_base_variants")
        if base_variants is None:
            base_variants = [
                {
                    "max_equity_weight": max_equity_weight,
                    "cash_cap": cash_cap,
                    "rebalance": rebalance,
                }
                for max_equity_weight in config.get("factor_utility_max_equity_weights", [0.05, 0.08, 0.12])
                for cash_cap in config.get("factor_utility_cash_caps", [0.90])
                for rebalance in config.get("factor_utility_rebalance_days", [21])
            ]
        return [
            {
                **dict(base),
                "risk_aversion": float(risk_aversion),
                "risk_scale": float(config.get("factor_utility_risk_scale", 1.0)),
                "lambda_grid": lambda_grid,
                "optimizer_iterations": int(config.get("factor_utility_optimizer_iterations", 60)),
                "optimizer_tolerance": float(config.get("factor_utility_optimizer_tolerance", 1e-6)),
            }
            for base in base_variants
            for risk_aversion in lambda_grid
        ]
    if strategy_name == "utility_frontier":
        return [
            {
                "window": window,
                "top_k": top_k,
                "risk_aversion": risk_aversion,
                "risk_measure": risk_measure,
                "temperature": temperature,
            }
            for window in config.get("utility_windows", [60, 120])
            for top_k in config.get("utility_top_ks", [50, 150, 300])
            for risk_aversion in config.get(
                "utility_lambdas",
                config.get("objective_lambda_values", [0.05, 0.2, 1.0, 5.0, 20.0]),
            )
            for risk_measure in config.get("utility_risk_measures", ["downside", "variance"])
            for temperature in config.get("utility_temperatures", [4.0])
        ]
    if strategy_name == "frontier_blend":
        base_variants = config.get("frontier_base_variants")
        if base_variants is None:
            base_variants = [
                {
                    "window": window,
                    "aggressive_top_k": aggressive_top_k,
                    "defensive_top_k": defensive_top_k,
                    "risk_power": risk_power,
                    "aggressive_style": aggressive_style,
                    "defensive_style": defensive_style,
                    "temperature": temperature,
                    "blend_power": blend_power,
                }
                for window in config.get("frontier_windows", [20, 60, 120])
                for aggressive_top_k in config.get("frontier_aggressive_top_ks", [10, 25, 50])
                for defensive_top_k in config.get("frontier_defensive_top_ks", [150, None])
                for risk_power in config.get("frontier_risk_powers", [1.0, 2.0])
                for aggressive_style in config.get("frontier_aggressive_styles", ["momentum"])
                for defensive_style in config.get("frontier_defensive_styles", ["low_volatility"])
                for temperature in config.get("frontier_temperatures", [2.0])
                for blend_power in config.get("frontier_blend_powers", [1.0])
            ]
        lambda_values = config.get(
            "frontier_lambdas",
            config.get("objective_lambda_values", [0.05, 0.2, 1.0, 5.0, 20.0]),
        )
        lambda_low = float(min(lambda_values))
        lambda_high = float(max(lambda_values))
        variants = []
        for base_index, raw_base in enumerate(base_variants):
            base = dict(raw_base)
            base.setdefault("base_index", base_index)
            base.setdefault("lambda_low", lambda_low)
            base.setdefault("lambda_high", lambda_high)
            for risk_aversion in lambda_values:
                variants.append({**base, "risk_aversion": float(risk_aversion)})
        return variants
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


def _evenly_spaced_variants(variants: list[dict[str, Any]], limit: int | None) -> list[dict[str, Any]]:
    if limit is None or int(limit) >= len(variants):
        return list(variants)
    limit = max(1, int(limit))
    indices = np.linspace(0, len(variants) - 1, num=limit, dtype=int)
    return [variants[int(index)] for index in indices]


def build_strategy_variant_catalog(config: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Build a deterministic, strategy-balanced teacher catalog."""
    strategy_caps = {
        str(name): int(limit)
        for name, limit in config.get("strategy_variant_caps", {}).items()
        if limit is not None
    }
    default_cap = config.get("max_variants_per_strategy")
    selected_by_strategy: dict[str, list[dict[str, Any]]] = {}
    for strategy_name in config["strategies"]:
        variants = _strategy_variants(strategy_name, config)
        cap = strategy_caps.get(strategy_name, default_cap)
        selected_by_strategy[strategy_name] = _evenly_spaced_variants(variants, cap)

    max_trajectories = config.get("max_trajectories")
    if max_trajectories is None:
        return [
            (strategy_name, variant)
            for strategy_name in config["strategies"]
            for variant in selected_by_strategy[strategy_name]
        ]

    max_trajectories = max(1, int(max_trajectories))
    selection_mode = str(config.get("trajectory_selection_mode", "prefix")).lower()
    if selection_mode not in {"balanced", "round_robin", "stratified"}:
        catalog = [
            (strategy_name, variant)
            for strategy_name in config["strategies"]
            for variant in selected_by_strategy[strategy_name]
        ]
        return catalog[:max_trajectories]

    catalog: list[tuple[str, dict[str, Any]]] = []
    position = 0
    while len(catalog) < max_trajectories:
        added = False
        for strategy_name in config["strategies"]:
            variants = selected_by_strategy[strategy_name]
            if position < len(variants):
                catalog.append((strategy_name, variants[position]))
                added = True
                if len(catalog) >= max_trajectories:
                    break
        if not added:
            break
        position += 1
    return catalog


def strategy_variant_catalog_summary(config: dict[str, Any]) -> pd.DataFrame:
    selected = build_strategy_variant_catalog(config)
    selected_counts = pd.Series([name for name, _ in selected]).value_counts()
    rows = []
    for strategy_name in config["strategies"]:
        rows.append(
            {
                "strategy_name": strategy_name,
                "candidate_variants": len(_strategy_variants(strategy_name, config)),
                "selected_trajectories": int(selected_counts.get(strategy_name, 0)),
            }
        )
    return pd.DataFrame(rows)


def _variant_suffix(variant: dict[str, Any]) -> str:
    if not variant:
        return ""
    return "_" + "_".join(f"{key}-{value:g}" if isinstance(value, float) else f"{key}-{value}" for key, value in sorted(variant.items()))


def _stable_seed(*values: Any) -> int:
    payload = json.dumps(values, sort_keys=True, default=str)
    return int(hashlib.sha256(payload.encode("utf-8")).hexdigest()[:8], 16)


def _segmented_returns_to_go(
    rewards: np.ndarray,
    dates: pd.DatetimeIndex,
    segment_end_dates: list[str] | None,
) -> np.ndarray:
    """Compute RTG independently inside predeclared chronological segments."""
    rewards = np.asarray(rewards, dtype=np.float32)
    if not segment_end_dates:
        return rewards[::-1].cumsum()[::-1].astype(np.float32)

    ordered_ends = sorted(pd.Timestamp(value) for value in segment_end_dates)
    boundaries = [0]
    for end_date in ordered_ends:
        boundary = int(np.searchsorted(dates.to_numpy(), np.datetime64(end_date), side="right"))
        boundary = max(boundaries[-1], min(boundary, len(rewards)))
        if boundary > boundaries[-1]:
            boundaries.append(boundary)
    if boundaries[-1] < len(rewards):
        boundaries.append(len(rewards))

    returns_to_go = np.zeros_like(rewards, dtype=np.float32)
    for start, end in zip(boundaries[:-1], boundaries[1:]):
        segment = rewards[start:end]
        returns_to_go[start:end] = segment[::-1].cumsum()[::-1]
    return returns_to_go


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


def _rolling_downside_deviation(returns: np.ndarray, mask: np.ndarray, window: int) -> np.ndarray:
    downside_squared = np.square(np.minimum(np.where(mask > 0.5, returns, np.nan), 0.0))
    frame = pd.DataFrame(downside_squared)
    downside = (
        frame.rolling(int(window), min_periods=max(10, int(window) // 2))
        .mean()
        .fillna(0.0)
        .clip(lower=0.0)
    )
    return np.sqrt(downside.to_numpy(dtype=np.float32)) * math.sqrt(252.0)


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

    if strategy_name == "factor_utility":
        return _factor_utility_frontier_weights(variant, bundle)

    if strategy_name == "utility_frontier":
        window = int(variant.get("window", 120))
        top_k = _optional_int(variant.get("top_k", 150), default=150)
        risk_aversion = float(variant.get("risk_aversion", 1.0))
        risk_measure = str(variant.get("risk_measure", "downside")).lower()
        temperature = float(variant.get("temperature", 4.0))
        annual_return = rolling[window]["mean"] * 252.0
        cache = rolling.setdefault("__cache__", {})
        if risk_measure == "variance":
            risk = np.square(rolling[window]["std"]) * 252.0
        elif risk_measure == "cvar":
            cache_key = ("cvar_loss", window, 0.10)
            if cache_key not in cache:
                cache[cache_key] = _rolling_cvar_loss(returns, mask, window, 0.10)
            risk = cache[cache_key] * math.sqrt(252.0)
        else:
            cache_key = ("downside_deviation", window)
            if cache_key not in cache:
                cache[cache_key] = _rolling_downside_deviation(returns, mask, window)
            risk = cache[cache_key]
        utility = annual_return - risk_aversion * risk
        for step in range(n_steps):
            weights[step] = _softmax_masked(
                utility[step],
                mask[step],
                temperature=temperature,
                top_k=top_k,
            )
        return weights

    if strategy_name == "frontier_blend":
        window = int(variant.get("window", 60))
        aggressive_top_k = _optional_int(variant.get("aggressive_top_k", 25), default=25)
        defensive_top_k = _optional_int(variant.get("defensive_top_k"), default=None)
        risk_power = float(variant.get("risk_power", 2.0))
        aggressive_style = str(variant.get("aggressive_style", "momentum")).lower()
        defensive_style = str(variant.get("defensive_style", "low_volatility")).lower()
        temperature = float(variant.get("temperature", 2.0))
        blend_power = max(float(variant.get("blend_power", 1.0)), 1e-6)
        risk_aversion = max(float(variant.get("risk_aversion", 1.0)), 1e-8)
        lambda_low = max(float(variant.get("lambda_low", 0.05)), 1e-8)
        lambda_high = max(float(variant.get("lambda_high", 20.0)), lambda_low * (1.0 + 1e-6))
        blend = (
            (math.log(risk_aversion) - math.log(lambda_low))
            / (math.log(lambda_high) - math.log(lambda_low))
        )
        blend = float(np.clip(blend, 0.0, 1.0) ** blend_power)

        annual_return = rolling[window]["mean"] * 252.0
        momentum = rolling[window]["momentum"]
        annual_volatility = rolling[window]["std"] * math.sqrt(252.0)
        for step in range(n_steps):
            if aggressive_style in {"mean_return", "return"}:
                aggressive_score = annual_return[step]
            elif aggressive_style in {"sharpe", "risk_adjusted"}:
                aggressive_score = annual_return[step] / np.clip(annual_volatility[step], 1e-4, None)
            else:
                aggressive_score = momentum[step]
            aggressive_score = _cross_sectional_standardize(aggressive_score, mask[step])
            aggressive = _softmax_masked(
                aggressive_score,
                mask[step],
                temperature=temperature,
                top_k=aggressive_top_k,
            )

            if defensive_style in {"equal_weight", "equal"}:
                defensive_raw = np.ones_like(annual_volatility[step], dtype=np.float32)
            elif defensive_style in {"inverse_variance", "minimum_variance"}:
                defensive_raw = 1.0 / np.clip(annual_volatility[step], 1e-4, None) ** max(2.0, risk_power)
            else:
                defensive_raw = 1.0 / np.clip(annual_volatility[step], 1e-4, None) ** risk_power
            defensive = _top_k_normalize_masked(
                defensive_raw,
                mask[step],
                top_k=defensive_top_k,
            )
            weights[step] = _normalize_masked(
                (1.0 - blend) * aggressive + blend * defensive,
                mask[step],
            )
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
    rolling_variance = (
        frame.rolling(window, min_periods=min_periods)
        .var(ddof=0)
        .bfill()
        .fillna(0.0)
        .to_numpy()
        .T
        * 252.0
    )
    measure = str(risk_measure).lower()
    if measure == "downside":
        risk_score = downside_risk
    elif measure == "variance":
        risk_score = rolling_variance
    elif measure in {"volatility", "standard_deviation", "std"}:
        risk_score = np.sqrt(np.maximum(rolling_variance, 0.0))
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
    fit_length: int | None = None,
) -> None:
    values = np.asarray(sorted(float(value) for value in lambda_values), dtype=np.float32)
    if mode in {
        "variant_risk_aversion",
        "paired_utility",
        "paired_utility_parameter",
    }:
        for trajectory in trajectories:
            variant = trajectory.get("variant", {})
            raw_label = variant.get("risk_aversion", variant.get("teacher_lambda"))
            if raw_label is None:
                raise ValueError(
                    "variant_risk_aversion labels require every teacher variant to define "
                    "'risk_aversion' or 'teacher_lambda'."
                )
            raw_label = float(raw_label)
            nearest_index = int(np.argmin(np.abs(np.log(values) - math.log(max(raw_label, 1e-8)))))
            label = float(values[nearest_index])
            if not np.isclose(label, raw_label, rtol=1e-5, atol=1e-7):
                raise ValueError(
                    f"Teacher risk_aversion={raw_label:g} is not present in objective_lambda_values."
                )
            trajectory["lambdas"] = np.full(len(trajectory["rewards"]), label, dtype=np.float32)
            trajectory["trajectory_lambda"] = label
            trajectory["lambda_objective"] = "paired_teacher_return_minus_lambda_risk"
            trajectory["teacher_quality"] = np.ones(len(trajectory["rewards"]), dtype=np.float32)
        return

    rewards = np.stack([trajectory["rewards"] for trajectory in trajectories], axis=0)
    rolling_return, risk_score = _rolling_reward_objective(
        rewards,
        int(window),
        risk_measure=risk_measure,
        cvar_alpha=cvar_alpha,
        risk_weights=risk_weights,
    )
    utilities = rolling_return[:, :, None] - values[None, None, :] * risk_score[:, :, None]
    fit_length = rewards.shape[1] if fit_length is None else max(1, min(int(fit_length), rewards.shape[1]))

    def quality_from_regret(regret_values: np.ndarray) -> np.ndarray:
        fit_values = regret_values[:, :fit_length]
        positive = fit_values[np.isfinite(fit_values) & (fit_values > 1e-8)]
        scale = float(np.median(positive)) if positive.size else 1.0
        scale = max(scale, 1e-6)
        return np.clip(np.exp(-np.maximum(regret_values, 0.0) / scale), 0.05, 1.0).astype(np.float32)

    if mode in {"trajectory_objective", "trajectory_wise_objective"}:
        trajectory_return = rewards[:, :fit_length].mean(axis=1) * 252.0
        trajectory_risk = risk_score[:, :fit_length].mean(axis=1)
        trajectory_utility = trajectory_return[:, None] - values[None, :] * trajectory_risk[:, None]
        best_by_lambda = trajectory_utility.max(axis=0, keepdims=True)
        regret = best_by_lambda - trajectory_utility
        label_indices = np.argmin(regret, axis=1)
        labels = values[label_indices]
        time_regret = utilities.max(axis=0, keepdims=True) - utilities
        selected_time_regret = np.take_along_axis(
            time_regret,
            np.broadcast_to(label_indices[:, None, None], (len(trajectories), rewards.shape[1], 1)),
            axis=2,
        ).squeeze(-1)
        quality = quality_from_regret(selected_time_regret)
        for trajectory, label, trajectory_quality in zip(trajectories, labels, quality):
            trajectory["lambdas"] = np.full(len(trajectory["rewards"]), float(label), dtype=np.float32)
            trajectory["trajectory_lambda"] = float(label)
            trajectory["lambda_objective"] = f"return_minus_lambda_{risk_measure}_risk"
            trajectory["teacher_quality"] = trajectory_quality
        return

    if mode in {"objective", "stepwise_objective", "step_wise_objective"}:
        best_by_time_lambda = utilities.max(axis=0, keepdims=True)
        regret = best_by_time_lambda - utilities
        label_indices = np.argmin(regret, axis=2)
        selected_regret = np.take_along_axis(regret, label_indices[:, :, None], axis=2).squeeze(-1)
        quality = quality_from_regret(selected_regret)
        for trajectory, indices, trajectory_quality in zip(trajectories, label_indices, quality):
            trajectory["lambdas"] = values[indices].astype(np.float32)
            trajectory["trajectory_lambda"] = np.nan
            trajectory["lambda_objective"] = f"return_minus_lambda_{risk_measure}_risk"
            trajectory["teacher_quality"] = trajectory_quality
        return

    raise ValueError(f"Unsupported objective lambda mode: {mode}")


def apply_lambda_label_ablation(
    trajectories: list[dict[str, Any]],
    mode: str,
    seed: int = 90210,
    constant_value: float = 1.0,
) -> None:
    """Apply a deterministic label control while preserving teacher actions."""
    mode = str(mode).lower()
    if mode in {"", "none", "real", "objective"}:
        return
    if not trajectories:
        raise ValueError("Cannot apply a lambda-label ablation to an empty trajectory list.")

    rng = np.random.default_rng(int(seed))
    labels = [np.asarray(trajectory["lambdas"], dtype=np.float32).copy() for trajectory in trajectories]

    if mode in {"constant", "fixed"}:
        for trajectory in trajectories:
            trajectory["lambdas"] = np.full_like(
                np.asarray(trajectory["lambdas"], dtype=np.float32),
                float(constant_value),
            )
            trajectory["trajectory_lambda"] = float(constant_value)
            trajectory["lambda_objective"] = f"constant_control_{float(constant_value):g}"
        return

    if mode in {"reverse", "reversed", "invert", "inverted"}:
        unique_values = np.unique(np.concatenate(labels)).astype(np.float32)
        if len(unique_values) < 2:
            raise ValueError("Reversing lambda labels requires at least two distinct values.")
        reversed_values = unique_values[::-1]
        for trajectory, label in zip(trajectories, labels):
            label_indices = np.searchsorted(unique_values, label)
            reversed_label = reversed_values[label_indices].astype(np.float32, copy=True)
            trajectory["lambdas"] = reversed_label
            trajectory["trajectory_lambda"] = (
                float(reversed_label.reshape(-1)[0])
                if np.allclose(reversed_label, reversed_label.reshape(-1)[0])
                else np.nan
            )
            trajectory["lambda_objective"] = "reversed_lambda_labels"
        return

    if mode not in {"shuffle", "shuffled", "permute", "permuted"}:
        raise ValueError(f"Unsupported lambda-label ablation: {mode}")

    trajectory_wise = all(
        label.size > 0 and np.allclose(label, label.reshape(-1)[0])
        for label in labels
    )
    if trajectory_wise:
        shuffled_values = np.asarray([label.reshape(-1)[0] for label in labels], dtype=np.float32)
        rng.shuffle(shuffled_values)
        for trajectory, shuffled_value in zip(trajectories, shuffled_values):
            trajectory["lambdas"] = np.full_like(
                np.asarray(trajectory["lambdas"], dtype=np.float32),
                float(shuffled_value),
            )
            trajectory["trajectory_lambda"] = float(shuffled_value)
            trajectory["lambda_objective"] = "shuffled_trajectory_labels"
        return

    lengths = [len(label) for label in labels]
    shuffled_values = np.concatenate(labels)
    rng.shuffle(shuffled_values)
    offset = 0
    for trajectory, length in zip(trajectories, lengths):
        trajectory["lambdas"] = shuffled_values[offset : offset + length].astype(np.float32, copy=True)
        trajectory["trajectory_lambda"] = np.nan
        trajectory["lambda_objective"] = "shuffled_stepwise_labels"
        offset += length


def apply_rtg_label_ablation(
    trajectories: list[dict[str, Any]],
    mode: str,
    seed: int = 90210,
    constant_value: float = 0.0,
) -> None:
    """Break the RTG/action relationship while preserving teacher actions."""
    mode = str(mode).lower()
    if mode in {"", "none", "real", "observed"}:
        return
    if not trajectories:
        raise ValueError("Cannot apply an RTG ablation to an empty trajectory list.")

    if mode in {"constant", "fixed", "zero"}:
        value = 0.0 if mode == "zero" else float(constant_value)
        for trajectory in trajectories:
            trajectory["returns_to_go"] = np.full_like(
                np.asarray(trajectory["returns_to_go"], dtype=np.float32),
                value,
            )
            trajectory["rtg_ablation"] = f"constant_{value:g}"
        return

    if mode in {
        "within_lambda",
        "within_lambda_shuffle",
        "within_lambda_trajectory_shuffle",
        "lambda_preserving_shuffle",
    }:
        rng = np.random.default_rng(int(seed))
        groups: dict[float, list[int]] = {}
        source_values = []
        for trajectory_index, trajectory in enumerate(trajectories):
            labels = np.asarray(trajectory.get("lambdas", []), dtype=np.float32)
            if labels.size == 0 or not np.allclose(labels, labels.reshape(-1)[0]):
                raise ValueError(
                    "Within-lambda RTG shuffling requires trajectory-wise constant lambda labels."
                )
            groups.setdefault(float(labels.reshape(-1)[0]), []).append(
                int(trajectory_index)
            )
            source_values.append(
                np.asarray(trajectory["returns_to_go"], dtype=np.float32).copy()
            )

        singleton_lambdas = [value for value, indices in groups.items() if len(indices) < 2]
        if singleton_lambdas:
            formatted = ", ".join(f"{value:g}" for value in singleton_lambdas)
            raise ValueError(
                "Within-lambda RTG shuffling needs at least two quality trajectories "
                f"per lambda; singleton groups: {formatted}."
            )

        for lambda_value, indices in sorted(groups.items()):
            shift = int(rng.integers(1, len(indices)))
            source_indices = np.roll(np.asarray(indices, dtype=int), shift)
            for target_index, source_index in zip(indices, source_indices):
                trajectories[target_index]["returns_to_go"] = source_values[
                    int(source_index)
                ].copy()
                trajectories[target_index]["rtg_ablation"] = (
                    f"within_lambda_shuffle_{float(lambda_value):g}_{int(seed)}"
                )
        return

    if mode in {"shuffle", "shuffled", "permute", "permuted"}:
        rng = np.random.default_rng(int(seed))
        source_values = [
            np.asarray(trajectory["returns_to_go"], dtype=np.float32).copy()
            for trajectory in trajectories
        ]
        lengths = {len(values) for values in source_values}
        if len(lengths) != 1:
            raise ValueError(
                "Cross-trajectory RTG shuffling requires equal-length trajectories."
            )
        permutation = rng.permutation(len(trajectories))
        if len(permutation) > 1 and np.array_equal(
            permutation, np.arange(len(permutation))
        ):
            permutation = np.roll(permutation, 1)
        for target_index, source_index in enumerate(permutation):
            trajectories[target_index]["returns_to_go"] = source_values[
                int(source_index)
            ].copy()
            trajectories[target_index]["rtg_ablation"] = (
                f"cross_trajectory_shuffle_{int(seed)}"
            )
        return

    if mode in {"within", "within_trajectory", "within_trajectory_shuffle"}:
        rng = np.random.default_rng(int(seed))
        for trajectory in trajectories:
            values = np.asarray(
                trajectory["returns_to_go"], dtype=np.float32
            ).copy()
            rng.shuffle(values)
            trajectory["returns_to_go"] = values
            trajectory["rtg_ablation"] = f"within_trajectory_shuffle_{int(seed)}"
        return

    raise ValueError(f"Unsupported RTG-label ablation: {mode}")


def apply_fixed_cash_trajectory_relabel(
    trajectories: list[dict[str, Any]],
    bundle: dict[str, Any],
    fixed_cash_weight: float | None,
    rtg_segment_end_dates: list[str] | None = None,
) -> None:
    """Hold cash constant without regenerating otherwise identical teacher actions."""
    if fixed_cash_weight is None:
        return
    fixed_cash_weight = float(fixed_cash_weight)
    if not 0.0 <= fixed_cash_weight <= 1.0:
        raise ValueError("fixed_cash_weight_relabel must be in [0, 1].")
    cash_label = str(bundle.get("cash_asset", {}).get("label", "CASH"))
    try:
        cash_index = list(bundle["permnos"]).index(cash_label)
    except ValueError as error:
        raise ValueError("Fixed-cash relabeling requires a CASH asset in the market bundle.") from error

    mask = np.asarray(bundle["tradable_mask"], dtype=np.float32)
    forward_returns = np.asarray(bundle["forward_returns"], dtype=np.float32)
    dates = pd.DatetimeIndex(bundle["dates"])
    for trajectory in trajectories:
        actions = np.asarray(trajectory["actions"], dtype=np.float32)
        risky_mask = mask.copy()
        risky_mask[:, cash_index] = 0.0
        risky = actions * risky_mask
        risky_sum = risky.sum(axis=1, keepdims=True)
        risky_available = risky_sum[:, 0] > 1e-8
        cash_available = mask[:, cash_index] > 0.0
        target_cash = np.where(cash_available, fixed_cash_weight, 0.0).astype(np.float32)
        target_cash = np.where(cash_available & ~risky_available, 1.0, target_cash)
        risky = np.divide(
            risky,
            np.clip(risky_sum, 1e-8, None),
            out=np.zeros_like(risky),
            where=risky_sum > 1e-8,
        )
        actions = risky * (1.0 - target_cash)[:, None]
        actions[:, cash_index] = target_cash
        rewards = np.sum(actions * forward_returns, axis=1).astype(np.float32)
        storage_dtype = np.asarray(trajectory["actions"]).dtype
        trajectory["actions"] = actions.astype(storage_dtype)
        trajectory["rewards"] = rewards
        trajectory["returns_to_go"] = _segmented_returns_to_go(
            rewards,
            dates,
            rtg_segment_end_dates,
        )
        trajectory["risk_proxy"] = np.square(np.minimum(rewards, 0.0)).astype(np.float32)
        trajectory["fixed_cash_weight"] = fixed_cash_weight


def aggregate_lambda_teacher_ensembles(
    trajectories: list[dict[str, Any]],
    bundle: dict[str, Any],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    ensemble_config = config.get("lambda_teacher_ensemble", {})
    if not bool(ensemble_config.get("enabled", False)):
        return trajectories

    groups: dict[float, list[dict[str, Any]]] = {}
    for trajectory in trajectories:
        labels = np.asarray(trajectory.get("lambdas", []), dtype=np.float32)
        if labels.size == 0 or not np.allclose(labels, labels.reshape(-1)[0]):
            raise ValueError("Lambda teacher ensembles require trajectory-wise constant labels.")
        groups.setdefault(float(labels.reshape(-1)[0]), []).append(trajectory)

    minimum_members = max(1, int(ensemble_config.get("minimum_members", 2)))
    action_storage_dtype = (
        np.float16
        if str(config.get("action_storage_dtype", "float32")).lower() in {"float16", "half", "fp16"}
        else np.float32
    )
    mask = np.asarray(bundle["tradable_mask"], dtype=np.float32)
    forward_returns = np.asarray(bundle["forward_returns"], dtype=np.float32)
    dates = pd.DatetimeIndex(bundle["dates"])
    fixed_cash_weight = ensemble_config.get("fixed_cash_weight")
    cash_index = None
    if fixed_cash_weight is not None:
        fixed_cash_weight = float(fixed_cash_weight)
        if not 0.0 <= fixed_cash_weight <= 1.0:
            raise ValueError("lambda_teacher_ensemble.fixed_cash_weight must be in [0, 1].")
        cash_label = str(bundle.get("cash_asset", {}).get("label", "CASH"))
        try:
            cash_index = list(bundle["permnos"]).index(cash_label)
        except ValueError as error:
            raise ValueError(
                "Fixed-cash teacher ensembles require the configured cash asset in bundle['permnos']."
            ) from error
    ensembles = []
    for lambda_value, members in sorted(groups.items()):
        if len(members) < minimum_members:
            raise ValueError(
                f"Lambda {lambda_value:g} has {len(members)} source teachers; "
                f"at least {minimum_members} are required."
            )
        actions = np.mean(
            np.stack([np.asarray(member["actions"], dtype=np.float32) for member in members], axis=0),
            axis=0,
            dtype=np.float32,
        )
        actions *= mask
        actions /= np.clip(actions.sum(axis=1, keepdims=True), 1e-8, None)
        if fixed_cash_weight is not None:
            cash_available = mask[:, cash_index] > 0.0
            risky_mask = mask.copy()
            risky_mask[:, cash_index] = 0.0
            risky_actions = actions * risky_mask
            risky_sum = risky_actions.sum(axis=1, keepdims=True)
            risky_available = risky_sum[:, 0] > 1e-8
            target_cash = np.where(cash_available, fixed_cash_weight, 0.0).astype(np.float32)
            target_cash = np.where(cash_available & ~risky_available, 1.0, target_cash)
            risky_budget = 1.0 - target_cash
            risky_actions = np.divide(
                risky_actions,
                np.clip(risky_sum, 1e-8, None),
                out=np.zeros_like(risky_actions),
                where=risky_sum > 1e-8,
            )
            actions = risky_actions * risky_budget[:, None]
            actions[:, cash_index] = target_cash
        rewards = np.sum(actions * forward_returns, axis=1).astype(np.float32)
        quality_values = [
            np.asarray(member.get("teacher_quality", np.ones(len(rewards))), dtype=np.float32)
            for member in members
        ]
        ensembles.append(
            {
                "id": f"lambda_consensus_{lambda_value:g}",
                "strategy_name": "lambda_teacher_consensus",
                "variant": {
                    "risk_aversion": float(lambda_value),
                    "teacher_lambda": float(lambda_value),
                    "ensemble_members": int(len(members)),
                    "fixed_cash_weight": fixed_cash_weight,
                },
                "dates": np.asarray(dates),
                "actions": actions.astype(action_storage_dtype),
                "action_masks": mask.copy() if bool(config.get("store_action_masks", True)) else None,
                "rewards": rewards,
                "returns_to_go": _segmented_returns_to_go(
                    rewards,
                    dates,
                    config.get("rtg_segment_end_dates"),
                ),
                "risk_proxy": np.square(np.minimum(rewards, 0.0)).astype(np.float32),
                "lambdas": np.full(len(rewards), float(lambda_value), dtype=np.float32),
                "trajectory_lambda": float(lambda_value),
                "lambda_objective": "consensus_return_minus_lambda_risk",
                "teacher_quality": np.mean(np.stack(quality_values, axis=0), axis=0).astype(np.float32),
                "source_teacher_count": int(len(members)),
                "source_teacher_ids": [str(member.get("id")) for member in members],
                "tickers": list(bundle["permnos"]),
            }
        )
    return ensembles


def generate_masked_trajectories(bundle: dict[str, Any], config: dict[str, Any], start_date: str, end_date: str) -> list[dict[str, Any]]:
    dates = pd.DatetimeIndex(bundle["dates"])
    date_mask = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    indices = np.flatnonzero(date_mask)
    if len(indices) == 0:
        raise ValueError(f"No dates found for trajectory range {start_date} to {end_date}.")

    sliced_bundle = {**bundle}
    time_aligned_keys = [
        "dates",
        "states",
        "returns",
        "forward_returns",
        "prices",
        "tradable_mask",
        "ex_ante_expected_returns",
        "ex_ante_idiosyncratic_variance",
        "ex_ante_factor_beta",
        "ex_ante_factor_variance",
    ]
    for key in time_aligned_keys:
        if key not in bundle:
            continue
        sliced_bundle[key] = bundle[key][indices] if key != "dates" else dates[indices]

    variant_catalog = build_strategy_variant_catalog(config)

    windows = []
    for _, variant in variant_catalog:
        for key in ["lookback", "window", "short_window", "long_window"]:
            if key in variant:
                windows.append(int(variant[key]))
    windows = windows or [20, 60, 120]
    rolling = _rolling_arrays(sliced_bundle, windows)

    trajectories = []
    store_action_masks = bool(config.get("store_action_masks", True))
    action_storage_dtype = (
        np.float16
        if str(config.get("action_storage_dtype", "float32")).lower() in {"float16", "half", "fp16"}
        else np.float32
    )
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
                "actions": weights.astype(action_storage_dtype),
                "action_masks": sliced_bundle["tradable_mask"].astype(np.float32) if store_action_masks else None,
                "rewards": rewards,
                "returns_to_go": _segmented_returns_to_go(
                    rewards,
                    pd.DatetimeIndex(sliced_bundle["dates"]),
                    config.get("rtg_segment_end_dates"),
                ),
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
    trajectories = aggregate_lambda_teacher_ensembles(
        trajectories=trajectories,
        bundle=sliced_bundle,
        config=config,
    )
    apply_lambda_label_ablation(
        trajectories=trajectories,
        mode=str(config.get("lambda_label_ablation", "none")),
        seed=int(config.get("lambda_label_ablation_seed", 90210)),
        constant_value=float(config.get("constant_lambda_value", 1.0)),
    )
    # Strategy caches can be as large as the trajectory set and are no longer
    # needed once action arrays have been materialized.
    sliced_bundle.pop("_factor_utility_weights_cache", None)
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
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    counts = finite.sum(axis=0)
    safe_values = np.where(finite, values, 0.0)
    mean = np.divide(
        safe_values.sum(axis=0),
        counts,
        out=np.zeros(values.shape[1:], dtype=np.float64),
        where=counts > 0,
    )
    centered = np.where(finite, values - mean, 0.0)
    variance = np.divide(
        np.square(centered).sum(axis=0),
        counts,
        out=np.ones(values.shape[1:], dtype=np.float64),
        where=counts > 0,
    )
    std = np.sqrt(np.clip(variance, 0.0, None))
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std >= 1e-6), std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def transform_lambda_values(values: np.ndarray) -> np.ndarray:
    return np.log10(np.clip(values, 1e-6, None)).astype(np.float32)


def _paired_teacher_group_key(trajectory: dict[str, Any]) -> str:
    """Identify trajectories that differ only by their utility lambda."""
    variant = dict(trajectory.get("variant", {}))
    for key in ["risk_aversion", "teacher_lambda", "lambda_grid"]:
        variant.pop(key, None)
    payload = {
        "strategy_name": str(trajectory.get("strategy_name", "")),
        "variant": variant,
    }
    return json.dumps(payload, sort_keys=True, default=str)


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
        normalizer_fit_length: int | None = None,
        ex_ante_expected_returns: np.ndarray | None = None,
        ex_ante_idiosyncratic_variance: np.ndarray | None = None,
        ex_ante_factor_beta: np.ndarray | None = None,
        ex_ante_factor_variance: np.ndarray | None = None,
        paired_lambda_targets: dict[str, Any] | None = None,
    ) -> None:
        self.states = states.astype(np.float32)
        self.forward_returns = None if forward_returns is None else forward_returns.astype(np.float32)
        self.ex_ante_expected_returns = (
            None if ex_ante_expected_returns is None else ex_ante_expected_returns.astype(np.float32)
        )
        self.ex_ante_idiosyncratic_variance = (
            None
            if ex_ante_idiosyncratic_variance is None
            else ex_ante_idiosyncratic_variance.astype(np.float32)
        )
        self.ex_ante_factor_beta = (
            None if ex_ante_factor_beta is None else ex_ante_factor_beta.astype(np.float32)
        )
        self.ex_ante_factor_variance = (
            None if ex_ante_factor_variance is None else ex_ante_factor_variance.astype(np.float32)
        )
        self.action_masks = None if action_masks is None else action_masks.astype(np.float32)
        self.dates = pd.DatetimeIndex(dates) if dates is not None else None
        self.trajectories = trajectories
        self.context_length = int(context_length)
        self.sample_stride = max(1, int(sample_stride))
        self.normalizer_fit_length = (
            len(self.states)
            if normalizer_fit_length is None
            else max(1, min(int(normalizer_fit_length), len(self.states)))
        )
        self.normalizer = normalizer or self.fit_normalizer()
        self.strategy_names = sorted({str(trajectory["strategy_name"]) for trajectory in trajectories})
        self.strategy_name_to_index = {name: index for index, name in enumerate(self.strategy_names)}
        self.state_dim = int(states.shape[1])
        self.action_dim = int(trajectories[0]["actions"].shape[1])
        self.paired_lambda_targets = dict(paired_lambda_targets or {})
        self.paired_trajectory_indices: dict[int, tuple[int, int]] = {}
        if bool(self.paired_lambda_targets.get("enabled", False)):
            low_lambda = float(self.paired_lambda_targets.get("low_lambda", 0.05))
            high_lambda = float(self.paired_lambda_targets.get("high_lambda", 20.0))
            grouped: dict[str, dict[float, int]] = {}
            for trajectory_index, trajectory in enumerate(trajectories):
                labels = np.asarray(trajectory.get("lambdas", []), dtype=np.float32).reshape(-1)
                if labels.size == 0 or not np.allclose(labels, labels[0]):
                    continue
                grouped.setdefault(_paired_teacher_group_key(trajectory), {})[
                    float(labels[0])
                ] = trajectory_index

            complete_groups = 0
            for members in grouped.values():
                low_matches = [index for value, index in members.items() if np.isclose(value, low_lambda)]
                high_matches = [index for value, index in members.items() if np.isclose(value, high_lambda)]
                if not low_matches or not high_matches:
                    continue
                complete_groups += 1
                pair = (int(low_matches[0]), int(high_matches[0]))
                for trajectory_index in members.values():
                    self.paired_trajectory_indices[int(trajectory_index)] = pair

            if bool(self.paired_lambda_targets.get("require_complete", True)):
                missing = len(trajectories) - len(self.paired_trajectory_indices)
                if missing:
                    raise ValueError(
                        "Paired lambda supervision requires complete low/high teacher pairs; "
                        f"{missing} of {len(trajectories)} trajectories were not paired."
                    )
                if complete_groups == 0:
                    raise ValueError("Paired lambda supervision found no complete teacher groups.")
        self.samples = []
        for trajectory_index, trajectory in enumerate(trajectories):
            endpoints = list(range(0, len(trajectory["actions"]), self.sample_stride))
            if endpoints[-1] != len(trajectory["actions"]) - 1:
                endpoints.append(len(trajectory["actions"]) - 1)
            self.samples.extend((trajectory_index, endpoint) for endpoint in endpoints)

    def fit_normalizer(self) -> MaskedNormalizer:
        fit_length = self.normalizer_fit_length
        state_mean, state_std = _safe_stats(self.states[:fit_length])
        rtg = np.concatenate(
            [trajectory["returns_to_go"][:fit_length] for trajectory in self.trajectories]
        ).reshape(-1, 1)
        lambdas = np.concatenate(
            [trajectory["lambdas"][:fit_length] for trajectory in self.trajectories]
        ).reshape(-1, 1)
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
        raw_lambdas = trajectory["lambdas"][start_step : end_step + 1].reshape(-1, 1).astype(np.float32)
        lambdas = raw_lambdas.copy()
        timesteps = np.arange(start_step, end_step + 1, dtype=np.int64)

        prev_actions = np.zeros_like(actions)
        if start_step == 0:
            prev_actions[1:] = actions[:-1]
        else:
            prev_actions[:] = trajectory["actions"][start_step - 1 : end_step]

        states = np.nan_to_num(
            (states - self.normalizer.state_mean) / self.normalizer.state_std,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        returns_to_go = np.nan_to_num(
            (returns_to_go - self.normalizer.rtg_mean) / self.normalizer.rtg_std,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        lambdas = np.nan_to_num(
            (transform_lambda_values(lambdas) - self.normalizer.lambda_mean) / self.normalizer.lambda_std,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        pad = self.context_length - seq_len
        batch = {
            "states": np.vstack([np.zeros((pad, self.state_dim), dtype=np.float32), states.astype(np.float32)]),
            "actions": np.vstack([np.zeros((pad, self.action_dim), dtype=np.float32), actions.astype(np.float32)]),
            "prev_actions": np.vstack([np.zeros((pad, self.action_dim), dtype=np.float32), prev_actions.astype(np.float32)]),
            "action_mask": np.vstack([np.zeros((pad, self.action_dim), dtype=np.float32), action_masks.astype(np.float32)]),
            "forward_returns": np.vstack([np.zeros((pad, self.action_dim), dtype=np.float32), forward_returns.astype(np.float32)]),
            "returns_to_go": np.vstack([np.zeros((pad, 1), dtype=np.float32), returns_to_go.astype(np.float32)]),
            "lambdas": np.vstack([np.zeros((pad, 1), dtype=np.float32), lambdas.astype(np.float32)]),
            "raw_lambdas": np.vstack([np.zeros((pad, 1), dtype=np.float32), raw_lambdas]),
            "timesteps": np.concatenate([np.zeros(pad, dtype=np.int64), timesteps]),
            "attention_mask": np.concatenate([np.zeros(pad, dtype=np.float32), np.ones(seq_len, dtype=np.float32)]),
            "trajectory_index": np.asarray(trajectory_index, dtype=np.int64),
            "strategy_index": np.asarray(self.strategy_name_to_index[str(trajectory["strategy_name"])], dtype=np.int64),
            "end_step": np.asarray(end_step, dtype=np.int64),
        }
        paired_indices = self.paired_trajectory_indices.get(int(trajectory_index))
        if paired_indices is not None:
            low_index, high_index = paired_indices
            for key, paired_index in [
                ("paired_low_actions", low_index),
                ("paired_high_actions", high_index),
            ]:
                paired_actions = self.trajectories[paired_index]["actions"][
                    start_step : end_step + 1
                ].astype(np.float32)
                batch[key] = np.vstack(
                    [
                        np.zeros((pad, self.action_dim), dtype=np.float32),
                        paired_actions,
                    ]
                )
        optional_sequences = {
            "ex_ante_expected_returns": self.ex_ante_expected_returns,
            "ex_ante_idiosyncratic_variance": self.ex_ante_idiosyncratic_variance,
            "ex_ante_factor_beta": self.ex_ante_factor_beta,
            "ex_ante_factor_variance": self.ex_ante_factor_variance,
        }
        for key, values in optional_sequences.items():
            if values is None:
                continue
            sequence = values[start_step : end_step + 1].astype(np.float32)
            if sequence.ndim == 1:
                sequence = sequence.reshape(-1, 1)
            batch[key] = np.vstack(
                [np.zeros((pad, sequence.shape[1]), dtype=np.float32), sequence]
            )
        return {key: torch.tensor(value) for key, value in batch.items()}


def masked_softmax(logits: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
    original_mask = action_mask.float()
    valid_rows = original_mask.sum(dim=-1) > 0.0
    valid_logits = logits[valid_rows]
    if valid_logits.numel() and not bool(torch.isfinite(valid_logits).all().item()):
        nonfinite = int((~torch.isfinite(valid_logits)).sum().item())
        raise FloatingPointError(
            f"Model produced {nonfinite} non-finite portfolio logits. "
            "Training was stopped rather than recording a misleading zero loss."
        )
    # Fully padded steps have no causal attention keys and may contain NaNs. They
    # never contribute to the loss, so replace only those logits before softmax.
    logits = torch.where(valid_rows.unsqueeze(-1), logits, torch.zeros_like(logits))
    safe_mask = original_mask
    valid_count = safe_mask.sum(dim=-1, keepdim=True)
    fallback_mask = torch.ones_like(safe_mask)
    safe_mask = torch.where(valid_count > 0.0, safe_mask, fallback_mask)
    masked_logits = logits.masked_fill(safe_mask <= 0.0, -1e9)
    weights = torch.softmax(masked_logits, dim=-1) * safe_mask
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    weights = torch.where(valid_rows.unsqueeze(-1), weights, torch.zeros_like(weights))
    if not bool(torch.isfinite(weights).all().item()):
        raise FloatingPointError("Portfolio softmax produced non-finite weights.")
    return weights


class MaskedDecisionTransformer(nn.Module):
    sequence_width = 3
    state_token_index = 1

    def __init__(self, state_dim: int, action_dim: int, config: dict[str, Any]) -> None:
        super().__init__()
        hidden = int(config["hidden_size"])
        self.context_length = int(config["context_length"])
        self.hidden_size = hidden
        self.condition_on_rtg = bool(config.get("condition_on_rtg", True))
        self.state_embed = nn.Linear(state_dim, hidden)
        self.action_embed = nn.Linear(action_dim, hidden)
        self.return_embed = nn.Linear(1, hidden)
        self.time_embed = nn.Embedding(int(config["max_timestep"]), hidden)
        self.modality_embed = nn.Parameter(torch.zeros(self.sequence_width, hidden))
        self.embed_ln = nn.LayerNorm(hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=int(config["n_head"]),
            dim_feedforward=max(hidden, int(round(float(config.get("ffn_multiplier", 4.0)) * hidden))),
            dropout=float(config["dropout"]),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=int(config["n_layer"]),
            enable_nested_tensor=False,
        )
        self.action_head = nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, action_dim))
        self.max_timestep = int(config["max_timestep"])

    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.time_embed(timesteps.clamp(max=self.max_timestep - 1))

    def _conditioned_returns(self, returns_to_go: torch.Tensor) -> torch.Tensor:
        if self.condition_on_rtg:
            return returns_to_go
        return torch.zeros_like(returns_to_go)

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
                self.return_embed(self._conditioned_returns(returns_to_go)) + time_embed + self.modality_embed[0],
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
                    self.return_lambda_embed(
                        torch.cat([self._conditioned_returns(returns_to_go), lambdas], dim=-1)
                    )
                    + time_embed
                    + self.modality_embed[0],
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
                    self.return_embed(self._conditioned_returns(returns_to_go)) + time_embed + self.modality_embed[1],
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
        asset_hidden = int(config.get("asset_hidden_size", hidden))
        asset_score_hidden = int(config.get("asset_score_hidden_size", hidden))
        if asset_hidden <= 0 or asset_score_hidden <= 0:
            raise ValueError("Asset-level hidden sizes must be positive.")
        dropout = float(config["dropout"])
        self.n_head = int(config["n_head"])
        self.context_length = int(config["context_length"])
        self.hidden_size = hidden
        self.asset_hidden_size = asset_hidden
        self.action_dim = int(action_dim)
        self.asset_feature_dim = int(state_dim // action_dim)
        self.max_timestep = int(config["max_timestep"])
        self.condition_on_rtg = bool(config.get("condition_on_rtg", True))
        self.condition_on_previous_action = bool(
            config.get("condition_on_previous_action", True)
        )
        self.hierarchical_cash_head = bool(config.get("hierarchical_cash_head", False))
        configured_fixed_cash_weight = config.get("fixed_cash_weight")
        self.fixed_cash_weight = (
            None
            if configured_fixed_cash_weight is None
            else float(configured_fixed_cash_weight)
        )
        if self.fixed_cash_weight is not None:
            if not self.hierarchical_cash_head:
                raise ValueError("fixed_cash_weight requires hierarchical_cash_head=True.")
            if not 0.0 <= self.fixed_cash_weight <= 1.0:
                raise ValueError("fixed_cash_weight must be in [0, 1].")
        configured_cash_index = int(config.get("cash_asset_index", -1))
        if configured_cash_index < 0:
            configured_cash_index += self.action_dim
        if self.hierarchical_cash_head and not 0 <= configured_cash_index < self.action_dim:
            raise ValueError(
                f"cash_asset_index={configured_cash_index} is outside action_dim={self.action_dim}."
            )
        self.cash_asset_index = configured_cash_index if self.hierarchical_cash_head else None
        identity_features = 1 if self.hierarchical_cash_head else 0

        self.asset_encoder = nn.Sequential(
            nn.Linear(self.asset_feature_dim + 2 + identity_features, asset_hidden),
            nn.GELU(),
            nn.LayerNorm(asset_hidden),
            nn.Dropout(dropout),
            nn.Linear(asset_hidden, asset_hidden),
            nn.GELU(),
            nn.LayerNorm(asset_hidden),
        )
        self.asset_context_projection = (
            nn.Identity()
            if asset_hidden == hidden
            else nn.Linear(asset_hidden, hidden)
        )
        self.return_embed = nn.Linear(1, hidden)
        self.time_embed = nn.Embedding(self.max_timestep, hidden)
        self.modality_embed = nn.Parameter(torch.zeros(self.sequence_width, hidden))
        self.embed_ln = nn.LayerNorm(hidden)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden,
            nhead=self.n_head,
            dim_feedforward=max(hidden, int(round(float(config.get("ffn_multiplier", 4.0)) * hidden))),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=int(config["n_layer"]),
            enable_nested_tensor=False,
        )
        self.asset_score_head = nn.Sequential(
            nn.LayerNorm(asset_hidden + hidden + 1),
            nn.Linear(asset_hidden + hidden + 1, asset_score_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(asset_score_hidden, 1),
        )
        if self.hierarchical_cash_head:
            initial_cash_weight = float(config.get("initial_cash_weight", 0.05))
            initial_cash_weight = float(np.clip(initial_cash_weight, 1e-4, 1.0 - 1e-4))
            with torch.no_grad():
                self.asset_score_head[-1].bias.fill_(
                    math.log(initial_cash_weight / (1.0 - initial_cash_weight))
                )

    def _time_embedding(self, timesteps: torch.Tensor) -> torch.Tensor:
        return self.time_embed(timesteps.clamp(max=self.max_timestep - 1))

    def _conditioned_returns(self, returns_to_go: torch.Tensor) -> torch.Tensor:
        if self.condition_on_rtg:
            return returns_to_go
        return torch.zeros_like(returns_to_go)

    def _conditioned_actions(
        self,
        actions: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        if self.condition_on_previous_action:
            return actions
        return torch.zeros_like(actions) * action_mask.float()

    def _asset_features(self, states: torch.Tensor) -> torch.Tensor:
        batch_size, context_length, _ = states.shape
        states = torch.nan_to_num(states.float(), nan=0.0, posinf=0.0, neginf=0.0)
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
                torch.nan_to_num(prev_actions.float(), nan=0.0, posinf=0.0, neginf=0.0).unsqueeze(-1),
                action_mask.float().unsqueeze(-1),
                *(
                    [
                        F.one_hot(
                            torch.full(
                                action_mask.shape[:-1],
                                int(self.cash_asset_index),
                                dtype=torch.long,
                                device=action_mask.device,
                            ),
                            num_classes=self.action_dim,
                        )
                        .float()
                        .unsqueeze(-1)
                    ]
                    if self.hierarchical_cash_head
                    else []
                ),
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
        return (
            self.asset_context_projection(state_token),
            self.asset_context_projection(action_token),
        )

    def _encode_tokens(self, tokens: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        batch_size = tokens.shape[0]
        tokens = tokens.reshape(batch_size, -1, self.hidden_size)
        tokens = self.embed_ln(tokens)
        expanded_mask = attention_mask.repeat_interleave(self.sequence_width, dim=1).bool()
        sequence_length = tokens.size(1)
        causal_mask = torch.triu(torch.ones(sequence_length, sequence_length, dtype=torch.bool, device=tokens.device), diagonal=1)
        key_padding = ~expanded_mask
        if bool(key_padding.any().item()):
            # A left-padded causal query otherwise has every key masked, which can
            # create NaNs that contaminate valid tokens in the next encoder layer.
            combined_mask = causal_mask.unsqueeze(0).expand(batch_size, -1, -1).clone()
            combined_mask |= key_padding.unsqueeze(1)
            batch_indices, query_indices = torch.nonzero(key_padding, as_tuple=True)
            combined_mask[batch_indices, query_indices, query_indices] = False
            combined_mask = combined_mask.repeat_interleave(self.n_head, dim=0)
            encoded = self.transformer(tokens, mask=combined_mask)
        else:
            encoded = self.transformer(tokens, mask=causal_mask)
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
        return self._weights_from_logits(logits, action_mask)

    def _weights_from_logits(
        self,
        logits: torch.Tensor,
        action_mask: torch.Tensor,
    ) -> torch.Tensor:
        if not self.hierarchical_cash_head:
            return masked_softmax(logits, action_mask)

        cash_index = int(self.cash_asset_index)
        cash_selector = F.one_hot(
            torch.full(
                action_mask.shape[:-1],
                cash_index,
                dtype=torch.long,
                device=action_mask.device,
            ),
            num_classes=self.action_dim,
        ).float()
        risky_mask = action_mask.float() * (1.0 - cash_selector)
        risky_weights = masked_softmax(logits, risky_mask)
        cash_available = action_mask[..., cash_index].float()
        risky_available = risky_mask.sum(dim=-1) > 0.0
        if self.fixed_cash_weight is None:
            cash_fraction = torch.sigmoid(logits[..., cash_index]) * cash_available
        else:
            cash_fraction = torch.full_like(
                logits[..., cash_index],
                self.fixed_cash_weight,
            ) * cash_available
        cash_fraction = torch.where(
            (~risky_available) & (cash_available > 0.0),
            torch.ones_like(cash_fraction),
            cash_fraction,
        )
        weights = risky_weights * (1.0 - cash_fraction).unsqueeze(-1) + cash_selector * cash_fraction.unsqueeze(-1)
        weights = weights * action_mask.float()
        weight_sum = weights.sum(dim=-1, keepdim=True)
        fallback = masked_softmax(logits, action_mask)
        normalized = weights / weight_sum.clamp_min(1e-8)
        return torch.where(weight_sum > 0.0, normalized, fallback)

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
        conditioned_actions = self._conditioned_actions(actions, action_mask)
        asset_embeddings = self._asset_embeddings(states, conditioned_actions, action_mask)
        state_token, action_token = self._aggregate_tokens(
            asset_embeddings, conditioned_actions, action_mask
        )
        tokens = torch.stack(
            [
                self.return_embed(self._conditioned_returns(returns_to_go)) + time_embed + self.modality_embed[0],
                state_token + time_embed + self.modality_embed[1],
                action_token + time_embed + self.modality_embed[2],
            ],
            dim=2,
        )
        encoded = self._encode_tokens(tokens, attention_mask)
        context_hidden = encoded[:, :, self.action_token_index, :]
        return self._score_assets(
            asset_embeddings, context_hidden, conditioned_actions, action_mask
        )


class AssetLevelMaskedLambdaDecisionTransformer(AssetLevelMaskedDecisionTransformer):
    def __init__(self, state_dim: int, action_dim: int, config: dict[str, Any], conditioning: str = "token") -> None:
        self.conditioning = str(conditioning).lower()
        super().__init__(state_dim, action_dim, config)
        hidden = int(config["hidden_size"])
        self.accepts_raw_lambdas = True
        self.use_monotone_mixture = self.conditioning in {
            "monotone_mixture",
            "frontier_mixture",
            "direct_mixture",
        }
        self.use_lambda_film = self.conditioning in {
            "film",
            "token_film",
            "asset_film",
            "direct",
        }
        if self.use_monotone_mixture:
            self.sequence_width = 3
            self.action_token_index = 2
            self.modality_embed = nn.Parameter(torch.zeros(self.sequence_width, hidden))
            self.shared_frontier_score_trunk = bool(
                config.get("shared_frontier_score_trunk", False)
            )
            if self.shared_frontier_score_trunk:
                self.frontier_joint_score_head = deepcopy(self.asset_score_head)
                source_output = self.frontier_joint_score_head[-1]
                joint_output = nn.Linear(source_output.in_features, 2)
                with torch.no_grad():
                    joint_output.weight[0].copy_(source_output.weight[0])
                    joint_output.bias[0].copy_(source_output.bias[0])
                    if bool(config.get("zero_init_lambda_conditioning", False)):
                        joint_output.weight[1].copy_(source_output.weight[0])
                        joint_output.bias[1].copy_(source_output.bias[0])
                self.frontier_joint_score_head[-1] = joint_output
            else:
                self.frontier_defensive_score_head = deepcopy(self.asset_score_head)
                if not bool(config.get("zero_init_lambda_conditioning", False)):
                    self.frontier_defensive_score_head.apply(
                        lambda module: module.reset_parameters()
                        if hasattr(module, "reset_parameters")
                        else None
                    )
                if self.hierarchical_cash_head:
                    initial_cash_weight = float(config.get("initial_cash_weight", 0.05))
                    initial_cash_weight = float(np.clip(initial_cash_weight, 1e-4, 1.0 - 1e-4))
                    with torch.no_grad():
                        self.frontier_defensive_score_head[-1].bias.fill_(
                            math.log(initial_cash_weight / (1.0 - initial_cash_weight))
                        )
            self.frontier_lambda_low = max(float(config.get("frontier_lambda_low", 0.05)), 1e-8)
            self.frontier_lambda_high = max(
                float(config.get("frontier_lambda_high", 20.0)),
                self.frontier_lambda_low * (1.0 + 1e-6),
            )
            self.frontier_alpha_power = max(float(config.get("frontier_alpha_power", 1.0)), 1e-6)
        elif self.conditioning in {"return_concat", "rtg_concat", "concat"}:
            self.sequence_width = 3
            self.action_token_index = 2
            self.return_lambda_embed = nn.Linear(2, hidden)
            self.modality_embed = nn.Parameter(torch.zeros(self.sequence_width, hidden))
        else:
            self.sequence_width = 4
            self.action_token_index = 3
            self.lambda_embed = nn.Linear(1, hidden)
            self.modality_embed = nn.Parameter(torch.zeros(self.sequence_width, hidden))
        if self.use_lambda_film:
            self.lambda_film = nn.Linear(1, 2 * hidden)
            nn.init.zeros_(self.lambda_film.weight)
            nn.init.zeros_(self.lambda_film.bias)
        if bool(config.get("zero_init_lambda_conditioning", False)):
            # Start from a lambda-invariant policy. Any control response must then
            # be learned from teacher pairs or the explicit ordering objective.
            if hasattr(self, "lambda_embed"):
                nn.init.zeros_(self.lambda_embed.weight)
                nn.init.zeros_(self.lambda_embed.bias)
            if hasattr(self, "return_lambda_embed"):
                with torch.no_grad():
                    self.return_lambda_embed.weight[:, 1].zero_()

    def forward(
        self,
        states: torch.Tensor,
        prev_actions: torch.Tensor,
        returns_to_go: torch.Tensor,
        timesteps: torch.Tensor,
        attention_mask: torch.Tensor,
        action_mask: torch.Tensor,
        lambdas: torch.Tensor,
        raw_lambdas: torch.Tensor | None = None,
    ) -> torch.Tensor:
        time_embed = self._time_embedding(timesteps)
        conditioned_actions = self._conditioned_actions(prev_actions, action_mask)
        asset_embeddings = self._asset_embeddings(states, conditioned_actions, action_mask)
        state_token, action_token = self._aggregate_tokens(
            asset_embeddings, conditioned_actions, action_mask
        )
        if self.use_monotone_mixture:
            tokens = torch.stack(
                [
                    self.return_embed(self._conditioned_returns(returns_to_go)) + time_embed + self.modality_embed[0],
                    state_token + time_embed + self.modality_embed[1],
                    action_token + time_embed + self.modality_embed[2],
                ],
                dim=2,
            )
        elif self.conditioning in {"return_concat", "rtg_concat", "concat"}:
            tokens = torch.stack(
                [
                    self.return_lambda_embed(
                        torch.cat([self._conditioned_returns(returns_to_go), lambdas], dim=-1)
                    )
                    + time_embed
                    + self.modality_embed[0],
                    state_token + time_embed + self.modality_embed[1],
                    action_token + time_embed + self.modality_embed[2],
                ],
                dim=2,
            )
        else:
            tokens = torch.stack(
                [
                    self.lambda_embed(lambdas) + time_embed + self.modality_embed[0],
                    self.return_embed(self._conditioned_returns(returns_to_go)) + time_embed + self.modality_embed[1],
                    state_token + time_embed + self.modality_embed[2],
                    action_token + time_embed + self.modality_embed[3],
                ],
                dim=2,
            )
        encoded = self._encode_tokens(tokens, attention_mask)
        context_hidden = encoded[:, :, self.action_token_index, :]
        if self.use_monotone_mixture:
            expanded_context = context_hidden.unsqueeze(2).expand(-1, -1, self.action_dim, -1)
            score_inputs = torch.cat(
                [asset_embeddings, expanded_context, conditioned_actions.unsqueeze(-1)],
                dim=-1,
            )
            if self.shared_frontier_score_trunk:
                endpoint_logits = self.frontier_joint_score_head(score_inputs)
                aggressive_logits = endpoint_logits[..., 0]
                defensive_logits = endpoint_logits[..., 1]
            else:
                aggressive_logits = self.asset_score_head(score_inputs).squeeze(-1)
                defensive_logits = self.frontier_defensive_score_head(score_inputs).squeeze(-1)
            aggressive_weights = self._weights_from_logits(aggressive_logits, action_mask)
            defensive_weights = self._weights_from_logits(defensive_logits, action_mask)
            if raw_lambdas is None:
                alpha = torch.sigmoid(lambdas)
            else:
                raw = raw_lambdas.float().clamp_min(1e-8)
                alpha = (
                    (torch.log(raw) - math.log(self.frontier_lambda_low))
                    / (math.log(self.frontier_lambda_high) - math.log(self.frontier_lambda_low))
                ).clamp(0.0, 1.0)
                alpha = alpha.pow(self.frontier_alpha_power)
            weights = (1.0 - alpha) * aggressive_weights + alpha * defensive_weights
            weights = weights * action_mask.float()
            return weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        if self.use_lambda_film:
            film_scale, film_shift = self.lambda_film(lambdas).chunk(2, dim=-1)
            context_hidden = context_hidden * (1.0 + 0.10 * torch.tanh(film_scale)) + 0.10 * film_shift
        return self._score_assets(
            asset_embeddings, context_hidden, conditioned_actions, action_mask
        )


def masked_action_loss_components(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    attention_mask: torch.Tensor,
    action_mask: torch.Tensor,
    loss_config: dict[str, Any],
    forward_returns: torch.Tensor | None = None,
    prev_actions: torch.Tensor | None = None,
    raw_lambdas: torch.Tensor | None = None,
    ex_ante_expected_returns: torch.Tensor | None = None,
    ex_ante_idiosyncratic_variance: torch.Tensor | None = None,
    ex_ante_factor_beta: torch.Tensor | None = None,
    ex_ante_factor_variance: torch.Tensor | None = None,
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
    active_share_per_step = 0.5 * (torch.abs(predictions - targets) * mask).sum(dim=-1)

    mixture = (0.5 * (predictions + targets)).clamp_min(1e-8)
    safe_targets = targets.clamp_min(1e-8)
    safe_predictions = predictions.clamp_min(1e-8)
    target_kl = (targets * (safe_targets.log() - mixture.log()) * mask).sum(dim=-1)
    prediction_kl = (predictions * (safe_predictions.log() - mixture.log()) * mask).sum(dim=-1)
    distribution_per_step = 0.5 * (target_kl + prediction_kl)

    entropy = -(safe_predictions * safe_predictions.log() * mask).sum(dim=-1)
    entropy = entropy / torch.log(valid_assets.squeeze(-1).clamp_min(2.0))
    entropy_penalty = 1.0 - entropy

    component_steps = {
        "surrogate": surrogate_per_step,
        "active_share": active_share_per_step,
        "mse": mse_per_step,
        "distribution": distribution_per_step,
        "entropy": entropy,
        "entropy_penalty": entropy_penalty,
    }
    for component_name, component_values in component_steps.items():
        valid_values = component_values[valid_step_mask]
        if valid_values.numel() and not bool(torch.isfinite(valid_values).all().item()):
            raise FloatingPointError(f"Non-finite {component_name} values reached the portfolio loss.")

    surrogate_per_step = torch.where(valid_step_mask, surrogate_per_step, torch.zeros_like(surrogate_per_step))
    active_share_per_step = torch.where(valid_step_mask, active_share_per_step, torch.zeros_like(active_share_per_step))
    mse_per_step = torch.where(valid_step_mask, mse_per_step, torch.zeros_like(mse_per_step))
    distribution_per_step = torch.where(valid_step_mask, distribution_per_step, torch.zeros_like(distribution_per_step))
    entropy = torch.where(valid_step_mask, entropy, torch.zeros_like(entropy))
    entropy_penalty = torch.where(valid_step_mask, entropy_penalty, torch.zeros_like(entropy_penalty))

    step_weights = attention_mask.float() * valid_step_mask.float()
    denom = step_weights.sum().clamp_min(1.0)
    surrogate = (surrogate_per_step * step_weights).sum() / denom
    active_share = (active_share_per_step * step_weights).sum() / denom
    mse = (mse_per_step * step_weights).sum() / denom
    distribution = (distribution_per_step * step_weights).sum() / denom
    entropy_value = (entropy * step_weights).sum() / denom
    entropy_penalty_value = (entropy_penalty * step_weights).sum() / denom

    loss = (
        float(loss_config.get("surrogate", 0.2)) * surrogate
        + float(loss_config.get("active_share", 0.0)) * active_share
        + float(loss_config.get("distribution", 0.8)) * distribution
        + float(loss_config.get("entropy", 0.01)) * entropy_penalty_value
    )
    portfolio_return = torch.zeros((), dtype=loss.dtype, device=loss.device)
    portfolio_downside = torch.zeros((), dtype=loss.dtype, device=loss.device)
    portfolio_second_moment = torch.zeros((), dtype=loss.dtype, device=loss.device)
    portfolio_turnover = torch.zeros((), dtype=loss.dtype, device=loss.device)
    portfolio_concentration = torch.zeros((), dtype=loss.dtype, device=loss.device)
    portfolio_lambda_weighted_downside = torch.zeros((), dtype=loss.dtype, device=loss.device)
    portfolio_lambda_weighted_second_moment = torch.zeros((), dtype=loss.dtype, device=loss.device)
    portfolio_lambda_weighted_concentration = torch.zeros((), dtype=loss.dtype, device=loss.device)
    portfolio_lambda_multiplier = torch.ones((), dtype=loss.dtype, device=loss.device)
    portfolio_utility = torch.zeros((), dtype=loss.dtype, device=loss.device)
    objective_loss = torch.zeros((), dtype=loss.dtype, device=loss.device)
    ex_ante_objective_loss = torch.zeros((), dtype=loss.dtype, device=loss.device)
    ex_ante_utility_regret = torch.zeros((), dtype=loss.dtype, device=loss.device)
    ex_ante_utility_tracking = torch.zeros((), dtype=loss.dtype, device=loss.device)
    ex_ante_signed_utility_gap = torch.zeros((), dtype=loss.dtype, device=loss.device)
    ex_ante_predicted_return = torch.zeros((), dtype=loss.dtype, device=loss.device)
    ex_ante_target_return = torch.zeros((), dtype=loss.dtype, device=loss.device)
    ex_ante_predicted_risk = torch.zeros((), dtype=loss.dtype, device=loss.device)
    ex_ante_target_risk = torch.zeros((), dtype=loss.dtype, device=loss.device)
    ex_ante_return_tracking = torch.zeros((), dtype=loss.dtype, device=loss.device)
    ex_ante_risk_tracking = torch.zeros((), dtype=loss.dtype, device=loss.device)
    cash_tracking_loss = torch.zeros((), dtype=loss.dtype, device=loss.device)
    predicted_cash_weight = torch.zeros((), dtype=loss.dtype, device=loss.device)
    target_cash_weight = torch.zeros((), dtype=loss.dtype, device=loss.device)

    cash_config = loss_config.get("cash_weight", {})
    if bool(cash_config.get("enabled", False)):
        cash_index = int(cash_config.get("index", -1))
        if cash_index < 0:
            cash_index += predictions.shape[-1]
        if not 0 <= cash_index < predictions.shape[-1]:
            raise ValueError(
                f"cash_weight.index={cash_index} is outside action_dim={predictions.shape[-1]}."
            )
        predicted_cash_per_step = predictions[..., cash_index]
        target_cash_per_step = targets[..., cash_index]
        cash_beta = max(float(cash_config.get("huber_beta", 0.05)), 1e-8)
        cash_error = F.smooth_l1_loss(
            predicted_cash_per_step,
            target_cash_per_step,
            reduction="none",
            beta=cash_beta,
        )
        positive_weight = max(float(cash_config.get("positive_target_weight", 0.0)), 0.0)
        cash_step_weights = step_weights * (1.0 + positive_weight * target_cash_per_step)
        cash_denom = cash_step_weights.sum().clamp_min(1.0)
        cash_tracking_loss = (cash_error * cash_step_weights).sum() / cash_denom
        predicted_cash_weight = (predicted_cash_per_step * step_weights).sum() / denom
        target_cash_weight = (target_cash_per_step * step_weights).sum() / denom
        loss = loss + float(cash_config.get("weight", 0.25)) * cash_tracking_loss

    objective_config = loss_config.get("portfolio_objective", {})
    if objective_config.get("enabled", False) and forward_returns is not None:
        valid_returns = torch.where(
            mask > 0.0,
            torch.nan_to_num(forward_returns.float(), nan=0.0, posinf=0.0, neginf=0.0),
            torch.zeros_like(forward_returns, dtype=torch.float32),
        )
        predicted_step_returns = (predictions * valid_returns).sum(dim=-1)
        downside_per_step = torch.square(torch.clamp(-predicted_step_returns, min=0.0))
        second_moment_per_step = torch.square(predicted_step_returns)
        concentration_per_step = torch.square(predictions).sum(dim=-1)
        if prev_actions is None:
            turnover_per_step = torch.zeros_like(predicted_step_returns)
        else:
            previous = prev_actions.float() * mask
            previous = previous / previous.sum(dim=-1, keepdim=True).clamp_min(1e-8)
            turnover_per_step = 0.5 * torch.abs(predictions - previous).sum(dim=-1)

        objective_steps = {
            "portfolio_return": predicted_step_returns,
            "portfolio_downside": downside_per_step,
            "portfolio_second_moment": second_moment_per_step,
            "portfolio_concentration": concentration_per_step,
            "portfolio_turnover": turnover_per_step,
        }
        for component_name, component_values in objective_steps.items():
            valid_values = component_values[valid_step_mask]
            if valid_values.numel() and not bool(torch.isfinite(valid_values).all().item()):
                raise FloatingPointError(f"Non-finite {component_name} values reached the portfolio objective.")

        predicted_step_returns = torch.where(valid_step_mask, predicted_step_returns, torch.zeros_like(predicted_step_returns))
        downside_per_step = torch.where(valid_step_mask, downside_per_step, torch.zeros_like(downside_per_step))
        second_moment_per_step = torch.where(
            valid_step_mask,
            second_moment_per_step,
            torch.zeros_like(second_moment_per_step),
        )
        concentration_per_step = torch.where(valid_step_mask, concentration_per_step, torch.zeros_like(concentration_per_step))
        turnover_per_step = torch.where(valid_step_mask, turnover_per_step, torch.zeros_like(turnover_per_step))

        annualization = float(objective_config.get("annualization", 252.0))
        portfolio_return = (predicted_step_returns * step_weights).sum() / denom * annualization
        portfolio_downside = (downside_per_step * step_weights).sum() / denom * annualization
        portfolio_second_moment = (second_moment_per_step * step_weights).sum() / denom * annualization
        portfolio_turnover = (turnover_per_step * step_weights).sum() / denom
        portfolio_concentration = (concentration_per_step * step_weights).sum() / denom

        lambda_conditioned = bool(objective_config.get("lambda_conditioned_risk", False))
        if lambda_conditioned and raw_lambdas is not None:
            minimum_multiplier = float(objective_config.get("lambda_min_multiplier", 0.20))
            maximum_multiplier = float(objective_config.get("lambda_max_multiplier", 5.0))
            lambda_per_step = raw_lambdas.float().squeeze(-1).clamp_min(1e-8)
            lambda_mapping = str(objective_config.get("lambda_mapping", "power")).lower()
            if lambda_mapping in {"log_linear", "log", "normalized_log"}:
                lambda_low = max(float(objective_config.get("lambda_low", 0.05)), 1e-8)
                lambda_high = max(
                    float(objective_config.get("lambda_high", 20.0)),
                    lambda_low * (1.0 + 1e-6),
                )
                lambda_position = (
                    (torch.log(lambda_per_step) - math.log(lambda_low))
                    / (math.log(lambda_high) - math.log(lambda_low))
                ).clamp(0.0, 1.0)
                risk_multiplier = minimum_multiplier + lambda_position * (
                    maximum_multiplier - minimum_multiplier
                )
            else:
                lambda_reference = max(float(objective_config.get("lambda_reference", 1.0)), 1e-8)
                lambda_power = float(objective_config.get("lambda_power", 0.5))
                risk_multiplier = torch.pow(lambda_per_step / lambda_reference, lambda_power).clamp(
                    min=minimum_multiplier,
                    max=maximum_multiplier,
                )
            risk_multiplier = torch.where(valid_step_mask, risk_multiplier, torch.zeros_like(risk_multiplier))
        else:
            risk_multiplier = torch.where(valid_step_mask, torch.ones_like(downside_per_step), torch.zeros_like(downside_per_step))

        portfolio_lambda_multiplier = (risk_multiplier * step_weights).sum() / denom
        portfolio_lambda_weighted_downside = (
            downside_per_step * risk_multiplier * step_weights
        ).sum() / denom * annualization
        portfolio_lambda_weighted_second_moment = (
            second_moment_per_step * risk_multiplier * step_weights
        ).sum() / denom * annualization
        portfolio_lambda_weighted_concentration = (
            concentration_per_step * risk_multiplier * step_weights
        ).sum() / denom

        return_weight = float(objective_config.get("return_weight", 0.02))
        downside_weight = float(objective_config.get("downside_weight", 0.05))
        second_moment_weight = float(objective_config.get("second_moment_weight", 0.0))
        turnover_weight = float(objective_config.get("turnover_weight", 0.02))
        concentration_weight = float(objective_config.get("concentration_weight", 0.02))
        downside_for_objective = portfolio_lambda_weighted_downside if lambda_conditioned else portfolio_downside
        second_moment_for_objective = (
            portfolio_lambda_weighted_second_moment if lambda_conditioned else portfolio_second_moment
        )
        concentration_for_objective = (
            portfolio_lambda_weighted_concentration
            if lambda_conditioned and bool(objective_config.get("lambda_weight_concentration", True))
            else portfolio_concentration
        )
        portfolio_utility = (
            portfolio_return
            - downside_weight * downside_for_objective
            - second_moment_weight * second_moment_for_objective
        )
        objective_loss = (
            -return_weight * portfolio_return
            + downside_weight * downside_for_objective
            + second_moment_weight * second_moment_for_objective
            + turnover_weight * portfolio_turnover
            + concentration_weight * concentration_for_objective
        )
        loss = loss + objective_loss

    ex_ante_config = loss_config.get("ex_ante_objective", {})
    if bool(ex_ante_config.get("enabled", False)):
        estimates = {
            "ex_ante_expected_returns": ex_ante_expected_returns,
            "ex_ante_idiosyncratic_variance": ex_ante_idiosyncratic_variance,
            "ex_ante_factor_beta": ex_ante_factor_beta,
            "ex_ante_factor_variance": ex_ante_factor_variance,
            "raw_lambdas": raw_lambdas,
        }
        missing = [name for name, value in estimates.items() if value is None]
        if missing:
            raise ValueError(
                "The ex-ante portfolio objective is enabled but the batch is missing: "
                + ", ".join(missing)
            )

        expected = torch.where(
            mask > 0.0,
            torch.nan_to_num(ex_ante_expected_returns.float(), nan=0.0, posinf=0.0, neginf=0.0),
            torch.zeros_like(ex_ante_expected_returns, dtype=torch.float32),
        )
        idiosyncratic = torch.where(
            mask > 0.0,
            torch.nan_to_num(
                ex_ante_idiosyncratic_variance.float(),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp_min(0.0),
            torch.zeros_like(ex_ante_idiosyncratic_variance, dtype=torch.float32),
        )
        beta_values = torch.where(
            mask > 0.0,
            torch.nan_to_num(ex_ante_factor_beta.float(), nan=0.0, posinf=0.0, neginf=0.0),
            torch.zeros_like(ex_ante_factor_beta, dtype=torch.float32),
        )
        factor_values = torch.nan_to_num(
            ex_ante_factor_variance.float().squeeze(-1),
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).clamp_min(0.0)

        predicted_return_per_step = (predictions * expected).sum(dim=-1)
        target_return_per_step = (targets * expected).sum(dim=-1)
        predicted_risk_per_step = (
            torch.square(predictions) * idiosyncratic
        ).sum(dim=-1) + factor_values * torch.square((predictions * beta_values).sum(dim=-1))
        target_risk_per_step = (
            torch.square(targets) * idiosyncratic
        ).sum(dim=-1) + factor_values * torch.square((targets * beta_values).sum(dim=-1))
        lambda_per_step = raw_lambdas.float().squeeze(-1).clamp_min(0.0)
        lambda_scale = float(ex_ante_config.get("lambda_scale", 1.0))
        predicted_utility = predicted_return_per_step - lambda_scale * lambda_per_step * predicted_risk_per_step
        target_utility = target_return_per_step - lambda_scale * lambda_per_step * target_risk_per_step
        utility_regret_per_step = torch.relu(target_utility - predicted_utility)
        utility_beta = max(float(ex_ante_config.get("utility_huber_beta", 0.02)), 1e-8)
        utility_tracking_per_step = F.smooth_l1_loss(
            predicted_utility,
            target_utility,
            reduction="none",
            beta=utility_beta,
        )

        return_beta = max(float(ex_ante_config.get("return_huber_beta", 0.02)), 1e-8)
        risk_beta = max(float(ex_ante_config.get("risk_huber_beta", 0.005)), 1e-8)
        return_tracking_per_step = F.smooth_l1_loss(
            predicted_return_per_step,
            target_return_per_step,
            reduction="none",
            beta=return_beta,
        )
        risk_tracking_per_step = F.smooth_l1_loss(
            predicted_risk_per_step,
            target_risk_per_step,
            reduction="none",
            beta=risk_beta,
        )
        ex_ante_steps = {
            "predicted return": predicted_return_per_step,
            "target return": target_return_per_step,
            "predicted risk": predicted_risk_per_step,
            "target risk": target_risk_per_step,
            "utility regret": utility_regret_per_step,
            "utility tracking": utility_tracking_per_step,
        }
        for component_name, component_values in ex_ante_steps.items():
            valid_values = component_values[valid_step_mask]
            if valid_values.numel() and not bool(torch.isfinite(valid_values).all().item()):
                raise FloatingPointError(f"Non-finite ex-ante {component_name} reached the portfolio loss.")

        ex_ante_utility_regret = (utility_regret_per_step * step_weights).sum() / denom
        ex_ante_utility_tracking = (utility_tracking_per_step * step_weights).sum() / denom
        ex_ante_signed_utility_gap = (
            (target_utility - predicted_utility) * step_weights
        ).sum() / denom
        ex_ante_return_tracking = (return_tracking_per_step * step_weights).sum() / denom
        ex_ante_risk_tracking = (risk_tracking_per_step * step_weights).sum() / denom
        ex_ante_predicted_return = (predicted_return_per_step * step_weights).sum() / denom
        ex_ante_target_return = (target_return_per_step * step_weights).sum() / denom
        ex_ante_predicted_risk = (predicted_risk_per_step * step_weights).sum() / denom
        ex_ante_target_risk = (target_risk_per_step * step_weights).sum() / denom
        ex_ante_objective_loss = (
            float(ex_ante_config.get("utility_regret_weight", 0.25)) * ex_ante_utility_regret
            + float(ex_ante_config.get("utility_tracking_weight", 0.0)) * ex_ante_utility_tracking
            + float(ex_ante_config.get("direct_utility_weight", 0.0))
            * ex_ante_signed_utility_gap
            + float(ex_ante_config.get("return_tracking_weight", 0.05)) * ex_ante_return_tracking
            + float(ex_ante_config.get("risk_tracking_weight", 0.10)) * ex_ante_risk_tracking
        )
        loss = loss + ex_ante_objective_loss

    if not bool(torch.isfinite(loss).item()):
        raise FloatingPointError("The combined portfolio training loss is non-finite.")

    return {
        "loss": loss,
        "surrogate_loss": surrogate,
        "active_share_loss": active_share,
        "mse_loss": mse,
        "distribution_loss": distribution,
        "entropy": entropy_value,
        "entropy_penalty": entropy_penalty_value,
        "portfolio_objective_loss": objective_loss,
        "portfolio_return": portfolio_return,
        "portfolio_downside": portfolio_downside,
        "portfolio_second_moment": portfolio_second_moment,
        "portfolio_turnover": portfolio_turnover,
        "portfolio_concentration": portfolio_concentration,
        "portfolio_lambda_weighted_downside": portfolio_lambda_weighted_downside,
        "portfolio_lambda_weighted_second_moment": portfolio_lambda_weighted_second_moment,
        "portfolio_lambda_weighted_concentration": portfolio_lambda_weighted_concentration,
        "portfolio_lambda_multiplier": portfolio_lambda_multiplier,
        "portfolio_utility": portfolio_utility,
        "ex_ante_objective_loss": ex_ante_objective_loss,
        "ex_ante_utility_regret": ex_ante_utility_regret,
        "ex_ante_utility_tracking": ex_ante_utility_tracking,
        "ex_ante_signed_utility_gap": ex_ante_signed_utility_gap,
        "ex_ante_predicted_return": ex_ante_predicted_return,
        "ex_ante_target_return": ex_ante_target_return,
        "ex_ante_predicted_risk": ex_ante_predicted_risk,
        "ex_ante_target_risk": ex_ante_target_risk,
        "ex_ante_return_tracking": ex_ante_return_tracking,
        "ex_ante_risk_tracking": ex_ante_risk_tracking,
        "cash_tracking_loss": cash_tracking_loss,
        "predicted_cash_weight": predicted_cash_weight,
        "target_cash_weight": target_cash_weight,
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


class SameEndStepBatchSampler:
    """Batch trajectories at the same market date before moving to another date."""

    def __init__(
        self,
        groups: list[list[int]],
        *,
        groups_per_batch: int,
        generator: torch.Generator,
        shuffle: bool = True,
    ) -> None:
        if not groups:
            raise ValueError("Same-state batching requires at least one complete date group.")
        self.groups = [list(group) for group in groups]
        self.groups_per_batch = max(1, int(groups_per_batch))
        self.generator = generator
        self.shuffle = bool(shuffle)

    def __iter__(self):
        if self.shuffle:
            order = torch.randperm(
                len(self.groups), generator=self.generator
            ).tolist()
        else:
            order = list(range(len(self.groups)))
        for start in range(0, len(order), self.groups_per_batch):
            batch = []
            for group_index in order[start : start + self.groups_per_batch]:
                batch.extend(self.groups[int(group_index)])
            if batch:
                yield batch

    def __len__(self) -> int:
        return math.ceil(len(self.groups) / self.groups_per_batch)


class TwoAxisContrastBatchSampler:
    """Combine same-state lambda and RTG-quality contrasts in every batch."""

    def __init__(
        self,
        lambda_groups: list[list[int]],
        quality_groups: list[list[int]],
        *,
        lambda_groups_per_batch: int,
        quality_groups_per_batch: int,
        generator: torch.Generator,
        shuffle: bool = True,
    ) -> None:
        if not lambda_groups or not quality_groups:
            raise ValueError(
                "Two-axis sampling requires both complete lambda and quality groups."
            )
        self.lambda_groups = [list(group) for group in lambda_groups]
        self.quality_groups = [list(group) for group in quality_groups]
        self.lambda_groups_per_batch = max(1, int(lambda_groups_per_batch))
        self.quality_groups_per_batch = max(1, int(quality_groups_per_batch))
        self.generator = generator
        self.shuffle = bool(shuffle)

    def _order(self, length: int) -> list[int]:
        if self.shuffle:
            return torch.randperm(length, generator=self.generator).tolist()
        return list(range(length))

    @staticmethod
    def _cyclic_slice(order: list[int], start: int, count: int) -> list[int]:
        return [order[(start + offset) % len(order)] for offset in range(count)]

    def __iter__(self):
        lambda_order = self._order(len(self.lambda_groups))
        quality_order = self._order(len(self.quality_groups))
        for batch_index in range(len(self)):
            lambda_indices = self._cyclic_slice(
                lambda_order,
                batch_index * self.lambda_groups_per_batch,
                self.lambda_groups_per_batch,
            )
            quality_indices = self._cyclic_slice(
                quality_order,
                batch_index * self.quality_groups_per_batch,
                self.quality_groups_per_batch,
            )
            batch = []
            seen = set()
            for group_index in lambda_indices:
                for sample_index in self.lambda_groups[int(group_index)]:
                    if sample_index not in seen:
                        seen.add(sample_index)
                        batch.append(sample_index)
            for group_index in quality_indices:
                for sample_index in self.quality_groups[int(group_index)]:
                    if sample_index not in seen:
                        seen.add(sample_index)
                        batch.append(sample_index)
            if batch:
                yield batch

    def __len__(self) -> int:
        lambda_batches = math.ceil(
            len(self.lambda_groups) / self.lambda_groups_per_batch
        )
        quality_batches = math.ceil(
            len(self.quality_groups) / self.quality_groups_per_batch
        )
        return max(lambda_batches, quality_batches)


def _same_end_step_groups(
    dataset: MaskedTrajectoryDataset,
    subset_indices: list[int],
    sampling_config: dict[str, Any],
) -> list[list[int]]:
    grouped: dict[int, list[int]] = {}
    for subset_position, sample_position in enumerate(subset_indices):
        _, end_step = dataset.samples[sample_position]
        grouped.setdefault(int(end_step), []).append(int(subset_position))

    expected_size = max(len(group) for group in grouped.values())
    minimum_size = max(2, int(sampling_config.get("minimum_group_size", 2)))
    require_complete = bool(sampling_config.get("require_complete_groups", True))
    groups = [
        group
        for _, group in sorted(grouped.items())
        if len(group) >= minimum_size
        and (not require_complete or len(group) == expected_size)
    ]
    if not groups:
        raise ValueError(
            "Same-state batching found no usable date groups. "
            "Check the trajectory lengths, split, and minimum_group_size."
        )
    return groups


def _teacher_lambda_value(trajectory: dict[str, Any]) -> float:
    variant = trajectory.get("variant", {})
    raw_value = variant.get("risk_aversion", variant.get("teacher_lambda"))
    if raw_value is not None:
        return float(raw_value)
    labels = np.asarray(trajectory.get("lambdas", []), dtype=np.float32).reshape(-1)
    if labels.size == 0 or not np.allclose(labels, labels[0]):
        raise ValueError(
            "Two-axis sampling requires a trajectory-wise teacher lambda."
        )
    return float(labels[0])


def _conditioning_contrast_groups(
    dataset: MaskedTrajectoryDataset,
    subset_indices: list[int],
    sampling_config: dict[str, Any],
) -> tuple[list[list[int]], list[list[int]]]:
    """Group matched samples along the lambda and trajectory-quality axes."""
    lambda_grouped: dict[tuple[int, str], list[int]] = {}
    quality_grouped: dict[tuple[int, float], list[int]] = {}
    teacher_lambdas = set()
    variant_keys = set()
    for subset_position, sample_position in enumerate(subset_indices):
        trajectory_index, end_step = dataset.samples[sample_position]
        trajectory = dataset.trajectories[trajectory_index]
        teacher_lambda = round(_teacher_lambda_value(trajectory), 8)
        variant_key = _paired_teacher_group_key(trajectory)
        teacher_lambdas.add(teacher_lambda)
        variant_keys.add(variant_key)
        lambda_grouped.setdefault((int(end_step), variant_key), []).append(
            int(subset_position)
        )
        quality_grouped.setdefault((int(end_step), teacher_lambda), []).append(
            int(subset_position)
        )

    expected_lambda_count = int(
        sampling_config.get("expected_lambda_count", len(teacher_lambdas))
    )
    expected_quality_count = int(
        sampling_config.get("expected_quality_count", len(variant_keys))
    )
    require_complete = bool(sampling_config.get("require_complete_groups", True))

    def select_groups(
        grouped: dict[tuple[Any, ...], list[int]],
        expected_size: int,
    ) -> list[list[int]]:
        selected = []
        for _, group in sorted(grouped.items(), key=lambda item: str(item[0])):
            unique = list(dict.fromkeys(group))
            if len(unique) < 2:
                continue
            if require_complete and len(unique) != expected_size:
                continue
            selected.append(unique)
        return selected

    lambda_groups = select_groups(lambda_grouped, expected_lambda_count)
    quality_groups = select_groups(quality_grouped, expected_quality_count)
    if not lambda_groups or not quality_groups:
        raise ValueError(
            "Two-axis sampling found no complete groups. Expected "
            f"{expected_lambda_count} lambda samples and {expected_quality_count} "
            "quality samples per matched state."
        )
    return lambda_groups, quality_groups


def _effective_loader_batch_size(loader: DataLoader) -> int:
    configured = getattr(loader, "effective_batch_size", None)
    if configured is not None:
        return max(1, int(configured))
    batch_size = getattr(loader, "batch_size", None)
    return 1 if batch_size is None else max(1, int(batch_size))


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

    total_train_windows = len(train_indices)
    total_validation_windows = len(val_indices)
    train_kwargs = {
        "batch_size": int(train_config["batch_size"]),
        "num_workers": int(train_config.get("num_workers", 0)),
    }
    val_kwargs = {
        "batch_size": int(train_config.get("validation_batch_size", train_config["batch_size"])),
        "num_workers": int(train_config.get("num_workers", 0)),
    }
    validation_max_batches_value = train_config.get("validation_max_batches")
    if validation_max_batches_value not in {None, "none", "None"}:
        validation_rows = min(
            len(val_indices),
            max(1, int(validation_max_batches_value)) * val_kwargs["batch_size"],
        )
        if validation_rows < len(val_indices):
            selected_positions = np.linspace(0, len(val_indices) - 1, num=validation_rows, dtype=int)
            val_indices = [val_indices[int(position)] for position in selected_positions]
    generator = torch.Generator().manual_seed(int(seed))
    train_subset = Subset(dataset, train_indices)
    contrast_config = train_config.get("conditioning_contrast_sampling", {})
    paired_state_config = train_config.get("paired_state_sampling", {})
    sampling_config = train_config.get("balanced_sampling", {})
    if bool(contrast_config.get("enabled", False)):
        lambda_groups, quality_groups = _conditioning_contrast_groups(
            dataset, train_indices, contrast_config
        )
        batch_sampler = TwoAxisContrastBatchSampler(
            lambda_groups,
            quality_groups,
            lambda_groups_per_batch=int(
                contrast_config.get("lambda_groups_per_batch", 1)
            ),
            quality_groups_per_batch=int(
                contrast_config.get("quality_groups_per_batch", 1)
            ),
            generator=generator,
            shuffle=bool(contrast_config.get("shuffle", True)),
        )
        train_loader = DataLoader(
            train_subset,
            batch_sampler=batch_sampler,
            num_workers=int(train_config.get("num_workers", 0)),
        )
        lambda_size = int(round(np.median([len(group) for group in lambda_groups])))
        quality_size = int(round(np.median([len(group) for group in quality_groups])))
        train_loader.effective_batch_size = (
            lambda_size * int(contrast_config.get("lambda_groups_per_batch", 1))
            + quality_size * int(contrast_config.get("quality_groups_per_batch", 1))
        )
        train_loader.lambda_contrast_group_size = lambda_size
        train_loader.quality_contrast_group_size = quality_size
        train_loader.lambda_contrast_groups = len(lambda_groups)
        train_loader.quality_contrast_groups = len(quality_groups)
    elif bool(paired_state_config.get("enabled", False)):
        same_state_groups = _same_end_step_groups(
            dataset, train_indices, paired_state_config
        )
        batch_sampler = SameEndStepBatchSampler(
            same_state_groups,
            groups_per_batch=int(paired_state_config.get("groups_per_batch", 1)),
            generator=generator,
            shuffle=bool(paired_state_config.get("shuffle", True)),
        )
        train_loader = DataLoader(
            train_subset,
            batch_sampler=batch_sampler,
            num_workers=int(train_config.get("num_workers", 0)),
        )
        group_sizes = np.asarray([len(group) for group in same_state_groups], dtype=int)
        train_loader.effective_batch_size = int(
            round(float(np.median(group_sizes)))
            * int(paired_state_config.get("groups_per_batch", 1))
        )
        train_loader.same_state_group_size = int(round(float(np.median(group_sizes))))
        train_loader.same_state_groups = len(same_state_groups)
    elif bool(sampling_config.get("enabled", False)):
        strategy_values = []
        lambda_values = []
        quality_values = []
        for sample_position in train_indices:
            trajectory_index, end_step = dataset.samples[sample_position]
            trajectory = dataset.trajectories[trajectory_index]
            strategy_values.append(str(trajectory["strategy_name"]))
            labels = np.asarray(trajectory.get("lambdas", [1.0]), dtype=np.float32)
            lambda_values.append(float(labels[min(int(end_step), len(labels) - 1)]))
            quality = np.asarray(trajectory.get("teacher_quality", [1.0]), dtype=np.float32).reshape(-1)
            quality_values.append(float(quality[min(int(end_step), len(quality) - 1)]))

        strategy_counts = pd.Series(strategy_values).value_counts().to_dict()
        lambda_counts = pd.Series(lambda_values).value_counts().to_dict()
        strategy_power = float(sampling_config.get("strategy_power", 0.25))
        lambda_power = float(sampling_config.get("lambda_power", 0.50))
        quality_power = float(sampling_config.get("quality_power", 1.0))
        minimum_quality = float(sampling_config.get("minimum_quality", 0.05))
        sample_weights = np.asarray(
            [
                (1.0 / max(float(strategy_counts[strategy]), 1.0)) ** strategy_power
                * (1.0 / max(float(lambda_counts[lambda_value]), 1.0)) ** lambda_power
                * max(float(quality), minimum_quality) ** quality_power
                for strategy, lambda_value, quality in zip(strategy_values, lambda_values, quality_values)
            ],
            dtype=np.float64,
        )
        endpoint_boost = max(
            1.0,
            float(sampling_config.get("endpoint_lambda_boost", 1.0)),
        )
        endpoint_values = [
            float(value)
            for value in sampling_config.get("endpoint_lambda_values", [])
        ]
        if endpoint_boost > 1.0 and endpoint_values:
            endpoint_mask = np.asarray(
                [
                    any(
                        np.isclose(lambda_value, endpoint, rtol=1e-6, atol=1e-8)
                        for endpoint in endpoint_values
                    )
                    for lambda_value in lambda_values
                ],
                dtype=bool,
            )
            sample_weights[endpoint_mask] *= endpoint_boost
        sample_weights /= max(float(np.median(sample_weights)), 1e-12)
        max_ratio = max(1.0, float(sampling_config.get("max_weight_ratio", 10.0)))
        sample_weights = np.clip(sample_weights, 1.0 / max_ratio, max_ratio)
        sampler = WeightedRandomSampler(
            weights=torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(train_subset),
            replacement=True,
            generator=generator,
        )
        train_loader = DataLoader(train_subset, sampler=sampler, **train_kwargs)
    else:
        train_loader = DataLoader(train_subset, shuffle=True, generator=generator, **train_kwargs)
    val_loader = DataLoader(Subset(dataset, val_indices), shuffle=False, **val_kwargs)
    train_loader.total_split_windows = total_train_windows
    val_loader.total_split_windows = total_validation_windows
    return train_loader, val_loader


def _predict(model: nn.Module, batch: dict[str, torch.Tensor], use_lambda: bool) -> torch.Tensor:
    previous_actions = batch.get("model_prev_actions", batch["prev_actions"])
    returns_to_go = batch.get("model_returns_to_go", batch["returns_to_go"])
    if use_lambda:
        kwargs = {
            "states": batch["states"],
            "prev_actions": previous_actions,
            "returns_to_go": returns_to_go,
            "timesteps": batch["timesteps"],
            "attention_mask": batch["attention_mask"],
            "action_mask": batch["action_mask"],
            "lambdas": batch["lambdas"],
        }
        if bool(getattr(model, "accepts_raw_lambdas", False)):
            kwargs["raw_lambdas"] = batch.get("raw_lambdas")
        return model(**kwargs)
    return model(
        states=batch["states"],
        actions=previous_actions,
        returns_to_go=returns_to_go,
        timesteps=batch["timesteps"],
        attention_mask=batch["attention_mask"],
        action_mask=batch["action_mask"],
    )


def _augment_model_conditioning_inputs(
    batch: dict[str, torch.Tensor],
    train_config: dict[str, Any],
) -> dict[str, torch.Tensor]:
    previous_dropout = float(train_config.get("prev_action_dropout_probability", 0.0))
    rtg_dropout = float(train_config.get("rtg_dropout_probability", 0.0))
    if previous_dropout <= 0.0 and rtg_dropout <= 0.0:
        return batch

    augmented = dict(batch)
    if previous_dropout > 0.0:
        mask = batch["action_mask"].float()
        uniform = mask / mask.sum(dim=-1, keepdim=True).clamp_min(1.0)
        drop = torch.rand(
            (batch["prev_actions"].shape[0], 1, 1),
            device=batch["prev_actions"].device,
        ) < previous_dropout
        augmented["model_prev_actions"] = torch.where(drop, uniform, batch["prev_actions"])
    if rtg_dropout > 0.0:
        drop = torch.rand(
            (batch["returns_to_go"].shape[0], 1, 1),
            device=batch["returns_to_go"].device,
        ) < rtg_dropout
        augmented["model_returns_to_go"] = torch.where(
            drop,
            torch.zeros_like(batch["returns_to_go"]),
            batch["returns_to_go"],
        )
    return augmented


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
    normalize_concentration: bool = False,
    risk_source: str = "realized_next_day",
) -> dict[str, torch.Tensor]:
    mask = batch["action_mask"].float()
    attention = batch["attention_mask"].float()
    denom = attention.sum().clamp_min(1.0)
    weights = weights * mask
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    use_ex_ante = str(risk_source).lower() in {
        "ex_ante",
        "ex_ante_factor",
        "factor_covariance",
        "expected",
    }
    if use_ex_ante:
        required = {
            "ex_ante_expected_returns",
            "ex_ante_idiosyncratic_variance",
            "ex_ante_factor_beta",
            "ex_ante_factor_variance",
        }
        missing = sorted(required.difference(batch))
        if missing:
            raise ValueError("Ex-ante lambda control is missing batch fields: " + ", ".join(missing))
        expected = torch.where(
            mask > 0.0,
            torch.nan_to_num(batch["ex_ante_expected_returns"].float(), nan=0.0),
            torch.zeros_like(batch["ex_ante_expected_returns"], dtype=torch.float32),
        )
        idio = torch.where(
            mask > 0.0,
            torch.nan_to_num(batch["ex_ante_idiosyncratic_variance"].float(), nan=0.0).clamp_min(0.0),
            torch.zeros_like(batch["ex_ante_idiosyncratic_variance"], dtype=torch.float32),
        )
        beta = torch.where(
            mask > 0.0,
            torch.nan_to_num(batch["ex_ante_factor_beta"].float(), nan=0.0),
            torch.zeros_like(batch["ex_ante_factor_beta"], dtype=torch.float32),
        )
        factor_variance = torch.nan_to_num(
            batch["ex_ante_factor_variance"].float().squeeze(-1),
            nan=0.0,
        ).clamp_min(0.0)
        step_returns = (weights * expected).sum(dim=-1)
        second_moment = (
            torch.square(weights) * idio
        ).sum(dim=-1) + factor_variance * torch.square((weights * beta).sum(dim=-1))
        downside = second_moment
        return_scale = 1.0
    else:
        forward_returns = torch.where(
            mask > 0.0,
            torch.nan_to_num(batch["forward_returns"].float(), nan=0.0, posinf=0.0, neginf=0.0),
            torch.zeros_like(batch["forward_returns"], dtype=torch.float32),
        )
        step_returns = (weights * forward_returns).sum(dim=-1)
        downside = torch.square(torch.clamp(-step_returns, min=0.0))
        second_moment = torch.square(step_returns)
        return_scale = 252.0
    concentration = torch.square(weights).sum(dim=-1)
    if normalize_concentration:
        # Relative HHI is one for equal weight over the current tradable set.
        concentration = concentration * mask.sum(dim=-1).clamp_min(1.0)
    previous = batch["prev_actions"].float() * mask
    previous = previous / previous.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    turnover = 0.5 * torch.abs(weights - previous).sum(dim=-1)
    return {
        "return": (step_returns * attention).sum() / denom * return_scale,
        "downside": (downside * attention).sum() / denom * return_scale,
        "second_moment": (second_moment * attention).sum() / denom * return_scale,
        "concentration": (concentration * attention).sum() / denom,
        "turnover": (turnover * attention).sum() / denom,
    }


def _empty_lambda_control(reference: torch.Tensor) -> dict[str, torch.Tensor]:
    zero = torch.zeros((), dtype=reference.dtype, device=reference.device)
    return {
        "lambda_control_loss": zero,
        "lambda_control_penalty": zero,
        "lambda_control_risk_gap": zero,
        "lambda_control_return_gap": zero,
        "lambda_control_action_l1": zero,
        "lambda_control_low_return": zero,
        "lambda_control_high_return": zero,
        "lambda_control_low_risk": zero,
        "lambda_control_high_risk": zero,
        "lambda_control_cash_gap": zero,
        "lambda_control_low_cash": zero,
        "lambda_control_high_cash": zero,
        "lambda_paired_teacher_loss": zero,
        "lambda_paired_teacher_penalty": zero,
        "lambda_paired_endpoint_active_share": zero,
        "lambda_paired_delta_active_share": zero,
        "lambda_paired_cash_endpoint_error": zero,
        "lambda_paired_cash_gap_error": zero,
        "lambda_paired_return_gap_error": zero,
        "lambda_paired_risk_gap_error": zero,
        "lambda_paired_target_action_l1": zero,
        "lambda_paired_target_cash_gap": zero,
    }


def lambda_control_components(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    train_config: dict[str, Any],
    normalizer: MaskedNormalizer | None,
    use_lambda: bool,
) -> dict[str, torch.Tensor]:
    control_config = train_config.get("lambda_control", {})
    paired_config = train_config.get("paired_lambda_supervision", {})
    control_enabled = bool(control_config.get("enabled", False))
    paired_enabled = bool(paired_config.get("enabled", False))
    if not use_lambda or normalizer is None or not (control_enabled or paired_enabled):
        return _empty_lambda_control(batch["states"])

    configured_low = float(
        paired_config.get("low_lambda", control_config.get("low_lambda", 0.05))
    )
    configured_high = float(
        paired_config.get("high_lambda", control_config.get("high_lambda", 20.0))
    )
    low_lambda = configured_low
    high_lambda = configured_high
    pair_sampling = str(control_config.get("pair_sampling", "endpoints")).lower()
    lambda_grid = sorted({float(value) for value in control_config.get("lambda_grid", [])})
    if (
        control_enabled
        and not paired_enabled
        and model.training
        and pair_sampling in {"random", "random_grid", "random_ordered_grid"}
        and len(lambda_grid) >= 2
    ):
        low_index = int(torch.randint(0, len(lambda_grid) - 1, (1,), device=batch["states"].device).item())
        high_index = int(
            torch.randint(low_index + 1, len(lambda_grid), (1,), device=batch["states"].device).item()
        )
        low_lambda = lambda_grid[low_index]
        high_lambda = lambda_grid[high_index]
    low_batch = dict(batch)
    high_batch = dict(batch)
    low_batch["lambdas"] = _normalized_lambda_tensor(batch["lambdas"], low_lambda, normalizer)
    high_batch["lambdas"] = _normalized_lambda_tensor(batch["lambdas"], high_lambda, normalizer)
    low_batch["raw_lambdas"] = torch.full_like(batch["raw_lambdas"], low_lambda)
    high_batch["raw_lambdas"] = torch.full_like(batch["raw_lambdas"], high_lambda)
    if paired_enabled and bool(paired_config.get("neutralize_previous_action", True)):
        uniform = batch["action_mask"].float()
        uniform = uniform / uniform.sum(dim=-1, keepdim=True).clamp_min(1.0)
        low_batch["model_prev_actions"] = uniform
        high_batch["model_prev_actions"] = uniform
    if paired_enabled and bool(paired_config.get("neutralize_rtg", True)):
        neutral_rtg = torch.zeros_like(batch["returns_to_go"])
        low_batch["model_returns_to_go"] = neutral_rtg
        high_batch["model_returns_to_go"] = neutral_rtg

    restore_training = bool(model.training)
    deterministic_pair = bool(control_config.get("deterministic_pair", False))
    if deterministic_pair and restore_training:
        model.eval()
    try:
        low_weights = _predict(model, low_batch, use_lambda=True)
        high_weights = _predict(model, high_batch, use_lambda=True)
    finally:
        if deterministic_pair and restore_training:
            model.train()

    normalize_concentration = bool(control_config.get("normalize_concentration", False))
    risk_source = str(control_config.get("risk_source", "realized_next_day"))
    low_stats = _portfolio_batch_stats(
        low_weights,
        batch,
        normalize_concentration=normalize_concentration,
        risk_source=risk_source,
    )
    high_stats = _portfolio_batch_stats(
        high_weights,
        batch,
        normalize_concentration=normalize_concentration,
        risk_source=risk_source,
    )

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

    full_log_span = max(
        math.log10(max(configured_high, 1e-6)) - math.log10(max(configured_low, 1e-6)),
        1e-6,
    )
    pair_log_span = max(
        math.log10(max(high_lambda, 1e-6)) - math.log10(max(low_lambda, 1e-6)),
        0.0,
    )
    pair_fraction = pair_log_span / full_log_span
    risk_margin = float(control_config.get("risk_margin", 0.0)) * pair_fraction
    risk_reduction_fraction = float(control_config.get("risk_reduction_fraction", 0.0)) * pair_fraction
    risk_penalty = torch.relu(
        high_risk - (1.0 - risk_reduction_fraction) * low_risk + risk_margin
    )
    turnover_penalty = torch.relu(high_stats["turnover"] - low_stats["turnover"])
    concentration_penalty = torch.relu(high_stats["concentration"] - low_stats["concentration"])
    return_penalty = torch.relu(high_stats["return"] - low_stats["return"])

    attention = batch["attention_mask"].float()
    attention_denom = attention.sum().clamp_min(1.0)
    cash_index = int(control_config.get("cash_index", -1))
    if cash_index < 0:
        cash_index += low_weights.shape[-1]
    if 0 <= cash_index < low_weights.shape[-1]:
        low_cash = (low_weights[..., cash_index] * attention).sum() / attention_denom
        high_cash = (high_weights[..., cash_index] * attention).sum() / attention_denom
    else:
        low_cash = torch.zeros((), dtype=low_weights.dtype, device=low_weights.device)
        high_cash = torch.zeros((), dtype=low_weights.dtype, device=low_weights.device)
    cash_gap = high_cash - low_cash
    scaled_min_cash_increase = float(control_config.get("min_cash_increase", 0.0)) * pair_fraction
    cash_order_penalty = torch.relu(scaled_min_cash_increase - cash_gap)

    action_l1_per_step = torch.abs(low_weights - high_weights).sum(dim=-1)
    action_l1 = (action_l1_per_step * attention).sum() / attention.sum().clamp_min(1.0)
    scaled_min_action_l1 = float(control_config.get("min_action_l1", 0.03)) * pair_log_span / full_log_span
    separation_penalty = torch.relu(scaled_min_action_l1 - action_l1)

    ordering_penalty = (
        float(control_config.get("risk_order_weight", 1.0)) * risk_penalty
        + float(control_config.get("turnover_order_weight", 0.25)) * turnover_penalty
        + float(control_config.get("concentration_order_weight", 0.25)) * concentration_penalty
        + float(control_config.get("return_order_weight", 0.05)) * return_penalty
        + float(control_config.get("separation_weight", 0.05)) * separation_penalty
        + float(control_config.get("cash_order_weight", 0.0)) * cash_order_penalty
    )
    if not control_enabled:
        ordering_penalty = torch.zeros_like(ordering_penalty)

    paired_teacher_penalty = torch.zeros_like(ordering_penalty)
    paired_teacher_loss = torch.zeros_like(ordering_penalty)
    paired_endpoint_active_share = torch.zeros_like(ordering_penalty)
    paired_delta_active_share = torch.zeros_like(ordering_penalty)
    paired_cash_endpoint_error = torch.zeros_like(ordering_penalty)
    paired_cash_gap_error = torch.zeros_like(ordering_penalty)
    paired_return_gap_error = torch.zeros_like(ordering_penalty)
    paired_risk_gap_error = torch.zeros_like(ordering_penalty)
    paired_target_action_l1 = torch.zeros_like(ordering_penalty)
    paired_target_cash_gap = torch.zeros_like(ordering_penalty)
    if paired_enabled:
        required_pair_fields = {"paired_low_actions", "paired_high_actions"}
        missing_pair_fields = sorted(required_pair_fields.difference(batch))
        if missing_pair_fields:
            raise ValueError(
                "Paired lambda supervision is enabled but the batch is missing: "
                + ", ".join(missing_pair_fields)
            )
        mask = batch["action_mask"].float()
        target_low = batch["paired_low_actions"].float() * mask
        target_high = batch["paired_high_actions"].float() * mask
        target_low = target_low / target_low.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        target_high = target_high / target_high.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        valid_attention = batch["attention_mask"].float() * (mask.sum(dim=-1) > 0.0).float()
        paired_denom = valid_attention.sum().clamp_min(1.0)

        low_active_share = 0.5 * torch.abs(low_weights - target_low).sum(dim=-1)
        high_active_share = 0.5 * torch.abs(high_weights - target_high).sum(dim=-1)
        paired_endpoint_active_share = (
            0.5 * (low_active_share + high_active_share) * valid_attention
        ).sum() / paired_denom
        predicted_delta = high_weights - low_weights
        target_delta = target_high - target_low
        delta_active_share = 0.5 * torch.abs(predicted_delta - target_delta).sum(dim=-1)
        paired_delta_active_share = (delta_active_share * valid_attention).sum() / paired_denom
        target_action_l1 = torch.abs(target_delta).sum(dim=-1)
        paired_target_action_l1 = (target_action_l1 * valid_attention).sum() / paired_denom

        target_low_stats = _portfolio_batch_stats(
            target_low,
            batch,
            normalize_concentration=normalize_concentration,
            risk_source=risk_source,
        )
        target_high_stats = _portfolio_batch_stats(
            target_high,
            batch,
            normalize_concentration=normalize_concentration,
            risk_source=risk_source,
        )
        target_low_risk = (
            float(risk_weights.get("downside", 1.0)) * target_low_stats["downside"]
            + float(risk_weights.get("second_moment", 0.25)) * target_low_stats["second_moment"]
            + float(risk_weights.get("concentration", 0.10)) * target_low_stats["concentration"]
            + float(risk_weights.get("turnover", 0.05)) * target_low_stats["turnover"]
        )
        target_high_risk = (
            float(risk_weights.get("downside", 1.0)) * target_high_stats["downside"]
            + float(risk_weights.get("second_moment", 0.25)) * target_high_stats["second_moment"]
            + float(risk_weights.get("concentration", 0.10)) * target_high_stats["concentration"]
            + float(risk_weights.get("turnover", 0.05)) * target_high_stats["turnover"]
        )
        return_beta = max(float(paired_config.get("return_huber_beta", 0.01)), 1e-8)
        risk_beta = max(float(paired_config.get("risk_huber_beta", 0.002)), 1e-8)
        paired_return_gap_error = F.smooth_l1_loss(
            low_stats["return"] - high_stats["return"],
            target_low_stats["return"] - target_high_stats["return"],
            beta=return_beta,
        )
        paired_risk_gap_error = F.smooth_l1_loss(
            low_risk - high_risk,
            target_low_risk - target_high_risk,
            beta=risk_beta,
        )

        if 0 <= cash_index < low_weights.shape[-1]:
            cash_beta = max(float(paired_config.get("cash_huber_beta", 0.02)), 1e-8)
            target_low_cash = target_low[..., cash_index]
            target_high_cash = target_high[..., cash_index]
            low_cash_error = F.smooth_l1_loss(
                low_weights[..., cash_index], target_low_cash, reduction="none", beta=cash_beta
            )
            high_cash_error = F.smooth_l1_loss(
                high_weights[..., cash_index], target_high_cash, reduction="none", beta=cash_beta
            )
            paired_cash_endpoint_error = (
                0.5 * (low_cash_error + high_cash_error) * valid_attention
            ).sum() / paired_denom
            predicted_cash_delta = high_weights[..., cash_index] - low_weights[..., cash_index]
            target_cash_delta = target_high_cash - target_low_cash
            paired_cash_gap_error = (
                F.smooth_l1_loss(
                    predicted_cash_delta,
                    target_cash_delta,
                    reduction="none",
                    beta=cash_beta,
                )
                * valid_attention
            ).sum() / paired_denom
            paired_target_cash_gap = (target_cash_delta * valid_attention).sum() / paired_denom

        paired_teacher_penalty = (
            float(paired_config.get("endpoint_action_weight", 0.50))
            * paired_endpoint_active_share
            + float(paired_config.get("action_delta_weight", 0.50))
            * paired_delta_active_share
            + float(paired_config.get("cash_endpoint_weight", 0.50))
            * paired_cash_endpoint_error
            + float(paired_config.get("cash_gap_weight", 0.25))
            * paired_cash_gap_error
            + float(paired_config.get("return_gap_weight", 0.10))
            * paired_return_gap_error
            + float(paired_config.get("risk_gap_weight", 0.25))
            * paired_risk_gap_error
        )
        paired_teacher_loss = float(paired_config.get("weight", 0.25)) * paired_teacher_penalty

    total_control_loss = (
        float(control_config.get("weight", 0.05)) * ordering_penalty
        + paired_teacher_loss
    )
    return {
        "lambda_control_loss": total_control_loss,
        "lambda_control_penalty": ordering_penalty,
        "lambda_control_risk_gap": high_risk - low_risk,
        "lambda_control_return_gap": low_stats["return"] - high_stats["return"],
        "lambda_control_action_l1": action_l1,
        "lambda_control_low_return": low_stats["return"],
        "lambda_control_high_return": high_stats["return"],
        "lambda_control_low_risk": low_risk,
        "lambda_control_high_risk": high_risk,
        "lambda_control_cash_gap": cash_gap,
        "lambda_control_low_cash": low_cash,
        "lambda_control_high_cash": high_cash,
        "lambda_paired_teacher_loss": paired_teacher_loss,
        "lambda_paired_teacher_penalty": paired_teacher_penalty,
        "lambda_paired_endpoint_active_share": paired_endpoint_active_share,
        "lambda_paired_delta_active_share": paired_delta_active_share,
        "lambda_paired_cash_endpoint_error": paired_cash_endpoint_error,
        "lambda_paired_cash_gap_error": paired_cash_gap_error,
        "lambda_paired_return_gap_error": paired_return_gap_error,
        "lambda_paired_risk_gap_error": paired_risk_gap_error,
        "lambda_paired_target_action_l1": paired_target_action_l1,
        "lambda_paired_target_cash_gap": paired_target_cash_gap,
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
            raw_lambdas=batch.get("raw_lambdas"),
            ex_ante_expected_returns=batch.get("ex_ante_expected_returns"),
            ex_ante_idiosyncratic_variance=batch.get("ex_ante_idiosyncratic_variance"),
            ex_ante_factor_beta=batch.get("ex_ante_factor_beta"),
            ex_ante_factor_variance=batch.get("ex_ante_factor_variance"),
        )
        control_config = train_config.get("lambda_control", {})
        paired_config = train_config.get("paired_lambda_supervision", {})
        evaluate_control = bool(control_config.get("evaluate_during_validation", True))
        control_or_pair_enabled = bool(control_config.get("enabled", False)) or bool(
            paired_config.get("enabled", False)
        )
        control = (
            lambda_control_components(model, batch, train_config, normalizer, use_lambda)
            if evaluate_control
            else _empty_lambda_control(batch["states"])
        )
        if control_or_pair_enabled and use_lambda and evaluate_control:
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


def _capture_rng_state(train_loader: DataLoader) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    generator = getattr(train_loader, "generator", None)
    if generator is not None:
        state["train_loader_generator"] = generator.get_state()
    sampler_generator = getattr(getattr(train_loader, "sampler", None), "generator", None)
    if sampler_generator is not None:
        state["sampler_generator"] = sampler_generator.get_state()
    batch_sampler_generator = getattr(
        getattr(train_loader, "batch_sampler", None), "generator", None
    )
    if batch_sampler_generator is not None:
        state["batch_sampler_generator"] = batch_sampler_generator.get_state()
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    return state


def _restore_rng_state(state: dict[str, Any], train_loader: DataLoader) -> None:
    if not state:
        return
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    generator = getattr(train_loader, "generator", None)
    if generator is not None and "train_loader_generator" in state:
        generator.set_state(state["train_loader_generator"].cpu())
    sampler_generator = getattr(getattr(train_loader, "sampler", None), "generator", None)
    if sampler_generator is not None and "sampler_generator" in state:
        sampler_generator.set_state(state["sampler_generator"].cpu())
    batch_sampler_generator = getattr(
        getattr(train_loader, "batch_sampler", None), "generator", None
    )
    if batch_sampler_generator is not None and "batch_sampler_generator" in state:
        batch_sampler_generator.set_state(state["batch_sampler_generator"].cpu())
    if torch.cuda.is_available() and "cuda" in state:
        torch.cuda.set_rng_state_all(state["cuda"])
    if torch.backends.mps.is_available() and "mps" in state:
        torch.mps.set_rng_state(state["mps"].cpu())


def _atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    ensure_dir(path.parent)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _load_training_checkpoint(path: Path, device: torch.device) -> dict[str, Any]:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def train_masked_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    train_config: dict[str, Any],
    device: torch.device,
    use_lambda: bool,
    normalizer: MaskedNormalizer | None = None,
    test_evaluator: Callable[[nn.Module, int], dict[str, float]] | None = None,
    training_observer: Callable[..., None] | None = None,
) -> tuple[nn.Module, list[dict[str, float]]]:
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config.get("weight_decay", 5e-4)),
        eps=float(train_config.get("adam_eps", 1e-6)),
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
    history: list[dict[str, Any]] = []
    final_epoch = int(train_config["epochs"])
    early_config = train_config.get("early_stopping", {})
    early_enabled = bool(early_config.get("enabled", False))
    patience = int(early_config.get("patience", 15))
    min_delta = float(early_config.get("min_delta", 1e-4))
    min_epochs = int(early_config.get("min_epochs", 1))
    bad_epochs = 0
    consecutive_increases = 0
    consecutive_probe_successes = 0
    previous_monitor_value: float | None = None
    state_noise_std = float(train_config.get("state_noise_std", 0.0))
    max_train_batches_value = train_config.get("max_train_batches")
    max_train_batches = (
        None
        if max_train_batches_value in {None, "none", "None"}
        else max(1, int(max_train_batches_value))
    )
    validation_interval = max(1, int(train_config.get("validation_every_epochs", 1)))
    validation_max_batches_value = train_config.get("validation_max_batches")
    validation_max_batches = (
        None
        if validation_max_batches_value in {None, "none", "None"}
        else max(1, int(validation_max_batches_value))
    )
    control_config = train_config.get("lambda_control", {})
    paired_config = train_config.get("paired_lambda_supervision", {})
    control_or_pair_enabled = bool(control_config.get("enabled", False)) or bool(
        paired_config.get("enabled", False)
    )
    control_interval = max(1, int(control_config.get("every_batches", 1)))
    scale_sparse_control = bool(control_config.get("scale_sparse_updates", True))
    fixed_log_config = train_config.get("fixed_objective_log", {})
    fixed_log_enabled = bool(fixed_log_config.get("enabled", False))
    fixed_log_interval = max(1, int(fixed_log_config.get("every_epochs", 1)))
    fixed_log_max_batches_value = fixed_log_config.get("max_train_batches")
    fixed_log_max_batches = None if fixed_log_max_batches_value in {None, "none", "None"} else int(fixed_log_max_batches_value)
    progress_every = max(0, int(train_config.get("progress_every_epochs", 0)))
    checkpoint_config = train_config.get("checkpoint", {})
    checkpoint_enabled = bool(checkpoint_config.get("enabled", False))
    checkpoint_path_value = checkpoint_config.get("path")
    checkpoint_path = Path(checkpoint_path_value) if checkpoint_path_value else None
    checkpoint_signature = str(checkpoint_config.get("signature", ""))
    checkpoint_every = max(1, int(checkpoint_config.get("every_epochs", 5)))
    start_epoch = 1
    optimizer_updates = 0
    fixed_train_loader = train_loader
    if fixed_log_enabled:
        fixed_dataset = train_loader.dataset
        effective_batch_size = _effective_loader_batch_size(train_loader)
        if fixed_log_max_batches is not None:
            fixed_rows = min(
                len(train_loader.dataset),
                fixed_log_max_batches * effective_batch_size,
            )
            fixed_indices = np.linspace(0, len(train_loader.dataset) - 1, num=fixed_rows, dtype=int)
            fixed_dataset = Subset(train_loader.dataset, fixed_indices.tolist())
        fixed_train_loader = DataLoader(
            fixed_dataset,
            batch_size=effective_batch_size,
            shuffle=False,
            num_workers=int(getattr(train_loader, "num_workers", 0)),
        )

    monitor_name = str(early_config.get("monitor", "val_selection_score"))
    best_val = math.inf

    def save_training_checkpoint(epoch: int, completed: bool = False) -> None:
        if not checkpoint_enabled or checkpoint_path is None:
            return
        if training_observer is not None:
            training_observer(
                "checkpoint", model=model, optimizer=optimizer, epoch=epoch,
                updates=optimizer_updates, history=history, completed=completed,
            )
        payload = {
            "format_version": 1,
            "signature": checkpoint_signature,
            "epoch": int(epoch),
            "completed": bool(completed),
            "model_state": deepcopy(model.state_dict()),
            "best_state": deepcopy(best_state),
            "optimizer_state": optimizer.state_dict(),
            "scheduler_state": None if scheduler is None else scheduler.state_dict(),
            "history": history,
            "best_val": float(best_val),
            "bad_epochs": int(bad_epochs),
            "consecutive_increases": int(consecutive_increases),
            "consecutive_probe_successes": int(consecutive_probe_successes),
            "previous_monitor_value": previous_monitor_value,
            "rng_state": _capture_rng_state(train_loader),
        }
        _atomic_torch_save(payload, checkpoint_path)

    if (
        checkpoint_enabled
        and checkpoint_path is not None
        and bool(checkpoint_config.get("resume", True))
        and checkpoint_path.exists()
    ):
        saved = _load_training_checkpoint(checkpoint_path, device)
        saved_signature = str(saved.get("signature", ""))
        if checkpoint_signature and saved_signature != checkpoint_signature:
            print(f"Ignoring incompatible checkpoint: {checkpoint_path}")
        else:
            model.load_state_dict(saved["model_state"])
            best_state = saved.get("best_state", deepcopy(saved["model_state"]))
            history = list(saved.get("history", []))
            if history:
                optimizer_updates = int(
                    history[-1].get(
                        "optimizer_updates",
                        max(0, int(saved.get("epoch", 0)))
                        * max(1, int(max_train_batches or len(train_loader))),
                    )
                )
            best_val = float(saved.get("best_val", math.inf))
            bad_epochs = int(saved.get("bad_epochs", 0))
            consecutive_increases = int(saved.get("consecutive_increases", 0))
            consecutive_probe_successes = int(saved.get("consecutive_probe_successes", 0))
            previous_monitor_value = saved.get("previous_monitor_value")
            start_epoch = int(saved.get("epoch", 0)) + 1
            if not bool(saved.get("completed", False)):
                optimizer.load_state_dict(saved["optimizer_state"])
                if scheduler is not None and saved.get("scheduler_state") is not None:
                    scheduler.load_state_dict(saved["scheduler_state"])
                _restore_rng_state(saved.get("rng_state", {}), train_loader)
            print(
                f"Loaded {'completed' if saved.get('completed', False) else 'training'} checkpoint "
                f"at epoch {int(saved.get('epoch', 0))}: {checkpoint_path}"
            )
            if bool(saved.get("completed", False)):
                model.load_state_dict(best_state)
                return model, history

    if not history:
        initial = evaluate_loss(
            model,
            val_loader,
            train_config,
            device,
            use_lambda,
            normalizer=normalizer,
            max_batches=validation_max_batches,
        )
        best_val = _selection_score(initial, train_config)
        initial_row = {
            "epoch": 0,
            "optimizer_updates": 0,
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
        previous_monitor_value = float(
            initial_row.get(monitor_name, initial_row.get("val_selection_score", initial_row["val_loss"]))
        )
        if progress_every > 0:
            print(
                f"epoch 0 | val_loss={initial_row['val_loss']:.6f} | "
                f"selection={initial_row['val_selection_score']:.6f}"
            )
        save_training_checkpoint(0)

    for epoch in range(start_epoch, final_epoch + 1):
        probe_stop_triggered = False
        model.train()
        train_rows = []
        train_loss_config = _scheduled_loss_config(train_config, epoch)
        for batch_index, batch in enumerate(train_loader):
            if max_train_batches is not None and batch_index >= max_train_batches:
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            if state_noise_std > 0.0:
                batch = dict(batch)
                noise = torch.randn_like(batch["states"]) * state_noise_std
                batch["states"] = batch["states"] + noise * batch["attention_mask"].unsqueeze(-1)
            batch = _augment_model_conditioning_inputs(batch, train_config)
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
                raw_lambdas=batch.get("raw_lambdas"),
                ex_ante_expected_returns=batch.get("ex_ante_expected_returns"),
                ex_ante_idiosyncratic_variance=batch.get("ex_ante_idiosyncratic_variance"),
                ex_ante_factor_beta=batch.get("ex_ante_factor_beta"),
                ex_ante_factor_variance=batch.get("ex_ante_factor_variance"),
            )
            control_due = batch_index % control_interval == 0
            control = (
                lambda_control_components(model, batch, train_config, normalizer, use_lambda)
                if control_due
                else _empty_lambda_control(batch["states"])
            )
            if control_or_pair_enabled and use_lambda and control_due:
                control_scale = float(control_interval) if scale_sparse_control else 1.0
                scaled_control_loss = control["lambda_control_loss"] * control_scale
                components["loss"] = components["loss"] + scaled_control_loss
                control["lambda_control_loss"] = scaled_control_loss
            components.update(control)
            components["loss"].backward()
            if training_observer is not None:
                training_observer(
                    "before_step", model=model, optimizer=optimizer, epoch=epoch,
                    updates=optimizer_updates + len(train_rows) + 1,
                )
            grad_norm = nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=float(train_config.get("grad_clip_norm", 1.0)),
            )
            if not bool(torch.isfinite(grad_norm).item()):
                raise FloatingPointError(
                    f"Non-finite gradient norm at epoch {epoch}. "
                    "The last valid checkpoint remains available for diagnosis/resume."
                )
            components["gradient_norm"] = grad_norm.detach()
            optimizer.step()
            if training_observer is not None:
                training_observer(
                    "after_step", model=model, optimizer=optimizer, epoch=epoch,
                    updates=optimizer_updates + len(train_rows) + 1,
                )
            train_rows.append({key: float(value.item()) for key, value in components.items()})

        if not train_rows:
            raise ValueError("No training batches were processed. Check the dataloader and max_train_batches.")
        train_metrics = {key: float(np.mean([row[key] for row in train_rows])) for key in train_rows[0]}
        optimizer_updates += len(train_rows)
        train_selection = _selection_score(train_metrics, train_config)
        validation_due = epoch % validation_interval == 0 or epoch == final_epoch
        if validation_due:
            val_metrics = evaluate_loss(
                model,
                val_loader,
                train_config,
                device,
                use_lambda,
                normalizer=normalizer,
                max_batches=validation_max_batches,
            )
            val_selection = _selection_score(val_metrics, train_config)
        else:
            val_metrics = {}
            val_selection = np.nan
        row = {
            "epoch": epoch,
            "optimizer_updates": optimizer_updates,
            "train_loss": train_metrics["loss"],
            "val_loss": val_metrics.get("loss", np.nan),
            "train_scheduled_loss": train_metrics["loss"],
            "train_fixed_loss": np.nan,
            "val_fixed_loss": val_metrics.get("loss", np.nan),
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
                probe_metrics = test_evaluator(model, epoch)
                row.update({f"test_{key}": value for key, value in probe_metrics.items()})
                stop_rules = test_config.get("stop_when", {})
                if stop_rules:
                    rule_results = []
                    for metric_name, bounds in stop_rules.items():
                        metric_value = float(probe_metrics.get(metric_name, np.nan))
                        passed = np.isfinite(metric_value)
                        if isinstance(bounds, dict):
                            if "min" in bounds:
                                passed = passed and metric_value >= float(bounds["min"])
                            if "max" in bounds:
                                passed = passed and metric_value <= float(bounds["max"])
                        else:
                            passed = passed and metric_value <= float(bounds)
                        rule_results.append(bool(passed))
                    consecutive_probe_successes = consecutive_probe_successes + 1 if all(rule_results) else 0
                    required = max(1, int(test_config.get("stop_required_consecutive", 1)))
                    probe_stop_triggered = (
                        epoch >= int(test_config.get("stop_min_epochs", 1))
                        and consecutive_probe_successes >= required
                    )
                    row["probe_gate_passed"] = float(all(rule_results))
        history.append(row)
        if progress_every > 0 and (epoch == 1 or epoch % progress_every == 0 or epoch == final_epoch):
            val_text = "n/a" if not validation_due else f"{row['val_loss']:.6f}"
            selection_text = "n/a" if not validation_due else f"{row['val_selection_score']:.6f}"
            print(
                f"epoch {epoch} | updates={optimizer_updates} | train={row['train_loss']:.6f} | "
                f"val={val_text} | selection={selection_text}"
            )

        if validation_due:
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

        if probe_stop_triggered and bool(test_config.get("checkpoint_current_on_stop", True)):
            best_state = deepcopy(model.state_dict())
            row["early_stopped"] = 1.0
            row["early_stop_reason"] = "predeclared_validation_probe_gate"

        if epoch % checkpoint_every == 0 or epoch == final_epoch:
            save_training_checkpoint(epoch)

        if probe_stop_triggered:
            save_training_checkpoint(epoch)
            break

        if validation_due and early_enabled and epoch >= min_epochs and bad_epochs >= patience:
            history[-1]["early_stopped"] = 1.0
            history[-1]["best_selection_score"] = best_val
            break
        increase_patience = early_config.get("increase_patience")
        if (
            validation_due
            and early_enabled
            and increase_patience is not None
            and epoch >= min_epochs
            and consecutive_increases >= int(increase_patience)
        ):
            history[-1]["early_stopped"] = 1.0
            history[-1]["early_stop_reason"] = "consecutive_validation_increases"
            history[-1]["best_selection_score"] = best_val
            break

    model.load_state_dict(best_state)
    completed_epoch = int(history[-1]["epoch"]) if history else 0
    save_training_checkpoint(completed_epoch, completed=True)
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

    states = np.nan_to_num(
        (states - normalizer.state_mean) / normalizer.state_std,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
    rtg = np.nan_to_num(
        (rtg - normalizer.rtg_mean) / normalizer.rtg_std,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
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
        raw_lambdas = np.full((seq_len, 1), float(lambda_value), dtype=np.float32)
        lambdas = np.nan_to_num(
            (transform_lambda_values(raw_lambdas) - normalizer.lambda_mean) / normalizer.lambda_std,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )
        tensors["lambdas"] = lambdas.astype(np.float32)
        tensors["raw_lambdas"] = raw_lambdas
    return {key: torch.tensor(value, device=device).unsqueeze(0) for key, value in tensors.items()}


def _backtest_target_rtg(config: dict[str, Any], lambda_value: float | None) -> float:
    target_rtg_mode = str(config["backtest"].get("target_rtg_mode", "wealth_multiple")).lower()
    if target_rtg_mode in {"zero", "constant_zero", "none"}:
        return 0.0
    wealth_multiple = float(config["backtest"].get("target_wealth_multiple", 1.3))
    lambda_targets = config["backtest"].get("target_wealth_multiple_by_lambda", {})
    if lambda_value is not None and lambda_targets:
        parsed_targets = {float(key): float(value) for key, value in lambda_targets.items()}
        nearest = min(
            parsed_targets,
            key=lambda candidate: abs(math.log(candidate) - math.log(float(lambda_value))),
        )
        wealth_multiple = parsed_targets[nearest]
    return wealth_multiple - 1.0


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
    target_rtg = _backtest_target_rtg(config, lambda_value)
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
            model_kwargs = {
                "states": context["states"],
                "prev_actions": context["prev_actions"],
                "returns_to_go": context["returns_to_go"],
                "timesteps": context["timesteps"],
                "attention_mask": context["attention_mask"],
                "action_mask": context["action_mask"],
                "lambdas": context["lambdas"],
            }
            if bool(getattr(model, "accepts_raw_lambdas", False)):
                model_kwargs["raw_lambdas"] = context.get("raw_lambdas")
            predicted = model(**model_kwargs)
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


@torch.no_grad()
def backtest_masked_lambda_grid(
    model: nn.Module,
    bundle: dict[str, Any],
    normalizer: MaskedNormalizer,
    config: dict[str, Any],
    start_date: str,
    end_date: str,
    device: torch.device,
    lambda_values: list[float],
    family: str = "lambda_dt",
    model_name_prefix: str = "lambda_dt",
) -> list[dict[str, Any]]:
    """Backtest independent lambda policies with one batched model call per date."""
    lambda_values = [float(value) for value in lambda_values]
    if not lambda_values:
        raise ValueError("A lambda-grid backtest requires at least one lambda value.")
    dates = pd.DatetimeIndex(bundle["dates"])
    date_mask = (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    indices = np.flatnonzero(date_mask)
    if len(indices) == 0:
        raise ValueError(f"No backtest dates found between {start_date} and {end_date}.")

    context_length = int(config["model"]["context_length"])
    states_history: list[np.ndarray] = []
    masks_history: list[np.ndarray] = []
    actions_histories: list[list[np.ndarray]] = [[] for _ in lambda_values]
    rtg_histories: list[list[float]] = [[] for _ in lambda_values]
    returns_by_lambda: list[list[float]] = [[] for _ in lambda_values]
    weights_by_lambda: list[list[np.ndarray]] = [[] for _ in lambda_values]
    remaining_rtg = [
        _backtest_target_rtg(config, lambda_value)
        for lambda_value in lambda_values
    ]

    model.eval()
    for idx in indices:
        states_history.append(bundle["states"][idx])
        masks_history.append(bundle["tradable_mask"][idx])
        contexts = []
        for lambda_index, lambda_value in enumerate(lambda_values):
            rtg_histories[lambda_index].append(float(remaining_rtg[lambda_index]))
            contexts.append(
                _prepare_context(
                    states_history=states_history,
                    actions_history=actions_histories[lambda_index],
                    rtg_history=rtg_histories[lambda_index],
                    mask_history=masks_history,
                    normalizer=normalizer,
                    context_length=context_length,
                    device=device,
                    lambda_value=lambda_value,
                )
            )

        batched = {
            key: torch.cat([context[key] for context in contexts], dim=0)
            for key in contexts[0]
        }
        model_kwargs = {
            "states": batched["states"],
            "prev_actions": batched["prev_actions"],
            "returns_to_go": batched["returns_to_go"],
            "timesteps": batched["timesteps"],
            "attention_mask": batched["attention_mask"],
            "action_mask": batched["action_mask"],
            "lambdas": batched["lambdas"],
        }
        if bool(getattr(model, "accepts_raw_lambdas", False)):
            model_kwargs["raw_lambdas"] = batched.get("raw_lambdas")
        predicted = model(**model_kwargs)

        for lambda_index in range(len(lambda_values)):
            action = predicted[lambda_index, -1].detach().cpu().numpy().astype(np.float32)
            reward = float(np.dot(action, bundle["forward_returns"][idx]))
            returns_by_lambda[lambda_index].append(reward)
            weights_by_lambda[lambda_index].append(action)
            actions_histories[lambda_index].append(action.copy())
            remaining_rtg[lambda_index] -= reward

    index = dates[indices]
    return [
        {
            "model_name": f"{model_name_prefix}_{lambda_value}",
            "family": family,
            "lambda_value": lambda_value,
            "daily_returns": pd.Series(
                returns_by_lambda[lambda_index],
                index=index,
                name=f"{model_name_prefix}_{lambda_value}",
            ),
            "weights": pd.DataFrame(
                weights_by_lambda[lambda_index],
                index=index,
                columns=bundle["permnos"],
            ),
        }
        for lambda_index, lambda_value in enumerate(lambda_values)
    ]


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
    for key in [
        "dates",
        "states",
        "returns",
        "forward_returns",
        "prices",
        "tradable_mask",
        "ex_ante_expected_returns",
        "ex_ante_idiosyncratic_variance",
        "ex_ante_factor_beta",
        "ex_ante_factor_variance",
    ]:
        if key not in bundle:
            continue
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


def _training_checkpoint_signature(config: dict[str, Any], model_type: str) -> str:
    payload = {
        "model_type": model_type,
        "seed": int(config["seed"]),
        "data": config["data"],
        "features": config["features"],
        "split": config["split"],
        "model": config["model"],
        "dataset": config["dataset"],
        "train": config["train"],
        "trajectories": config["trajectories"],
        "backtest": config["backtest"],
        "run_name": config["study"].get("run_name"),
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _teacher_action_cache_signature(config: dict[str, Any]) -> str:
    trajectory_config = deepcopy(config["trajectories"])
    label_only_keys = {
        "lambda_label_mode",
        "lambda_label_ablation",
        "lambda_label_ablation_seed",
        "constant_lambda_value",
        "objective_lambda_values",
        "objective_window",
        "objective_risk_measure",
        "objective_cvar_alpha",
        "objective_risk_weights",
        "rtg_resegment_end_dates",
        "rtg_label_ablation",
        "rtg_label_ablation_seed",
        "constant_rtg_value",
        "training_lambda_values",
        "fixed_cash_weight_relabel",
        "teacher_disk_cache_enabled",
        "teacher_disk_cache_dir",
    }
    for key in label_only_keys:
        trajectory_config.pop(key, None)
    payload = {
        "data": config["data"],
        "features": config["features"],
        "train_end_date": config["split"]["train_end_date"],
        "trajectories": trajectory_config,
    }
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _slice_time_aligned_bundle(
    bundle: dict[str, Any],
    start_date: str,
    end_date: str,
) -> dict[str, Any]:
    dates = pd.DatetimeIndex(bundle["dates"])
    selected = np.flatnonzero(
        (dates >= pd.Timestamp(start_date)) & (dates <= pd.Timestamp(end_date))
    )
    if len(selected) == 0:
        raise ValueError(f"No bundle dates found between {start_date} and {end_date}.")
    sliced = {**bundle}
    for key in [
        "dates",
        "states",
        "returns",
        "forward_returns",
        "prices",
        "tradable_mask",
        "ex_ante_expected_returns",
        "ex_ante_idiosyncratic_variance",
        "ex_ante_factor_beta",
        "ex_ante_factor_variance",
    ]:
        if key not in bundle:
            continue
        sliced[key] = dates[selected] if key == "dates" else bundle[key][selected]
    return sliced


def _relabel_cached_trajectories(
    raw_trajectories: list[dict[str, Any]],
    config: dict[str, Any],
    fit_length: int | None = None,
) -> list[dict[str, Any]]:
    trajectories = []
    for raw in raw_trajectories:
        trajectory = dict(raw)
        if config.get("rtg_resegment_end_dates") is not None:
            trajectory["returns_to_go"] = _segmented_returns_to_go(
                np.asarray(trajectory["rewards"], dtype=np.float32),
                pd.DatetimeIndex(trajectory["dates"]),
                config.get("rtg_resegment_end_dates"),
            )
        trajectory["lambdas"] = np.ones_like(trajectory["rewards"], dtype=np.float32)
        trajectory["trajectory_lambda"] = np.nan
        trajectory.pop("lambda_objective", None)
        trajectory.pop("teacher_quality", None)
        trajectories.append(trajectory)

    assign_objective_lambdas(
        trajectories=trajectories,
        lambda_values=list(config.get("objective_lambda_values", [0.1, 0.5, 1.0, 2.0, 5.0, 10.0])),
        mode=str(config.get("lambda_label_mode", "objective")).lower(),
        window=int(config.get("objective_window", 60)),
        risk_measure=str(config.get("objective_risk_measure", "downside")),
        cvar_alpha=float(config.get("objective_cvar_alpha", 0.10)),
        risk_weights=config.get("objective_risk_weights"),
        fit_length=fit_length,
    )
    training_lambda_values = config.get("training_lambda_values")
    if training_lambda_values is not None:
        allowed = np.asarray(
            [float(value) for value in training_lambda_values], dtype=np.float32
        )
        trajectories = [
            trajectory
            for trajectory in trajectories
            if allowed.size
            and np.isclose(
                float(
                    np.asarray(trajectory["lambdas"], dtype=np.float32)
                    .reshape(-1)[0]
                ),
                allowed,
            ).any()
        ]
        if not trajectories:
            raise ValueError(
                "training_lambda_values removed every offline trajectory."
            )

    # Select the teacher-action support before corrupting labels. This keeps
    # sparse-grid causal controls matched on states and target actions; only
    # the conditioning label changes across real/shuffled/reversed controls.
    apply_lambda_label_ablation(
        trajectories=trajectories,
        mode=str(config.get("lambda_label_ablation", "none")),
        seed=int(config.get("lambda_label_ablation_seed", 90210)),
        constant_value=float(config.get("constant_lambda_value", 1.0)),
    )
    return trajectories


def _training_only_fit_length(train_bundle: dict[str, Any], config: dict[str, Any]) -> int | None:
    split_mode = str(config["train"].get("validation_split", "chronological")).lower()
    if split_mode not in {"year_blocked", "blocked_years", "regime_blocked"}:
        return None
    validation_years = sorted(int(year) for year in config["train"].get("validation_years", []))
    if not validation_years:
        return None
    first_validation_step = int(
        np.searchsorted(
            pd.DatetimeIndex(train_bundle["dates"]).year.to_numpy(),
            validation_years[0],
            side="left",
        )
    )
    return max(
        1,
        first_validation_step - int(config["train"].get("validation_embargo_steps", 0)),
    )


def prepare_masked_full_universe_data(config: dict[str, Any]) -> dict[str, Any]:
    cache_key = _teacher_action_cache_signature(config)
    cached = _MASKED_TEACHER_CACHE.get(cache_key)
    if cached is None:
        full_bundle = load_or_build_full_universe_bundle(config)
        full_bundle = append_cash_asset(full_bundle, config["data"].get("cash_asset"))
        full_bundle = attach_ex_ante_factor_estimates(
            full_bundle,
            config["trajectories"].get("ex_ante_estimator"),
        )
        train_bundle = _slice_time_aligned_bundle(
            full_bundle,
            config["data"]["start_date"],
            config["split"]["train_end_date"],
        )
        disk_cache_enabled = bool(
            config["trajectories"].get("teacher_disk_cache_enabled", False)
        )
        disk_cache_dir = Path(
            config["trajectories"].get(
                "teacher_disk_cache_dir", "data/processed/teacher_action_cache"
            )
        )
        disk_cache_path = disk_cache_dir / f"teacher_actions_{cache_key}.pt"
        raw_trajectories = None
        if disk_cache_enabled and disk_cache_path.exists():
            try:
                payload = _load_training_checkpoint(disk_cache_path, torch.device("cpu"))
                if str(payload.get("signature", "")) == cache_key:
                    raw_trajectories = payload.get("raw_trajectories")
                    print(
                        f"Loaded {len(raw_trajectories)} cached teacher trajectories from "
                        f"{disk_cache_path}."
                    )
            except (OSError, RuntimeError, TypeError, ValueError) as error:
                print(f"Ignoring unreadable teacher cache {disk_cache_path}: {error}")

        if raw_trajectories is None:
            generated, train_bundle = generate_masked_trajectories(
                bundle=full_bundle,
                config=config["trajectories"],
                start_date=config["data"]["start_date"],
                end_date=config["split"]["train_end_date"],
            )
            raw_trajectories = []
            for trajectory in generated:
                raw = dict(trajectory)
                raw.pop("lambdas", None)
                raw.pop("trajectory_lambda", None)
                raw.pop("lambda_objective", None)
                raw.pop("teacher_quality", None)
                raw_trajectories.append(raw)
            if disk_cache_enabled:
                ensure_dir(disk_cache_dir)
                _atomic_torch_save(
                    {
                        "format_version": 1,
                        "signature": cache_key,
                        "raw_trajectories": raw_trajectories,
                    },
                    disk_cache_path,
                )
                print(f"Saved teacher trajectories to {disk_cache_path}.")
        _MASKED_TEACHER_CACHE.clear()
        _MASKED_TEACHER_CACHE[cache_key] = {
            "full_bundle": full_bundle,
            "train_bundle": train_bundle,
            "raw_trajectories": raw_trajectories,
        }
        cached = _MASKED_TEACHER_CACHE[cache_key]
        print(f"Cached {len(raw_trajectories)} offline teacher action trajectories for reuse.")
    else:
        print(f"Reusing {len(cached['raw_trajectories'])} cached offline teacher action trajectories.")

    full_bundle = cached["full_bundle"]
    train_bundle = cached["train_bundle"]
    normalizer_fit_length = _training_only_fit_length(train_bundle, config)
    trajectories = _relabel_cached_trajectories(
        cached["raw_trajectories"],
        config["trajectories"],
        fit_length=normalizer_fit_length,
    )
    apply_fixed_cash_trajectory_relabel(
        trajectories,
        train_bundle,
        config["trajectories"].get("fixed_cash_weight_relabel"),
        config["trajectories"].get(
            "rtg_resegment_end_dates",
            config["trajectories"].get("rtg_segment_end_dates"),
        ),
    )
    # Portfolio relabeling changes realized rewards and therefore RTG. Apply
    # RTG controls only after every action/reward transform so the requested
    # intervention cannot be overwritten later in the preparation pipeline.
    apply_rtg_label_ablation(
        trajectories=trajectories,
        mode=str(config["trajectories"].get("rtg_label_ablation", "none")),
        seed=int(config["trajectories"].get("rtg_label_ablation_seed", 90210)),
        constant_value=float(config["trajectories"].get("constant_rtg_value", 0.0)),
    )
    dataset = MaskedTrajectoryDataset(
        states=train_bundle["states"],
        forward_returns=train_bundle["forward_returns"],
        action_masks=train_bundle["tradable_mask"],
        dates=train_bundle["dates"],
        trajectories=trajectories,
        context_length=int(config["model"]["context_length"]),
        sample_stride=int(config["dataset"].get("sample_stride", 8)),
        normalizer_fit_length=normalizer_fit_length,
        ex_ante_expected_returns=train_bundle.get("ex_ante_expected_returns"),
        ex_ante_idiosyncratic_variance=train_bundle.get("ex_ante_idiosyncratic_variance"),
        ex_ante_factor_beta=train_bundle.get("ex_ante_factor_beta"),
        ex_ante_factor_variance=train_bundle.get("ex_ante_factor_variance"),
        paired_lambda_targets=config["train"].get("paired_lambda_supervision"),
    )
    return {
        "full_bundle": full_bundle,
        "trajectories": trajectories,
        "train_bundle": train_bundle,
        "dataset": dataset,
    }


def run_masked_full_universe_experiment(
    config: dict[str, Any],
    experiment_name: str,
    model_type: str,
    prepared_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    set_seed(int(config["seed"]))
    device = resolve_device(str(config["train"].get("device", "auto")))
    prepared = prepared_data or prepare_masked_full_universe_data(config)
    full_bundle = prepared["full_bundle"]
    trajectories = prepared["trajectories"]
    train_bundle = prepared["train_bundle"]
    dataset = prepared["dataset"]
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

        def _test_evaluator(current_model: nn.Module, epoch: int) -> dict[str, float]:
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
                if bool(config["backtest"].get("batch_lambda_grid", False)):
                    eval_results = backtest_masked_lambda_grid(
                        model=current_model,
                        bundle=full_bundle,
                        normalizer=dataset.normalizer,
                        config=config,
                        start_date=eval_start,
                        end_date=eval_end,
                        device=device,
                        lambda_values=eval_lambdas,
                        family="lambda_dt",
                        model_name_prefix=f"lambda_dt_epoch_{epoch}",
                    )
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
                ordered_policy = policy.sort_values("lambda_value")
                out["lambda_return_spearman"] = float(ordered["lambda_value"].corr(ordered["annualized_return"], method="spearman"))
                out["lambda_volatility_spearman"] = float(ordered["lambda_value"].corr(ordered["annualized_volatility"], method="spearman"))
                out["lambda_drawdown_spearman"] = float(ordered["lambda_value"].corr(ordered["max_drawdown"], method="spearman"))
                low_metrics = ordered.iloc[0]
                high_metrics = ordered.iloc[-1]
                low_policy = ordered_policy.iloc[0]
                high_policy = ordered_policy.iloc[-1]
                for column in [
                    "annualized_return",
                    "annualized_volatility",
                    "downside_deviation",
                    "max_drawdown",
                ]:
                    out[f"lambda_endpoint_{column}_delta"] = float(high_metrics[column] - low_metrics[column])
                for column in ["avg_turnover", "avg_effective_assets", "avg_hhi"]:
                    out[f"lambda_endpoint_{column}_delta"] = float(high_policy[column] - low_policy[column])
                ordered_results = sorted(eval_results, key=lambda result: float(result["lambda_value"]))
                low_weights = ordered_results[0]["weights"]
                high_weights = ordered_results[-1]["weights"]
                aligned_low, aligned_high = low_weights.align(high_weights, join="inner", axis=0)
                aligned_low, aligned_high = aligned_low.align(aligned_high, join="inner", axis=1)
                out["lambda_endpoint_action_l1"] = float(
                    np.abs(aligned_low.to_numpy() - aligned_high.to_numpy()).sum(axis=1).mean()
                )
                cash_label = str(full_bundle.get("cash_asset", {}).get("label", "CASH"))
                if cash_label in aligned_low.columns:
                    out["lambda_endpoint_cash_weight_delta"] = float(
                        aligned_high[cash_label].mean() - aligned_low[cash_label].mean()
                    )
                    low_risky = aligned_low.drop(columns=[cash_label])
                    high_risky = aligned_high.drop(columns=[cash_label])
                    low_risky = low_risky.div(
                        low_risky.sum(axis=1).replace(0.0, np.nan), axis=0
                    ).fillna(0.0)
                    high_risky = high_risky.div(
                        high_risky.sum(axis=1).replace(0.0, np.nan), axis=0
                    ).fillna(0.0)
                    out["lambda_endpoint_risky_action_l1"] = float(
                        np.abs(low_risky.to_numpy() - high_risky.to_numpy())
                        .sum(axis=1)
                        .mean()
                    )
            return out

        test_evaluator = _test_evaluator

    effective_train_config = deepcopy(config["train"])
    if bool(config["study"].get("save_checkpoints", False)):
        checkpoint_dir = ensure_dir(
            Path(config["study"].get("output_dir", "data/outputs/lambda_dt_full_universe_masked"))
            / str(config["study"]["run_name"])
            / f"seed_{int(config['seed'])}"
        )
        effective_train_config["checkpoint"] = {
            "enabled": True,
            "resume": bool(config["study"].get("resume_checkpoints", True)),
            "every_epochs": int(config["study"].get("checkpoint_every_epochs", 5)),
            "path": str(checkpoint_dir / "training_checkpoint.pt"),
            "signature": _training_checkpoint_signature(config, model_type),
        }

    model, history = train_masked_model(
        model,
        train_loader,
        val_loader,
        effective_train_config,
        device,
        use_lambda,
        normalizer=dataset.normalizer,
        test_evaluator=test_evaluator,
    )

    evaluation_start = str(config["backtest"].get("evaluation_start_date", config["split"]["test_start_date"]))
    evaluation_end = str(config["backtest"].get("evaluation_end_date", config["data"]["end_date"]))
    results = []
    if model_type == "standard":
        results.append(
            backtest_masked_model(
                model=model,
                bundle=full_bundle,
                normalizer=dataset.normalizer,
                config=config,
                start_date=evaluation_start,
                end_date=evaluation_end,
                device=device,
                model_name="standard_dt_masked",
                family="standard_dt",
                lambda_value=None,
            )
        )
    else:
        if bool(config["backtest"].get("batch_lambda_grid", False)):
            results.extend(
                backtest_masked_lambda_grid(
                    model=model,
                    bundle=full_bundle,
                    normalizer=dataset.normalizer,
                    config=config,
                    start_date=evaluation_start,
                    end_date=evaluation_end,
                    device=device,
                    lambda_values=[float(value) for value in config["backtest"]["lambda_values"]],
                    family="lambda_dt",
                    model_name_prefix="lambda_dt",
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
                        start_date=evaluation_start,
                        end_date=evaluation_end,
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
                start_date=evaluation_start,
                end_date=evaluation_end,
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


def _compact_trajectory_label_rows(trajectories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for trajectory in trajectories:
        lambdas = np.asarray(trajectory.get("lambdas", []), dtype=np.float32)
        quality = np.asarray(trajectory.get("teacher_quality", []), dtype=np.float32)
        if lambdas.size == 0:
            continue
        rows.append(
            {
                "trajectory_id": trajectory.get("id"),
                "strategy_name": trajectory.get("strategy_name"),
                "variant": str(trajectory.get("variant")),
                "trajectory_lambda": trajectory.get("trajectory_lambda"),
                "lambda_min": float(np.nanmin(lambdas)),
                "lambda_median": float(np.nanmedian(lambdas)),
                "lambda_max": float(np.nanmax(lambdas)),
                "lambda_unique_count": int(len(np.unique(lambdas))),
                "lambda_objective": trajectory.get("lambda_objective"),
                "teacher_quality_median": float(np.nanmedian(quality)) if quality.size else np.nan,
            }
        )
    return rows


def _compact_teacher_behavior_rows(trajectories: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows = []
    for trajectory in trajectories:
        labels = np.asarray(trajectory.get("lambdas", []), dtype=np.float32)
        quality = np.asarray(trajectory.get("teacher_quality", []), dtype=np.float32)
        rewards = np.asarray(trajectory.get("rewards", []), dtype=np.float32)
        actions = np.asarray(trajectory.get("actions", []), dtype=np.float32)
        if labels.size == 0 or rewards.size == 0 or actions.size == 0:
            continue
        concentration = np.square(actions).sum(axis=1)
        turnover = np.concatenate([[0.0], 0.5 * np.abs(np.diff(actions, axis=0)).sum(axis=1)])
        for lambda_value in np.unique(labels):
            selected = np.isclose(labels, lambda_value)
            selected_rewards = rewards[selected]
            rows.append(
                {
                    "trajectory_id": trajectory.get("id"),
                    "strategy_name": trajectory.get("strategy_name"),
                    "lambda_value": float(lambda_value),
                    "observations": int(selected.sum()),
                    "annualized_teacher_return": float(selected_rewards.mean() * 252.0),
                    "teacher_downside_deviation": float(
                        np.sqrt(np.mean(np.square(np.minimum(selected_rewards, 0.0)))) * np.sqrt(252.0)
                    ),
                    "teacher_concentration": float(concentration[selected].mean()),
                    "teacher_turnover": float(turnover[selected].mean()),
                    "teacher_quality": float(quality[selected].mean()) if quality.size else np.nan,
                }
            )
    return rows


def compact_masked_run_in_place(run: dict[str, Any]) -> dict[str, Any]:
    """Keep evaluation evidence while releasing dense post-training objects."""
    if "training_summary" not in run:
        configured_batches = run.get("config", {}).get("train", {}).get("max_train_batches")
        batches_per_epoch = len(run["train_loader"])
        if configured_batches not in {None, "none", "None"}:
            batches_per_epoch = min(batches_per_epoch, max(1, int(configured_batches)))
        run["training_summary"] = {
            "train_windows": len(run["train_loader"].dataset),
            "val_windows": len(run["val_loader"].dataset),
            "train_windows_total": int(
                getattr(run["train_loader"], "total_split_windows", len(run["train_loader"].dataset))
            ),
            "val_windows_total": int(
                getattr(run["val_loader"], "total_split_windows", len(run["val_loader"].dataset))
            ),
            "batches_per_epoch": batches_per_epoch,
            "assets": int(run["dataset"].action_dim),
            "state_dim": int(run["dataset"].state_dim),
            "trajectories": len(run["trajectories"]),
        }
    if "trajectory_label_diagnostics" not in run:
        run["trajectory_label_diagnostics"] = _compact_trajectory_label_rows(run["trajectories"])
    if "teacher_label_behavior" not in run:
        run["teacher_label_behavior"] = _compact_teacher_behavior_rows(run["trajectories"])

    for key in [
        "bundle",
        "train_bundle",
        "trajectories",
        "dataset",
        "train_loader",
        "val_loader",
        "model",
    ]:
        run.pop(key, None)
    gc.collect()
    return run


def compact_masked_study_in_place(
    study: dict[str, Any],
    shared_bundle: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compact every seed while retaining one shared market bundle for diagnostics."""
    if shared_bundle is None:
        shared_bundle = study.get("bundle")
    if shared_bundle is None:
        for run in study["seed_runs"].values():
            if "bundle" in run:
                shared_bundle = run["bundle"]
                break
    if shared_bundle is None:
        raise ValueError("A full-universe bundle is required before compacting a study.")

    study["bundle"] = shared_bundle
    for run in study["seed_runs"].values():
        compact_masked_run_in_place(run)
    gc.collect()
    return study


def run_masked_full_universe_study(config: dict[str, Any], experiment_name: str, model_type: str) -> dict[str, Any]:
    study_config = config["study"]
    seed_runs = {}
    all_metrics = []
    all_policy = []
    all_yearly = []
    canonical_bundle = None
    retain_training_artifacts = bool(study_config.get("retain_training_artifacts", True))
    output_dir = None
    if study_config.get("save_outputs", True):
        output_dir = ensure_dir(
            Path(study_config.get("output_dir", "data/outputs/lambda_dt_full_universe_masked"))
            / study_config["run_name"]
        )
        strategy_variant_catalog_summary(config["trajectories"]).to_csv(
            output_dir / "teacher_catalog.csv",
            index=False,
        )
        with (output_dir / "config.json").open("w", encoding="utf-8") as handle:
            json.dump(config, handle, indent=2)
    prepared_data = prepare_masked_full_universe_data(config)
    if output_dir is not None:
        pd.DataFrame(_compact_trajectory_label_rows(prepared_data["trajectories"])).to_csv(
            output_dir / "trajectory_label_summary.csv",
            index=False,
        )
        pd.DataFrame(_compact_teacher_behavior_rows(prepared_data["trajectories"])).to_csv(
            output_dir / "teacher_label_behavior.csv",
            index=False,
        )
    for seed in study_config["seeds"]:
        run = run_masked_full_universe_experiment(
            _config_for_seed(config, int(seed)),
            experiment_name,
            model_type,
            prepared_data=prepared_data,
        )
        if canonical_bundle is None:
            canonical_bundle = run["bundle"]
        metrics = run["metrics"].copy()
        metrics.insert(0, "seed", int(seed))
        policy = run["policy_diagnostics"].copy()
        policy.insert(0, "seed", int(seed))
        yearly = run["yearly_metrics"].copy()
        yearly.insert(0, "seed", int(seed))
        all_metrics.append(metrics)
        all_policy.append(policy)
        all_yearly.append(yearly)
        if not retain_training_artifacts:
            compact_masked_run_in_place(run)
        seed_runs[int(seed)] = run

    all_metrics_frame = pd.concat(all_metrics, ignore_index=True)
    all_policy_frame = pd.concat(all_policy, ignore_index=True)
    all_yearly_frame = pd.concat(all_yearly, ignore_index=True)
    summary_metrics = aggregate_table(all_metrics_frame)
    summary_policy = aggregate_table(all_policy_frame)
    monotonicity = lambda_monotonicity(summary_metrics, summary_policy)

    if output_dir is not None:
        all_metrics_frame.to_csv(output_dir / "all_metrics.csv", index=False)
        summary_metrics.to_csv(output_dir / "summary_metrics.csv", index=False)
        all_policy_frame.to_csv(output_dir / "all_policy_diagnostics.csv", index=False)
        summary_policy.to_csv(output_dir / "summary_policy_diagnostics.csv", index=False)
        all_yearly_frame.to_csv(output_dir / "yearly_metrics.csv", index=False)
        monotonicity.to_csv(output_dir / "lambda_monotonicity.csv", index=False)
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
        "bundle": canonical_bundle,
    }


def full_universe_history_summary(study: dict[str, Any]) -> pd.DataFrame:
    rows = []
    for seed, run in study["seed_runs"].items():
        history = pd.DataFrame(run["history"])
        selection_column = "val_selection_score" if "val_selection_score" in history.columns else "val_loss"
        best = history.loc[history[selection_column].idxmin()]
        fixed_history = history.dropna(subset=["train_fixed_loss"]) if "train_fixed_loss" in history.columns else pd.DataFrame()
        best_fixed = fixed_history.loc[fixed_history["train_fixed_loss"].idxmin()] if not fixed_history.empty else None
        compact_summary = run.get("training_summary")
        configured_batches = study.get("config", {}).get("train", {}).get("max_train_batches")
        uncapped_batches = None if compact_summary is not None else len(run["train_loader"])
        effective_batches = uncapped_batches
        if effective_batches is not None and configured_batches not in {None, "none", "None"}:
            effective_batches = min(effective_batches, max(1, int(configured_batches)))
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
                "train_windows": compact_summary["train_windows"]
                if compact_summary is not None
                else len(run["train_loader"].dataset),
                "train_windows_total": compact_summary.get("train_windows_total", compact_summary["train_windows"])
                if compact_summary is not None
                else int(getattr(run["train_loader"], "total_split_windows", len(run["train_loader"].dataset))),
                "val_windows": compact_summary["val_windows"]
                if compact_summary is not None
                else len(run["val_loader"].dataset),
                "val_windows_total": compact_summary.get("val_windows_total", compact_summary["val_windows"])
                if compact_summary is not None
                else int(getattr(run["val_loader"], "total_split_windows", len(run["val_loader"].dataset))),
                "batches_per_epoch": compact_summary["batches_per_epoch"]
                if compact_summary is not None
                else effective_batches,
                "assets": compact_summary["assets"]
                if compact_summary is not None
                else run["dataset"].action_dim,
                "state_dim": compact_summary["state_dim"]
                if compact_summary is not None
                else run["dataset"].state_dim,
                "trajectories": compact_summary["trajectories"]
                if compact_summary is not None
                else len(run["trajectories"]),
            }
        )
    return pd.DataFrame(rows)


def plot_full_universe_lambda_frontier(studies: dict[str, dict[str, Any]]) -> None:
    figure, axes = plt.subplots(1, 4, figsize=(22, 4))

    def plot_metric(axis: Any, frame: pd.DataFrame, mean_column: str, label: str) -> None:
        line = axis.plot(frame["lambda_value"], frame[mean_column], marker="o", label=label)[0]
        std_column = mean_column.removesuffix("_mean") + "_std"
        if std_column in frame.columns:
            mean = frame[mean_column].to_numpy(dtype=float)
            std = frame[std_column].fillna(0.0).to_numpy(dtype=float)
            axis.fill_between(
                frame["lambda_value"].to_numpy(dtype=float),
                mean - std,
                mean + std,
                color=line.get_color(),
                alpha=0.12,
                linewidth=0.0,
            )

    for name, study in studies.items():
        summary = study["summary_metrics"]
        lambdas = summary[summary["family"] == "lambda_dt"].sort_values("lambda_value")
        if lambdas.empty:
            continue
        plot_metric(axes[0], lambdas, "annualized_return_mean", name)
        plot_metric(axes[1], lambdas, "annualized_volatility_mean", name)
        plot_metric(axes[2], lambdas, "max_drawdown_mean", name)
        policy = study["summary_policy_diagnostics"]
        lambda_policy = policy[policy["family"] == "lambda_dt"].sort_values("lambda_value")
        if not lambda_policy.empty:
            plot_metric(axes[3], lambda_policy, "avg_effective_assets_mean", name)
    axes[0].set_title("Return vs lambda")
    axes[1].set_title("Volatility vs lambda")
    axes[2].set_title("Max Drawdown vs lambda")
    axes[3].set_title("Effective Assets vs lambda")
    for axis in axes:
        axis.set_xlabel("lambda")
        axis.set_xscale("log")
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
        if "trajectory_label_diagnostics" in run:
            rows.extend(
                {
                    "seed": int(seed),
                    **trajectory,
                }
                for trajectory in run["trajectory_label_diagnostics"]
            )
            continue
        for trajectory in run["trajectories"]:
            lambdas = np.asarray(trajectory.get("lambdas", []), dtype=np.float32)
            quality = np.asarray(trajectory.get("teacher_quality", []), dtype=np.float32)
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
                    "teacher_quality_median": float(np.nanmedian(quality)) if quality.size else np.nan,
                }
            )
    return pd.DataFrame(rows)

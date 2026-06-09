from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from utils import ensure_dir


def _suffix_columns(frame: pd.DataFrame, suffix: str) -> pd.DataFrame:
    renamed = frame.copy()
    renamed.columns = [f"{column}_{suffix}" for column in frame.columns]
    return renamed


def build_feature_bundle(
    prices: pd.DataFrame,
    config: dict[str, Any],
    processed_dir: str | Path | None = None,
) -> dict[str, pd.DataFrame]:
    prices = prices.sort_index().ffill().dropna()
    trailing_returns = prices.pct_change()
    forward_returns = prices.pct_change().shift(-1)

    feature_blocks: list[pd.DataFrame] = []
    for lag in config["return_lags"]:
        feature_blocks.append(_suffix_columns(prices.pct_change(lag), f"ret_{lag}d"))

    vol_window = int(config["volatility_window"])
    feature_blocks.append(_suffix_columns(trailing_returns.rolling(vol_window).std(), f"vol_{vol_window}d"))

    for window in config["moving_average_windows"]:
        moving_average = prices.rolling(window).mean()
        feature_blocks.append(_suffix_columns((prices / moving_average) - 1.0, f"ma_gap_{window}d"))

    states = pd.concat(feature_blocks, axis=1).dropna()
    valid_index = states.index.intersection(forward_returns.dropna().index)
    bundle = {
        "prices": prices.loc[valid_index],
        "states": states.loc[valid_index],
        "forward_returns": forward_returns.loc[valid_index],
        "trailing_returns": trailing_returns.loc[valid_index],
    }

    if processed_dir is not None:
        processed_path = ensure_dir(processed_dir)
        bundle["states"].to_csv(processed_path / "states.csv")
        bundle["forward_returns"].to_csv(processed_path / "forward_returns.csv")
        bundle["trailing_returns"].to_csv(processed_path / "trailing_returns.csv")

    return bundle

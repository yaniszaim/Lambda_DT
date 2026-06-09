from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from utils import ensure_dir


def _extract_close_frame(downloaded: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    if downloaded.empty:
        raise ValueError("Downloaded price frame is empty.")

    if isinstance(downloaded.columns, pd.MultiIndex):
        if "Close" in downloaded.columns.get_level_values(0):
            close = downloaded["Close"]
        else:
            close = downloaded.xs("Adj Close", axis=1, level=0)
    else:
        if "Close" in downloaded.columns:
            close = downloaded[["Close"]].rename(columns={"Close": tickers[0]})
        else:
            close = downloaded.to_frame(name=tickers[0])

    close = close.rename_axis(index="date").sort_index()
    close = close.ffill().dropna(how="all")
    missing = [ticker for ticker in tickers if ticker not in close.columns]
    if missing:
        raise ValueError(f"Missing tickers after download: {missing}")
    return close[tickers]


def generate_synthetic_prices(
    tickers: list[str],
    start_date: str,
    end_date: str,
    seed: int,
) -> pd.DataFrame:
    dates = pd.bdate_range(start=start_date, end=end_date)
    rng = np.random.default_rng(seed)

    annual_drifts = np.array([0.09, 0.11, 0.08, 0.04, 0.05], dtype=float)[: len(tickers)]
    annual_vols = np.array([0.18, 0.24, 0.22, 0.12, 0.16], dtype=float)[: len(tickers)]
    correlation = np.array(
        [
            [1.0, 0.8, 0.75, -0.2, 0.15],
            [0.8, 1.0, 0.72, -0.25, 0.10],
            [0.75, 0.72, 1.0, -0.15, 0.05],
            [-0.2, -0.25, -0.15, 1.0, 0.10],
            [0.15, 0.10, 0.05, 0.10, 1.0],
        ],
        dtype=float,
    )[: len(tickers), : len(tickers)]

    daily_drift = annual_drifts / 252.0
    daily_vol = annual_vols / np.sqrt(252.0)
    covariance = np.outer(daily_vol, daily_vol) * correlation
    innovations = rng.multivariate_normal(mean=daily_drift, cov=covariance, size=len(dates))
    prices = 100.0 * np.exp(np.cumsum(innovations, axis=0))

    frame = pd.DataFrame(prices, index=dates, columns=tickers)
    frame.index.name = "date"
    return frame


def prepare_price_data(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    tickers = config["tickers"]
    destination = Path(config["raw_prices_path"])
    ensure_dir(destination.parent)

    if destination.exists() and not config.get("refresh", False):
        prices = pd.read_csv(destination, index_col="date", parse_dates=True)
        return prices, {"source": "cached", "path": str(destination)}

    source = "yfinance"
    try:
        downloaded = yf.download(
            tickers=tickers,
            start=config["start_date"],
            end=config["end_date"],
            auto_adjust=config.get("auto_adjust", True),
            progress=False,
            threads=False,
        )
        prices = _extract_close_frame(downloaded, tickers)
        if len(prices) < 252:
            raise ValueError("Insufficient observations returned by Yahoo Finance.")
    except Exception:
        if not config.get("fallback_to_synthetic", True):
            raise
        prices = generate_synthetic_prices(
            tickers=tickers,
            start_date=config["start_date"],
            end_date=config["end_date"],
            seed=int(config.get("synthetic_seed", 0)),
        )
        source = "synthetic"

    prices.to_csv(destination)
    return prices, {"source": source, "path": str(destination)}

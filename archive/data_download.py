from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from utils import ensure_dir

SP500_WIKIPEDIA_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"


def _synthetic_sp500_tickers(max_assets: int) -> list[str]:
    return [f"SP500_{index:03d}" for index in range(1, max_assets + 1)]


def _to_yahoo_ticker(ticker: str) -> str:
    return ticker.strip().replace(".", "-")


def load_sp500_tickers(config: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    cache_path = Path(config.get("universe_cache_path", "data/raw/sp500_tickers.csv"))
    max_assets = int(config.get("max_assets", 500))
    ensure_dir(cache_path.parent)

    if cache_path.exists() and not config.get("refresh_universe", False):
        tickers = pd.read_csv(cache_path)["ticker"].dropna().astype(str).tolist()
        return tickers[:max_assets], {"universe": "sp500", "universe_source": "cache", "path": str(cache_path)}

    tables = pd.read_html(SP500_WIKIPEDIA_URL)
    constituents = tables[0]
    if "Symbol" not in constituents.columns:
        raise ValueError("Could not find the Symbol column in the S&P 500 constituents table.")

    tickers = [_to_yahoo_ticker(symbol) for symbol in constituents["Symbol"].dropna().astype(str)]
    tickers = list(dict.fromkeys(tickers))[:max_assets]
    pd.DataFrame({"ticker": tickers}).to_csv(cache_path, index=False)
    return tickers, {"universe": "sp500", "universe_source": "wikipedia", "path": str(cache_path)}


def resolve_tickers(config: dict[str, Any]) -> tuple[list[str], dict[str, Any]]:
    universe = str(config.get("universe", "custom")).lower()
    max_assets = int(config.get("max_assets", 500))

    if universe == "sp500":
        try:
            return load_sp500_tickers(config)
        except Exception as error:
            if not config.get("fallback_to_synthetic", True):
                raise
            tickers = _synthetic_sp500_tickers(max_assets)
            return tickers, {
                "universe": "sp500",
                "universe_source": "synthetic_names",
                "universe_error": str(error),
            }

    tickers = [_to_yahoo_ticker(ticker) for ticker in config.get("tickers", [])]
    if not tickers:
        raise ValueError("No tickers configured. Set data.tickers or data.universe='sp500'.")
    return tickers[:max_assets], {"universe": "custom", "universe_source": "config"}


def _extract_close_frame(downloaded: pd.DataFrame, tickers: list[str], allow_missing: bool = False) -> pd.DataFrame:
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
    if missing and not allow_missing:
        raise ValueError(f"Missing tickers after download: {missing}")
    available = [ticker for ticker in tickers if ticker in close.columns]
    if not available:
        raise ValueError("None of the requested tickers were available after download.")
    return close[available]


def _download_yahoo_prices(tickers: list[str], config: dict[str, Any]) -> pd.DataFrame:
    chunk_size = int(config.get("download_chunk_size", 80))
    frames = []
    for start in range(0, len(tickers), chunk_size):
        chunk = tickers[start : start + chunk_size]
        downloaded = yf.download(
            tickers=chunk,
            start=config["start_date"],
            end=config["end_date"],
            auto_adjust=config.get("auto_adjust", True),
            progress=False,
            threads=False,
        )
        frames.append(_extract_close_frame(downloaded, chunk, allow_missing=True))

    prices = pd.concat(frames, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated()]
    ordered_columns = [ticker for ticker in tickers if ticker in prices.columns]
    return prices[ordered_columns]


def _filter_price_coverage(prices: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    min_coverage = float(config.get("min_coverage", 0.95))
    min_assets = int(config.get("min_assets", 1))
    max_assets = int(config.get("max_assets", prices.shape[1]))

    coverage = prices.notna().mean()
    keep = coverage[coverage >= min_coverage].index.tolist()
    filtered = prices[keep].ffill().bfill().dropna(axis=1, how="any")
    filtered = filtered.iloc[:, :max_assets]

    if filtered.shape[1] < min_assets:
        raise ValueError(
            f"Only {filtered.shape[1]} assets passed the coverage filter; "
            f"minimum required is {min_assets}."
        )
    return filtered


def generate_synthetic_prices(
    tickers: list[str],
    start_date: str,
    end_date: str,
    seed: int,
) -> pd.DataFrame:
    dates = pd.bdate_range(start=start_date, end=end_date)
    rng = np.random.default_rng(seed)

    n_assets = len(tickers)
    n_factors = min(12, max(3, n_assets // 50))
    factor_returns = rng.normal(0.0, 0.009, size=(len(dates), n_factors))
    exposures = rng.normal(0.0, 0.35, size=(n_assets, n_factors))
    idiosyncratic_vol = rng.uniform(0.008, 0.018, size=n_assets)
    idiosyncratic_returns = rng.normal(0.0, idiosyncratic_vol, size=(len(dates), n_assets))
    annual_drifts = rng.uniform(0.03, 0.12, size=n_assets)
    daily_drift = annual_drifts / 252.0
    innovations = daily_drift + factor_returns @ exposures.T + idiosyncratic_returns
    innovations = np.clip(innovations, -0.30, 0.30)
    prices = 100.0 * np.exp(np.cumsum(innovations, axis=0))

    frame = pd.DataFrame(prices, index=dates, columns=tickers)
    frame.index.name = "date"
    return frame


def prepare_price_data(config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    destination = Path(config["raw_prices_path"])
    ensure_dir(destination.parent)

    if destination.exists() and not config.get("refresh", False):
        prices = pd.read_csv(destination, index_col="date", parse_dates=True)
        return prices, {
            "source": "cached",
            "path": str(destination),
            "n_assets": int(prices.shape[1]),
            "universe": str(config.get("universe", "cached")),
            "universe_source": "cached_file",
        }

    tickers, universe_meta = resolve_tickers(config)
    source = "yfinance"
    if universe_meta.get("universe_source") == "synthetic_names":
        source = "synthetic"
        prices = generate_synthetic_prices(
            tickers=tickers,
            start_date=config["start_date"],
            end_date=config["end_date"],
            seed=int(config.get("synthetic_seed", 0)),
        )
    else:
        try:
            prices = _download_yahoo_prices(tickers, config)
            prices = _filter_price_coverage(prices, config)
            if len(prices) < 252:
                raise ValueError("Insufficient observations returned by Yahoo Finance.")
        except Exception:
            if not config.get("fallback_to_synthetic", True):
                raise
            tickers = tickers[: int(config.get("max_assets", len(tickers)))]
            prices = generate_synthetic_prices(
                tickers=tickers,
                start_date=config["start_date"],
                end_date=config["end_date"],
                seed=int(config.get("synthetic_seed", 0)),
            )
            source = "synthetic"

    prices.to_csv(destination)
    return prices, {
        "source": source,
        "path": str(destination),
        "n_assets": int(prices.shape[1]),
        **universe_meta,
    }

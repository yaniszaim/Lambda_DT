from __future__ import annotations

import os
import tempfile
from pathlib import Path

plot_cache_dir = Path(tempfile.gettempdir()) / "dt_research_mplconfig"
plot_cache_dir.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(plot_cache_dir.resolve()))

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from utils import ensure_dir


def plot_risk_return_frontier(metrics: pd.DataFrame, destination: str | Path | None = None) -> plt.Figure:
    sns.set_theme(style="whitegrid")

    figure, axis = plt.subplots(figsize=(9, 6))
    frontier = metrics[metrics["family"] == "lambda_dt"].sort_values("lambda_value")
    baselines = metrics[metrics["family"] != "lambda_dt"]

    if not baselines.empty:
        axis.scatter(
            baselines["annualized_volatility"],
            baselines["annualized_return"],
            color="#6b7280",
            s=60,
            label="Benchmarks / baseline DT",
            alpha=0.85,
        )
        for _, row in baselines.iterrows():
            axis.annotate(
                row["model_name"],
                (row["annualized_volatility"], row["annualized_return"]),
                xytext=(6, 6),
                textcoords="offset points",
                fontsize=9,
            )

    if not frontier.empty:
        axis.plot(
            frontier["annualized_volatility"],
            frontier["annualized_return"],
            color="#0f766e",
            linewidth=2.0,
            alpha=0.75,
        )
        scatter = axis.scatter(
            frontier["annualized_volatility"],
            frontier["annualized_return"],
            c=frontier["lambda_value"],
            cmap="viridis",
            s=110,
            edgecolor="black",
            linewidth=0.5,
            label="λ-conditioned DT",
        )
        for _, row in frontier.iterrows():
            axis.annotate(
                f"λ={row['lambda_value']:.1f}",
                (row["annualized_volatility"], row["annualized_return"]),
                xytext=(6, -12),
                textcoords="offset points",
                fontsize=9,
            )
        colorbar = figure.colorbar(scatter, ax=axis)
        colorbar.set_label("λ value")

    axis.set_title("Risk-Return Frontier for λ-Conditioned Decision Transformer")
    axis.set_xlabel("Annualized Volatility")
    axis.set_ylabel("Annualized Return")
    axis.legend(loc="best")
    figure.tight_layout()
    if destination is not None:
        destination = Path(destination)
        ensure_dir(destination.parent)
        figure.savefig(destination, dpi=200)
    return figure


def plot_cumulative_returns(results: list[dict[str, object]], destination: str | Path | None = None) -> plt.Figure:
    sns.set_theme(style="whitegrid")

    if not results:
        raise ValueError("No backtest results were provided for the cumulative-return plot.")

    figure, axis = plt.subplots(figsize=(10, 6))
    label_counts: dict[str, int] = {}
    plotted = 0
    for result in results:
        if "daily_returns" not in result:
            continue

        base_label = str(result.get("model_name", f"series_{plotted + 1}"))
        label_counts[base_label] = label_counts.get(base_label, 0) + 1
        label = base_label if label_counts[base_label] == 1 else f"{base_label}_{label_counts[base_label]}"

        returns = pd.Series(result["daily_returns"])
        returns = pd.to_numeric(returns, errors="coerce").dropna()
        if returns.empty:
            continue

        wealth = (1.0 + returns).cumprod()
        axis.plot(wealth.index, wealth.values, label=label, linewidth=1.8)
        plotted += 1

    if plotted == 0:
        raise ValueError("Backtest results did not contain any numeric daily return series to plot.")

    axis.set_title("Backtest Cumulative Wealth")
    axis.set_xlabel("Date")
    axis.set_ylabel("Growth of $1")
    axis.legend(loc="best", ncol=2)
    figure.tight_layout()
    if destination is not None:
        destination = Path(destination)
        ensure_dir(destination.parent)
        figure.savefig(destination, dpi=200)
    return figure

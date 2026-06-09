from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from utils import annualization_factor


def max_drawdown(returns: pd.Series) -> float:
    wealth = (1.0 + returns).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return float(drawdown.min())


def compute_performance_metrics(returns: pd.Series) -> dict[str, float]:
    returns = returns.dropna()
    periods = len(returns)
    annualizer = annualization_factor()
    if periods == 0:
        return {
            "total_return": 0.0,
            "annualized_return": 0.0,
            "annualized_volatility": 0.0,
            "downside_deviation": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
        }

    wealth = (1.0 + returns).cumprod()
    total_return = float(wealth.iloc[-1] - 1.0)
    annualized_return = float((1.0 + total_return) ** (annualizer / periods) - 1.0)
    annualized_volatility = float(returns.std(ddof=0) * np.sqrt(annualizer))
    downside = np.minimum(returns.to_numpy(), 0.0)
    downside_deviation = float(np.sqrt(np.mean(np.square(downside))) * np.sqrt(annualizer))
    sharpe = annualized_return / annualized_volatility if annualized_volatility > 1e-8 else 0.0
    sortino = annualized_return / downside_deviation if downside_deviation > 1e-8 else 0.0

    return {
        "total_return": total_return,
        "annualized_return": annualized_return,
        "annualized_volatility": annualized_volatility,
        "downside_deviation": downside_deviation,
        "sharpe": float(sharpe),
        "sortino": float(sortino),
        "max_drawdown": max_drawdown(returns),
    }


def results_to_metrics_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for result in results:
        metrics = compute_performance_metrics(result["daily_returns"])
        rows.append(
            {
                "model_name": result["model_name"],
                "family": result["family"],
                "lambda_value": result["lambda_value"],
                **metrics,
            }
        )
    return pd.DataFrame(rows).sort_values(["family", "lambda_value", "model_name"], na_position="last")

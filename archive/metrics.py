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


def compute_policy_diagnostics(weights: pd.DataFrame) -> dict[str, float]:
    weights = weights.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if weights.empty:
        return {
            "avg_max_weight": 0.0,
            "p95_max_weight": 0.0,
            "avg_top5_mass": 0.0,
            "avg_top10_mass": 0.0,
            "avg_top25_mass": 0.0,
            "avg_top50_mass": 0.0,
            "avg_hhi": 0.0,
            "avg_effective_assets": 0.0,
            "avg_weight_entropy": 0.0,
            "avg_turnover": 0.0,
            "avg_l1_distance_to_equal_weight": 0.0,
            "avg_l2_distance_to_equal_weight": 0.0,
        }

    values = weights.to_numpy(dtype=float)
    n_assets = values.shape[1]
    sorted_values = np.sort(values, axis=1)[:, ::-1]
    max_weight = sorted_values[:, 0]

    def top_mass(k: int) -> float:
        return float(sorted_values[:, : min(k, n_assets)].sum(axis=1).mean())

    hhi = np.square(values).sum(axis=1)
    effective_assets = 1.0 / np.clip(hhi, 1e-12, None)
    positive = np.clip(values, 1e-12, None)
    entropy = -(positive * np.log(positive)).sum(axis=1) / max(np.log(n_assets), 1e-12)
    equal_weight = np.full(n_assets, 1.0 / float(n_assets), dtype=float)
    l1_distance = np.abs(values - equal_weight).sum(axis=1)
    l2_distance = np.sqrt(np.square(values - equal_weight).sum(axis=1))

    if len(values) > 1:
        turnover = 0.5 * np.abs(np.diff(values, axis=0)).sum(axis=1)
        avg_turnover = float(turnover.mean())
    else:
        avg_turnover = 0.0

    return {
        "avg_max_weight": float(max_weight.mean()),
        "p95_max_weight": float(np.quantile(max_weight, 0.95)),
        "avg_top5_mass": top_mass(5),
        "avg_top10_mass": top_mass(10),
        "avg_top25_mass": top_mass(25),
        "avg_top50_mass": top_mass(50),
        "avg_hhi": float(hhi.mean()),
        "avg_effective_assets": float(effective_assets.mean()),
        "avg_weight_entropy": float(entropy.mean()),
        "avg_turnover": avg_turnover,
        "avg_l1_distance_to_equal_weight": float(l1_distance.mean()),
        "avg_l2_distance_to_equal_weight": float(l2_distance.mean()),
    }


def results_to_policy_diagnostics_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    rows = []
    for result in results:
        weights = result.get("weights")
        if weights is None:
            continue
        rows.append(
            {
                "model_name": result["model_name"],
                "family": result["family"],
                "lambda_value": result["lambda_value"],
                **compute_policy_diagnostics(pd.DataFrame(weights)),
            }
        )
    return pd.DataFrame(rows).sort_values(["family", "lambda_value", "model_name"], na_position="last")

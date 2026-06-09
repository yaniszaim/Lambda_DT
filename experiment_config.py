from __future__ import annotations

from copy import deepcopy


BASE_CONFIG = {
    "seed": 42,
    "data": {
        "tickers": ["SPY", "QQQ", "IWM", "TLT", "GLD"],
        "start_date": "2012-01-01",
        "end_date": "2025-12-31",
        "raw_prices_path": "data/raw/prices.csv",
        "refresh": False,
        "auto_adjust": True,
        "fallback_to_synthetic": True,
        "synthetic_seed": 7,
    },
    "features": {
        "return_lags": [1, 5, 20],
        "volatility_window": 20,
        "moving_average_windows": [5, 20, 60],
    },
    "split": {
        "train_end_date": "2021-12-31",
        "test_start_date": "2022-01-03",
    },
    "trajectories": {
        "strategies": [
            "equal_weight",
            "buy_and_hold",
            "random_long_only",
            "momentum",
            "mean_variance",
            "risk_parity",
            "low_volatility",
        ],
        "random_long_only_copies": 3,
        "random_rebalance_window": 21,
        "momentum_lookback": 20,
        "mean_variance_window": 60,
        "risk_window": 20,
        "lambda_label_mode": "synthetic",
        "strategy_lambdas": {
            "equal_weight": 1.0,
            "buy_and_hold": 0.5,
            "random_long_only": 0.1,
            "momentum": 0.2,
            "mean_variance": 0.5,
            "risk_parity": 3.0,
            "low_volatility": 10.0,
        },
        "empirical_lambda_values": [0.2, 1.0, 5.0],
        "empirical_window": 20,
    },
    "model": {
        "context_length": 40,
        "hidden_size": 192,
        "n_layer": 4,
        "n_head": 6,
        "dropout": 0.1,
        "max_timestep": 4096,
    },
    "dataset": {
        "sample_stride": 3,
    },
    "train": {
        "batch_size": 64,
        "epochs": 100,
        "learning_rate": 0.0003,
        "weight_decay": 0.0001,
        "grad_clip_norm": 1.0,
        "validation_fraction": 0.2,
        "num_workers": 0,
        "device": "auto",
        "loss_weights": {
            "mse": 0.5,
            "kl": 0.5,
        },
        "scheduler": {
            "name": "cosine",
            "min_lr_ratio": 0.1,
        },
    },
    "backtest": {
        "target_rtg_mode": "wealth_multiple",
        "target_wealth_multiple": 1.3,
        "target_rtg_quantile": 0.7,
        "lambda_values": [0.1, 0.3, 1.0, 3.0, 10.0],
        "benchmark_strategies": [
            "equal_weight",
            "momentum",
            "mean_variance",
            "risk_parity",
            "low_volatility",
        ],
    },
}


def get_default_config() -> dict:
    return deepcopy(BASE_CONFIG)

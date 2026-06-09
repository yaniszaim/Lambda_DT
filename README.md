# λ-Decision Transformer Demo

This repository is a flattened version of the offline portfolio-allocation demo based on [La_Grange_Decision_Transformer_Anwar_Yanglet_2026.pdf](./La_Grange_Decision_Transformer_Anwar_Yanglet_2026.pdf) and [Experiment Plan.pdf](./Experiment%20Plan.pdf).

The intended run path is through the two root notebooks:

- [DT_model.ipynb](./DT_model.ipynb)
- [lambda_DT_model.ipynb](./lambda_DT_model.ipynb)

Nothing is meant to auto-run for you. You open a notebook, edit the config cell if needed, and run the cells manually to train models, backtest them, and optionally save outputs.

## Flat layout

```text
data/
DT_model.ipynb
lambda_DT_model.ipynb
experiment_config.py
experiment_runner.py
data_download.py
features.py
strategies.py
dataset.py
decision_transformer.py
lambda_decision_transformer.py
backtest.py
metrics.py
plots.py
utils.py
requirements.txt
```

## What each file does

- `experiment_config.py`
  Holds the main experiment config dictionary used by the notebooks.
- `experiment_runner.py`
  Shared training and evaluation helpers that the notebooks call.
- `data_download.py`
  Pulls Yahoo Finance prices when available and falls back to synthetic correlated prices otherwise.
- `features.py`
  Builds lagged-return, rolling-volatility, and moving-average-gap features.
- `strategies.py`
  Generates offline trajectories from simple benchmark strategies.
- `dataset.py`
  Converts trajectories into fixed-length DT training samples.
- `decision_transformer.py`
  Baseline DT model.
- `lambda_decision_transformer.py`
  λ-conditioned DT model.
- `backtest.py`
  Sequential held-out backtest logic.
- `metrics.py`
  Return, volatility, Sharpe, sortino, downside deviation, and max drawdown.
- `plots.py`
  Plot helpers used inside the notebooks.

## How to use it

Install dependencies:

```bash
pip install -r requirements.txt
```

Then open either notebook and run it manually:

- `DT_model.ipynb` for the baseline Decision Transformer
- `lambda_DT_model.ipynb` for the λ-conditioned model and λ frontier plot

Both notebooks expose the config in a cell near the top through `get_default_config()`.

## Current modeling choices

- Assets: `SPY`, `QQQ`, `IWM`, `TLT`, `GLD`
- Long-only weights with `softmax` output
- Reward: daily portfolio return
- Risk proxy in the offline trajectories: squared downside return, `(min(r_t, 0))^2`
- Initial λ labels: synthetic strategy-level labels
- No transaction costs in version 1

## Notes

- In this sandbox, Yahoo Finance access is blocked, so the code will fall back to synthetic data unless you run it in an environment with network access.
- The first objective is to make λ behave like a risk-control knob, not to fully optimize performance yet.

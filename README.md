# λ-Decision Transformer Demo

This repository is a flattened version of the offline portfolio-allocation demo based on [La_Grange_Decision_Transformer_Anwar_Yanglet_2026.pdf](./La_Grange_Decision_Transformer_Anwar_Yanglet_2026.pdf) and [Experiment Plan.pdf](./Experiment%20Plan.pdf).

The intended run path is through the root notebooks, with the baseline notebook as the primary entrypoint:

- [DT_model.ipynb](./DT_model.ipynb)
- [lambda_DT_model.ipynb](./lambda_DT_model.ipynb)

For the standard DT baseline, you should only need to open [DT_model.ipynb](./DT_model.ipynb) and click `Run All`. The notebook reloads the local modules, runs the configured baseline study, saves outputs under `data/outputs/standard_dt/`, and shows the main tables and plots.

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
  Pulls the S&P 500 ticker universe, downloads Yahoo Finance prices in chunks, filters incomplete histories, and falls back to synthetic correlated prices otherwise.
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

`DT_model.ipynb` is the simplest path and is set up to run the main standard-DT study directly. It now targets up to 500 S&P 500 stocks while keeping the same transformer architecture.

## Current modeling choices

- Assets: current S&P 500 constituents, capped at 500 tickers after data-quality filtering
- Long-only weights with `softmax` output
- Reward: daily portfolio return
- Risk proxy in the offline trajectories: squared downside return, `(min(r_t, 0))^2`
- Anti-overfitting controls: cleaner teacher-policy set, expanded strategy-variant offline trajectories, random held-out validation windows for supervised learning checks, chronological out-of-sample backtesting, early stopping, curriculum learning from smooth surrogate loss to Jensen-Shannon action distribution loss, nonnegative entropy penalty, validation-aware learning-rate decay, balanced replay sampling, and training-only input augmentation
- Initial λ labels: synthetic strategy-level labels
- No transaction costs in version 1

## Notes

- The S&P 500 universe is loaded from Wikipedia and cached under `data/raw/sp500_tickers.csv`.
- Tickers with incomplete histories are filtered before training. This is necessary because current S&P 500 constituents do not all have full price histories back to 2012.
- In this sandbox, Yahoo Finance access is blocked, so the code will fall back to synthetic data unless you run it in an environment with network access.
- The first objective is to make λ behave like a risk-control knob, not to fully optimize performance yet.

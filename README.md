# Lambda Decision Transformer Research Demo

This repository contains the current research demo for risk-aware portfolio policies using a standard Decision Transformer baseline and lambda-conditioned Decision Transformer variants.

The main question is:

> Can a Decision Transformer learn portfolio actions from offline financial trajectories, and can adding a risk-control parameter `lambda` produce different risk-return behavior?

The current pipeline uses WRDS/CRSP historical S&P 500 data, point-in-time membership masks, offline teacher strategies, standard DT, Lambda DT V1, Lambda DT V2, chronological validation, and held-out backtesting.

## Main Files

Use these files first:

- `final_main_run.ipynb`: final full-universe experiment notebook. This is the main run to open and execute.
- `masked_full_universe.py`: full WRDS/CRSP point-in-time S&P 500 pipeline, asset-level models, training loop, backtesting, metrics, and plotting helpers.
- `lambda_dt_research_note.tex`: brief LaTeX research note describing the current methodology and results.
- `lambda_dt_research_note.pdf`: compiled version of the research note.
- `sp500_crsp.ipynb`: WRDS data acquisition notebook for historical S&P 500 constituents and daily price data.

Older / supporting notebooks:

- `DT_model.ipynb`: earlier standard DT baseline notebook.
- `lambda_DT_model.ipynb`: earlier lambda DT notebook.
- `lambda_DT_trajectory_model.ipynb`: development notebook for Lambda DT V1/V2 experiments before the final full-universe run.

## Current Run Path

1. Install dependencies.

```bash
pip install -r requirements.txt
```

2. Make sure Git LFS data files are materialized.

```bash
git lfs pull
```

3. Open `final_main_run.ipynb`.

4. Restart the kernel and click `Run All`.

The notebook runs:

- Standard DT under the final asset-level full-universe config.
- Lambda DT V1 with trajectory-wise lambda labels.
- Lambda DT V2 with step-wise lambda labels.
- Held-out backtests from 2022-01-03 to 2024-12-31.
- Benchmark comparisons.
- Lambda monotonicity diagnostics.
- Training/validation summaries and policy diagnostics.

## Data

The current data path uses WRDS/CRSP, not Yahoo Finance.

Important files:

- `MSP500LIST.csv`: historical S&P 500 membership file with `permno`, start date, and end date.
- `data/raw/wrds_sp500_daily_membership_long.csv`: point-in-time daily WRDS/CRSP data for S&P 500 members.
- `data/processed/full_universe_masked/`: processed model cache built from the WRDS data.

The final model matrix uses 1,936 historical S&P 500 members. At each date, the tradability mask determines which assets are actually eligible for allocation. Non-members or unavailable assets receive zero weight.

The compact processed cache used by `final_main_run.ipynb` is local/regenerable and intentionally ignored by Git; it will be rebuilt from the raw WRDS files if missing.

If a data file appears as a Git LFS pointer instead of real data, run:

```bash
git lfs pull
```

If the WRDS raw files need to be rebuilt, rerun `sp500_crsp.ipynb`.

## Model Summary

The standard DT receives:

```text
return-to-go, state, previous action
```

The Lambda DT receives:

```text
lambda, return-to-go, state, previous action
```

`lambda` is a risk-control input inspired by the Lagrangian portfolio objective:

```text
return - lambda * risk
```

Low `lambda` should behave more return-seeking. High `lambda` should behave more risk-aware.

The final implementation uses an asset-level architecture. Instead of flattening the whole market into one huge vector and directly predicting 1,936 weights, the model applies shared parameters to each asset, scores each tradable stock, and then applies a masked softmax so the output is long-only and sums to one.

## Features

The final full-universe run uses five per-asset features:

- 1-day return
- 20-day return
- 20-day rolling volatility
- 20-day moving-average gap
- Tradability mask

With 1,936 historical assets, this gives a state dimension of:

```text
1,936 assets * 5 features = 9,680
```

## Offline Teacher Trajectories

The model is trained offline. It does not interact with the market during training. Instead, it imitates teacher trajectories generated from rule-based strategies.

The final teacher set includes:

- Equal weight
- Buy and hold
- Momentum
- Sector momentum
- Minimum variance
- Mean variance
- Risk parity
- Low volatility
- Quality/value/size/low-beta/high-dividend/earnings-momentum proxies
- Random top-k portfolios
- Dirichlet portfolios
- Bootstrapped and noisy strategy variants
- Mean-CVaR, drawdown-constrained, volatility-targeted, turnover-constrained strategies
- Regime-specific strategies

The final run uses 180 teacher trajectories per seed.

## Lambda Versions

Lambda DT V1:

- Uses trajectory-wise lambda.
- One lambda value is assigned to an entire teacher trajectory.

Lambda DT V2:

- Uses step-wise lambda.
- Lambda can change inside a trajectory based on local rolling return-risk behavior.

Both use the same lambda grid:

```text
0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0
```

## Training Objective

The loss combines:

- SmoothL1 imitation loss between predicted weights and teacher weights.
- Jensen-Shannon distribution loss between predicted and teacher allocations.
- Entropy/concentration regularization.
- Portfolio objective term using predicted return, downside risk, turnover, and concentration.
- Lambda-control regularizer for Lambda DT, encouraging high lambda to produce lower-risk behavior than low lambda.

Training uses:

- AdamW optimizer
- Learning-rate plateau scheduler
- Gradient clipping
- Curriculum learning
- Fixed-objective validation logging
- Early stopping
- Chronological validation split

## Validation And Test Protocol

The final protocol is chronological:

- Raw data window: 2012-01-01 to 2024-12-31
- Validation block: 2019-2021
- Validation embargo: 63 trading steps
- Final test/backtest: 2022-01-03 to 2024-12-31

The final test period is not used for checkpoint selection.

## Current Results

The latest full-universe run shows:

- Standard DT performs poorly under the same full-universe config, with roughly `0.7%` annualized return.
- Lambda DT V1 and V2 achieve roughly `5%` annualized return.
- Increasing lambda generally lowers volatility and downside deviation.
- V2 gives the cleanest monotonic lambda behavior.
- The lambda frontier is currently stable but fairly flat, so the model demonstrates risk-control behavior more clearly than return outperformance.

The current research claim is therefore:

> Lambda conditioning appears to create a measurable risk-control direction in the learned policy.

The current claim is not yet:

> Lambda DT beats all financial benchmarks or is ready as a trading strategy.

## Research Note

The LaTeX write-up is:

- `lambda_dt_research_note.tex`
- `lambda_dt_research_note.pdf`

The PDF includes:

- Problem setting
- Lagrangian motivation for lambda
- Offline teacher trajectories
- Lambda label construction
- DT and Lambda DT formulation
- Asset-level model architecture
- Training objective
- Experimental setup
- Results tables and figures
- Discussion, limitations, and next steps

The figures used by the LaTeX file are:

- `lambda_dt_risk_return_frontier.pdf`
- `lambda_dt_lambda_four_panel.pdf`

## File Guide

- `experiment_config.py`: default config used by earlier notebooks and shared runners.
- `experiment_runner.py`: earlier shared experiment runner for standard/lambda DT demos.
- `data_download.py`: earlier data download helper for non-WRDS experiments.
- `features.py`: earlier feature builder.
- `strategies.py`: earlier teacher-strategy generator.
- `dataset.py`: earlier DT dataset builder and lambda normalization helpers.
- `decision_transformer.py`: baseline DT model for earlier experiments.
- `lambda_decision_transformer.py`: lambda-conditioned DT model for earlier experiments.
- `backtest.py`: sequential backtest helpers.
- `metrics.py`: performance and policy diagnostic metrics.
- `plots.py`: plotting helpers.
- `utils.py`: general utility functions.
- `masked_full_universe.py`: current final full-universe implementation.

## Cleanup Notes

Generated runtime outputs under `data/outputs/` are ignored by Git.

The repo also ignores:

- Python cache files
- Jupyter checkpoints
- Matplotlib local cache
- LaTeX build artifacts such as `.aux`, `.log`, and `.out`

Large data files and PDFs are managed through Git LFS according to `.gitattributes`.

## Next Steps

The main next steps are:

- Add richer features such as sector-relative momentum, beta, liquidity, drawdown, market breadth, and macro/rate-sensitive indicators.
- Improve teacher strategies so low-lambda and high-lambda behavior are more clearly separated.
- Tune the lambda-control regularizer to sharpen the risk-return frontier.
- Add a cap-weighted S&P 500 benchmark.
- Run clean ablations: no lambda, trajectory-wise lambda, step-wise lambda, lambda token, and lambda concatenation.
- Develop the theoretical argument connecting Lagrangian teacher labeling, conditional imitation error, and monotone risk behavior.

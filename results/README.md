# Results

This page collects the key results in one place.

- **Test period:** every trading day from January 2017 to December 2024, 2,007 days in total. These form four two-year walk-forward test periods, each traded by models trained only on earlier data.
- **Costs and averaging:** all numbers are after trading costs of 5 basis points per dollar traded, and averaged over training seeds.
- **Intervals:** 95% block-bootstrap intervals.
- **Benchmark:** equal weight (EW), which holds each of the roughly 500 stocks at the same weight plus 5% cash and rebalances daily.
- **Holdout:** the year 2025 is kept back for one final test.

[`key_results.json`](key_results.json) holds all of these numbers, and a few more, in machine-readable form.

## 1. λ controls risk

![λ dial](figures/fig_lambda_dial.png)

*Each point is one value of λ.*
- *Solid blue: the current design, whose teachers' cash share grows with λ ("adjustable cash").*
- *Dashed blue: the original design, with cash fixed at 5%.*
- *Grey: equal weight. In (c), the grey line mixes equal weight with cash.*

With adjustable cash, one model covers the whole range, from fully invested to 90% cash. With cash fixed, λ moved volatility only from 18.1% to 15.6%.

| λ | Cash (%) | Return (%/yr) | Volatility (%/yr) | Worst loss (%) | Sharpe | Sharpe minus EW [95% interval] |
|---:|---:|---:|---:|---:|---:|---|
| 0.05 | 0.2 | 12.7 | 17.7 | −36.8 | 0.61 | +0.02 [−0.12, +0.15] |
| 1 | 4.0 | 12.3 | 17.1 | −36.4 | 0.60 | +0.01 [−0.13, +0.17] |
| 2.7 | 42.2 | 9.8 | 11.4 | −26.1 | 0.69 | +0.09 [−0.03, +0.29] |
| 4.5 | 63.1 | 7.6 | 7.6 | −17.2 | 0.74 | +0.14 [+0.01, +0.32] |
| 12 | 85.3 | 4.6 | 3.3 | −6.3 | 0.81 | +0.22 [+0.00, +0.40] |
| 20 | 90.1 | 3.8 | 2.3 | −4.0 | 0.79 | +0.20 [−0.06, +0.39] |
| EW | 5.0 | 12.9 | 18.5 | −38.7 | 0.59 | |

At low risk the Sharpe ratio is above equal weight's. That gain is not significant once the 13 values of λ tested are taken into account, and a mix of the market index with cash does about as well (Section 6).

## 2. Return commands fail, and the reliability law predicts it

![Commands](figures/fig_commands.png)

*Panels:*
- *(a) Requested against achieved return for the RTG model. The dotted diagonal is ideal.*
- *(b) Simulated markets: the response the law predicts (ρ) against the response measured after training.*
- *(c) Real data: ρ estimated before training (bars) and the response measured after training (crosses).*

Requests for the next 21 trading days ranged from −2.2% to +3.6%. The achieved return stayed between 1.10% and 1.17%, a response of −0.01 against an ideal of 1. The reliability law predicts the response before training as ρ, the share of a label's variation that decisions control:

| Command | ρ estimated before training [90% interval] | Response measured after training |
|---|---|---|
| Return-to-go (RTG) | 0.011 [−0.03, 0.05] | −0.01 |
| Return above the market (alpha-to-go) | 0.030 [−0.05, 0.12] | not trained (predicted to fail) |
| Teachers' planned return | 0.026 [−0.51, 0.51] | not trained (predicted to fail) |
| Realized volatility-to-go | 0.092 [0.00, 0.20] | 0.12 |

In the simulator, where ρ is known, predicted and measured responses correlate at 0.85 across all labels, and at 0.58–0.89 within each label.

## 3. The controller enforces a risk budget

![Controller](figures/fig_controller.png)

*All rules are applied to equal weight. (a) Trailing one-year volatility at a 10% budget (dotted). (b) Sharpe ratio at each budget.*

The online controller adjusts λ and cash from realized returns. Its long-run bound held in all 3,780 real-data checks, across four test periods, all models, budgets of 8–18% and two loss types.

The table compares the rules at each budget. "Over" is the share of days, from January 2018, on which trailing one-year volatility exceeded the budget.

| Budget (vol/yr) | Ours: over (%) | Ours: Sharpe | Volatility targeting: over (%) | Volatility targeting: Sharpe | Moreira–Muir: over (%) | Moreira–Muir: Sharpe |
|---:|---:|---:|---:|---:|---:|---:|
| 8% | 19 | 0.69 | 64 | 0.57 | 0 | 0.40 |
| 10% | 9 | 0.72 | 46 | 0.57 | 0 | 0.48 |
| 12% | 4 | 0.72 | 32 | 0.62 | 0 | 0.55 |
| 14% | 1 | 0.73 | 20 | 0.64 | 0 | 0.58 |
| 16% | 0 | 0.74 | 13 | 0.65 | 0 | 0.63 |
| 18% | 0 | 0.74 | 5 | 0.67 | 0 | 0.65 |

- Without control, equal weight exceeded a 10% budget on 97% of days.
- The Moreira–Muir rule never exceeds the budget because it stays well below it, at the cost of a lower Sharpe ratio.
- Our advantage over the Moreira–Muir rule is significant at budgets of 8–14%. Over volatility targeting it is not significant.

## 4. Goals with deadlines

| Goal | Deadline (trading days) | Ours: reached (%) | Ours: own forecast (%) | Fully invested (%) | Same risk held constant (%) |
|---:|---:|---:|---:|---:|---:|
| +2.5% | 63 | 72 | 78 | 54 | 28 |
| +5% | 63 | 42 | 56 | 33 | 26 |
| +10% | 63 | 18 | 27 | 16 | 13 |
| +5% | 126 | 64 | 71 | 45 | 32 |
| +10% | 126 | 33 | 46 | 25 | 25 |
| +20% | 126 | 4 | 17 | 4 | 1 |

These are averages over 15 models and non-overlapping windows. The scheduler takes more risk when behind schedule and less when ahead. It reaches every goal at least as often as both alternatives. Its forecasts are too optimistic, though: 49% forecast against 39% achieved, on average.

## 5. Trading costs

| Execution rule (original model, λ = 0.05) | Trades per year | Sharpe before costs | Sharpe after costs |
|---|---:|---:|---:|
| Trade fully to the target every day | 35.2 | 0.53 | 0.43 |
| Trade every 21 days | 7.1 | 0.57 | 0.55 |
| Move 25% of the way each day | 13.5 | 0.53 | 0.49 |
| Trade to a smoothed target (default) | 4.3 | 0.58 | 0.57 |

"Trades per year" is the value traded per year divided by portfolio value. For comparison, equal weight trades 2.6 times its value a year and has a Sharpe ratio of 0.59 after costs.

## 6. Performance against benchmarks

| Configuration | Return (%/yr) | Volatility (%/yr) | Worst loss (%) | Sharpe | Sharpe minus EW [95% interval] |
|---|---:|---:|---:|---:|---|
| Equal weight (benchmark) | 12.9 | 18.5 | −38.7 | 0.59 | |
| Average teacher (λ = 0.05, trades daily) | 6.6 | 18.4 | −39.7 | 0.25 | −0.34 [−0.65, −0.10] |
| Original λ-DT (λ = 0.05, trades daily) | 9.9 | 18.2 | −37.3 | 0.43 | −0.16 [−0.32, −0.04] |
| Original λ-DT (λ = 0.05, smoothed trading) | 12.2 | 18.1 | −37.5 | 0.57 | −0.03 [−0.13, +0.06] |
| Same with an MLP instead of the Transformer | 12.5 | 18.1 | −37.4 | 0.58 | −0.01 [−0.11, +0.08] |
| Adjustable cash, λ = 1 | 12.3 | 17.1 | −36.4 | 0.60 | +0.01 [−0.13, +0.17] |
| Adjustable cash, λ = 4.5 | 7.6 | 7.6 | −17.2 | 0.74 | +0.14 [+0.01, +0.32] |
| Adjustable cash, λ = 12 | 4.6 | 3.3 | −6.3 | 0.81 | +0.22 [+0.00, +0.40] |
| EW + our controller (10% budget) | 8.6 | 9.2 | −11.3 | 0.72 | +0.13 [−0.30, +0.53] |
| EW + volatility targeting (10% budget) | 7.6 | 9.8 | −14.3 | 0.57 | −0.02 [−0.36, +0.29] |
| EW + Moreira–Muir rule (10% budget) | 5.8 | 8.0 | −10.7 | 0.48 | −0.11 [−0.62, +0.34] |
| λ-DT + our controller, moving λ then cash (10% budget) | 8.4 | 10.0 | −15.0 | 0.65 | +0.05 [−0.44, +0.51] |
| λ-DT + our controller, moving cash only (10% budget) | 7.6 | 8.7 | −12.9 | 0.64 | +0.05 [−0.49, +0.56] |

The λ-DT clearly beats its own teachers, because averaging many teachers cancels much of their forecast noise. Against equal weight it ties.

The S&P 500 index weights companies by size, unlike equal weight. On the same days and before costs, the size-weighted S&P 500 grew 15.0% a year with a Sharpe ratio of 0.74. An equal-weighted portfolio of its members grew 11.9% a year, with a Sharpe ratio of 0.57. Mixing the index with cash gives a risk dial with a Sharpe ratio of about 0.74 at every risk level, about as good as our best settings.

## Full outputs (kept locally, not on GitHub)

The complete outputs are derived from licensed data, so git ignores them:

- `results/runs/v30/` to `results/runs/v33/`: the exported runs of each experiment, with tables and daily portfolio returns.
- `results/runs/cbs_mirror/`: model targets copied from the cluster for the V33 replays.
- `v31_cbs/results/`, `v32/sim/results/`, `v33/results/` and `v33/logs/`: working outputs, including model checkpoints.
- `data/outputs/`: outputs of the archived V1–V29 studies.

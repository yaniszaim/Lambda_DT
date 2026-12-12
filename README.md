# λ-Decision Transformer

This repository holds a Decision Transformer for portfolio allocation that can be steered with a risk command.

- **How it learns:** the model trains offline on historical S&P 500 data (daily CRSP data, 2012–2024) by imitating mean–variance portfolios.
- **What steers it:** it takes the risk-aversion parameter λ of portfolio theory as an input, next to the usual return-to-go (RTG).
- **How it is tested:** walk-forward, on every trading day of 2017–2024, after trading costs.

## Summary

- **λ controls risk.** One trained model spans 18% to 2% annual volatility, from fully invested to 90% cash. An online controller turns λ into an enforced risk budget, with a long-run guarantee that held in every real-data check. At a 10% budget it exceeded the budget on 9% of days, against 46% for standard volatility targeting.
- **RTG cannot control return, and this is predictable.** In more than two dozen designs, asking for more return did not produce more return. A reliability law we derive explains why, and it measures the problem before training: a command can be followed only as far as decisions control the outcome. For stock returns, that is about 1%.
- **Finance is a limited testbed.**
  - The risk dial reduces to the classical stocks-plus-cash rule.
  - The market index mixed with cash does about as well.
  - Eight years of data cannot make return differences significant.
  - A small investor's trades do not change the market.
- **Next direction.** The closely related Constrained Decision Transformer conditions on a cost budget, but it struggles in noisy environments and gives no guarantee. The next step studies when a Decision Transformer's commands can be trusted:
  - the reliability law predicts where commands fail;
  - λ with the controller fixes those failures;
  - tests run on standard safe reinforcement-learning benchmarks.

All key numbers and figures are in [`results/README.md`](results/README.md).

## Repository map

| Path | Contents |
|---|---|
| [`results/`](results/) | Key results in one place: tables and figures ([`README.md`](results/README.md)), and every reported number ([`key_results.json`](results/key_results.json)) |
| [`v33/`](v33/) | **Latest experiments; start here.** Risk-budget controller, adjustable-cash teachers, reliability-law estimates, goals with deadlines, execution rules, market simulator |
| [`v32/`](v32/) | Execution rules, controllers and goals on the walk-forward models, and the first simulator studies |
| [`v31_cbs/`](v31_cbs/) | Walk-forward refits covering 2017–2024, the first online λ controllers, and a risk label for comparison with RTG (run on a GPU cluster) |
| [`v30_cbs/`](v30_cbs/) | λ-DT and RTG models, with simulations testing when RTG helps (run on a GPU cluster) |
| [`archive/`](archive/) | Original pipeline and studies V1–V29 |
| [`data/`](data/) | Description of the licensed data, which is not distributed |

## Key code

| File | What it does |
|---|---|
| [`v33/payload/legacy/masked_full_universe.py`](v33/payload/legacy/masked_full_universe.py) | Data pipeline and the λ-DT network: an asset-level masked Transformer, with λ entering as a token and through FiLM |
| [`v33/payload/legacy/lambda_rtg_v27.py`](v33/payload/legacy/lambda_rtg_v27.py) | Policies conditioned on both λ and RTG, and their training data |
| [`v33/historical.py`](v33/historical.py), [`v33/training.py`](v33/training.py) | Walk-forward training and evaluation on historical data |
| [`v33/controllers.py`](v33/controllers.py) | Online risk-budget controller |
| [`v33/p2.py`](v33/p2.py) | Adjustable-cash teachers, learned-cash students and goals with deadlines |
| [`v33/p1.py`](v33/p1.py) | Reliability-law estimates on the real teacher data |
| [`v33/execution.py`](v33/execution.py) | Execution rules that trade only part of the way to the target |
| [`v33/sim/`](v33/sim/) | Synthetic market and the simulator studies (reliability law, λ against cash, goals, costs) |
| [`v33/run.py`](v33/run.py) | Entry point: task list, scheduler and export |

## Running

Each experiment folder has its own README with run instructions, and its own `requirements.txt`. The experiments need the licensed data described in [`data/README.md`](data/README.md). The latest campaign runs on a CPU:

```bash
cd v33
./start_local.sh 5      # 5 low-priority workers; finished work is skipped on restart
python run.py status    # progress by task
```

The year 2025 is held out for one final test after every choice is frozen.

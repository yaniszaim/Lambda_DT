# λ-Decision Transformer

Research code for a risk-aware Decision Transformer: an offline-trained portfolio policy that can be
steered with a risk command (λ, the risk-aversion multiplier of portfolio theory) and a return command
(return-to-go, RTG). The policy imitates mean–variance teacher portfolios over about 500 S&P 500
stocks (CRSP via WRDS, 2012–2024) and is evaluated walk-forward on every trading day of 2017–2024.

## Where things stand (December 2026)

**Start with the semester report:**
[`progress_report/semester_report/lambda_dt_semester_report.pdf`](progress_report/semester_report/lambda_dt_semester_report.pdf).
It summarizes the whole project in 11 pages. In short:

1. **λ controls risk.** One model spans 18% to 2% annual volatility. An online controller turns λ into
   an enforced risk budget, with a long-run guarantee that held on every real market path.
2. **RTG cannot control return.** We tried more than two dozen designs, and none worked. A
   reliability law explains why and predicts it before training: a command can be followed only as far
   as decisions control the outcome, which is about 1% for stock returns.
3. **Finance is a poor testbed for this question.**
   - The risk dial reduces to the classical stocks-plus-cash rule.
   - The size-weighted index mixed with cash does about as well as our best settings.
   - Eight years of data cannot make return differences significant.
   - Trades do not change the market.
4. **Next direction.** The Constrained Decision Transformer (Liu et al., ICML 2023) already builds a
   risk-aware DT, but it struggles in noisy environments and gives no guarantee. The plan is to
   extend it by studying *when a Decision Transformer's commands can be trusted*:
   - use the reliability law to predict its failures;
   - fix them with RTG + λ + the guaranteed controller;
   - test on standard safe-RL benchmarks (DSRL) with controlled noise, keeping finance as the
     extreme case.

## Repository map

| Path | What it is |
| --- | --- |
| `progress_report/semester_report/` | **Current report.** LaTeX source, figures, `make_figures.py` (rebuilds all figures and `numbers.json` from stored results), and `sp500_capweight_benchmark.py` |
| `working_paper/` | Paper draft (ACM format) with the theory: reliability law, the chain from λ to risk, and the controller guarantee |
| `reframing_note/` | The post-V30 diagnosis and the six research directions |
| `Agent_HANDOFF.md` | Detailed project history (V1–V30), design decisions and cluster notes |
| `v33/` | Latest experiment code: controllers, adjustable-cash teachers, reliability gate, goals, execution rules, simulator |
| `v32/`, `v31_cbs/`, `v30_cbs/` | Earlier campaigns (V30–V32), run on the Columbia Business School (CBS) GPU cluster and locally; each has its own README |
| `progress_report/lambda_dt_progress_report.*` | Previous (v2) progress report, superseded by the semester report |
| Root `*.py`, `*.ipynb` | Original pipeline and studies V1–V29 (see [`README_history_v1-v29.md`](README_history_v1-v29.md)) |
| `PDFs/` | Original proposal and experiment plan |

## Running the code

The experiment campaigns are driven by `run.py` in each version folder (see that folder's README).
Use the Anaconda Python (`/opt/anaconda3/bin/python`) for analysis scripts. To rebuild the report
figures from stored results:

```bash
python progress_report/semester_report/make_figures.py
cd progress_report/semester_report && latexmk -pdf lambda_dt_semester_report.tex
```

## Data policy

CRSP/WRDS data is licensed and must not be redistributed. Experiment results derived from it
(`lambda-dt-v3*-results/`, `v3*/results/`, `*/payload/inputs/`) are kept local or on the cluster and
are ignored by git. The report shows aggregate statistics only. The year 2025 is held out, unopened,
for one final frozen test.

# Lambda Decision Transformer Research Demo

This repository studies risk-aware portfolio policies using standard and lambda-conditioned Decision Transformers. **V28 is complete; V29 is the next study.** Lambda consistently controls volatility; RTG changes behavior but its economic value is regime-dependent and its requests are poorly calibrated. Better teachers improved the aggressive end, not the entire curve. The next study tests control redundancy, lucky outcomes, explicit risk budgets, market-state representation, and intertemporal consequences. Historical code, notebooks, checkpoints and results are retained. The maintained three-page supervisor report is [lambda_dt_project_summary.pdf](lambda_dt_project_summary.pdf).

The main question is:

> Does adding `lambda` make a Decision Transformer a useful risk-conditioned portfolio policy, and when does RTG add useful control beyond `lambda`?

The current pipeline uses WRDS/CRSP historical S&P 500 data, point-in-time membership masks, offline teacher strategies, standard DT, Lambda DT variants, chronological validation, and out-of-sample backtesting.

## Start Here: V29

Open **[lambda_dt_controllability_v29.ipynb](lambda_dt_controllability_v29.ipynb)**, restart the kernel, and select **Run All**. It needs the shared Python modules, materialized WRDS data or the existing market cache, and completed V27 outputs at `data/outputs/lambda_rtg_v27/`. It does not execute previous notebooks or retrain their models. A missing prerequisite stops before research training rather than silently replacing it. Historical 2022-2024 results are repeatedly inspected development evidence, not a fresh final test.

| Block | Question and implementation | New fits |
| --- | --- | ---: |
| A | Audit action-dependent state; explain the additive myopic limit | 0 |
| B | Fit an effective-lambda substitution on validation allocations; transfer to development | 0 |
| C / D / G | Known-dynamics position simulator: independent shocks, raw/oracle/estimated return labels, budget tokens, CDT-style augmentation, fees and a DP reference | 30 small |
| E / D | Same causal market summaries and teacher bank: lambda-only Transformer, joint Transformer, joint history MLP, budget-token Transformer | 12 historical |
| F | Causal teacher selection, mean portfolio and clearly marked hindsight bound | 0 |

The historical budget is **150 epochs x 64 updates x 12 fits**, CPU, batch size 12, seeds 42/84/126. Each small simulator model gets 2,400 updates; all observable market environments are pooled into each fit, not fitted separately. There are no performance gates. Validation selects the best checkpoint, not necessarily the last. This remains a substantial CPU study, not an instant diagnostic. The notebook runs tiny synthetic verification before expensive training. Full research fits are intentionally left for the user to execute.

New code is in `controllability_v29.py` (manifest, training/resume, status), `historical_control_v29.py` (historical experiments and diagnostics), and `controlled_market_v29.py` (independent-future simulator, DP, teacher labels, discrete policies). `test_controllability_v29.py` checks causality, partition safety, disabled conditioning, independent paths, exact resume and small end-to-end execution.

**Resume:** restart and Run All with unchanged code/settings/output path. Completed compatible fits do zero new updates. Historical training checkpoints every 16 updates, small-model training every 50, and historical inference every 63 sessions. Interrupts resume from a safely committed checkpoint; a partially applied optimizer update is never saved. Power loss can repeat unsaved work. Do not run two kernels against the same directory. Changing scientific settings requires a new output directory. Outputs go to ignored `data/outputs/controllability_v29/`, including manifests, checkpoints, portfolio weights, episode outcomes, comparisons, fixed loss histories and figures.

**Method boundaries:** the new budget is cumulative daily *forecast variance*, not a guaranteed annual volatility or drawdown cap. The historical budget-token model is a matched interface ablation, not full CDT. The small simulator uses an explicitly documented CDT-style discrete-action adaptation without all original paper components. Oracle expected-return labels exist only in simulation. Expected-label commands use clock accounting and are compared with the same raw-label model under clock feedback. Teacher stock caps are not guaranteed by historical softmax students. Synthetic success is mechanism evidence, not financial performance evidence.

```bash
python -B -m unittest test_controllability_v29 -v
```

## Repository Hygiene

The November cleanup removes only regenerated Python bytecode (`__pycache__/*.pyc`) and the machine-local `.vscode/settings.json` containing a Git warning preference. All research `.py` files, executed `.ipynb` files and their outputs, source PDFs, the current report source/PDF, WRDS data, and saved experiment checkpoints are preserved. Historical output directories are required for reuse and are not disposable caches. Do not delete them to reduce repository size.

Generated bytecode, editor caches, notebook autosaves, LaTeX build intermediates, and experiment outputs are ignored. The repository already uses Git LFS for large data and PDFs. **Check WRDS/CRSP redistribution permissions before making any repository containing these files public.** Ignoring a file does not untrack an already tracked dataset. No remote, commits, LFS tracking rules, or raw datasets are changed by this cleanup.

## Main Files

Use these files first:

- `lambda_dt_controllability_v29.ipynb`: **next study**, covering the A-G mechanism questions described above; self-contained setup and restartable execution.
- `lambda_dt_regime_teacher_v28.ipynb`: **latest completed study**. Reuses completed V27 models read-only for regime, feedback and request experiments; then runs a matched teacher/loss factorial with 12 new fits. Contains explanations, audits, plots, loss diagnostics and portfolio exports.
- `lambda_regimes_v28.py`: provenance checks, causal market regimes, purged expanding-fold forecasts, matched upgraded teachers, earlier-episode quality weights, unchanged input normalization, and resumable CPU training.
- `regime_evaluation_v28.py`: original-grid reuse, feedback and adaptive requests, conditional-support fallbacks, mid-rollout resume, paired date-block comparisons, validation-only rule selection, teacher comparisons and figures.
- `test_lambda_regimes_v28.py`: synthetic chronology, weighting, loss-equivalence, training/inference resume, parent-preservation and full notebook-cell execution tests. These do not run the financial research study.
- `lambda_dt_joint_control_v27.ipynb`: completed prerequisite/reference. Six matched models plus two label-shuffle controls, common-numerical-request grids, fixed loss logs, calibration, validation-selected risk comparisons, full portfolio exports and figures. Read its saved outputs; Restart Kernel and Run All is for reproducing/resuming, not a prerequisite for viewing results.
- `lambda_rtg_v27.py`: bounded experiment plan, shared factual data, representative loss sampling, input-gated Transformer controls, history-matched MLPs, coherent training-label controls, and atomic training resume.
- `joint_evaluation_v27.py`: chunk-resumable rollouts, training-only request support, fixed-state probes, paired date-block intervals, factorial comparisons, benchmark evaluation and plotting.
- `test_lambda_rtg_v27.py`: synthetic tests including complete notebook-cell execution, input invariance, chronology, causal history, exact training resume and evaluation resume. These tests do not train financial research models.
- `lambda_dt_rtg_v26.ipynb`: completed broad study, retained unchanged. Covers data diagnostics, 26 three-seed configurations, matched longer-training controls, development evaluation, two chronological confirmation folds, portfolio exports, and figures.
- `lambda_mechanism_v26.py`: explicit experiment registry, validation-only parent selection, CPU training with atomic mid-epoch resume, matched continuations, evaluation orchestration, and reports.
- `rtg_data_v26.py`: causal controlled teachers, disk-backed action caches, partition-safe episodes, train-only return encodings, coherent training-label shuffles, and data/support audits.
- `rtg_evaluation_v26.py`: deployable goal-budget rollouts, horizon-matched calibration, fixed-state probes, portfolio metrics, non-flat control diagnostics, and paired block bootstraps.
- `v26_base_config.json`: checked-in snapshot of the working CPU configuration. V26 does not require historical output manifests or checkpoints to construct its configuration.
- `test_lambda_mechanism_v26.py`: synthetic tests of encodings, chronology, architectures/losses, invariant no-RTG controls, checkpoint resume, and notebook execution.
- `lambda_dt_mechanism_v25.ipynb`: previous staged CPU study, retained for comparison.
- `lambda_mechanism_v25.py`: read-only CPU baseline verification, training-only label interventions, richer teacher support, staged resume, supported RTG evaluation, theory diagnostics, benchmark comparisons, evidence tables, and plots.
- `test_lambda_mechanism_v25.py`: synthetic end-to-end tests for all stages, read-only baseline reuse, label/sampler/validation invariants, RTG support, and reporting.
- `lambda_dt_training_audit_v24.ipynb`: previous numerical audit; its completed CPU pilot is V25's read-only positive control. The original four-interface plan was not completed.
- `lambda_training_audit_v24.py`: reproducibility manifests, matched CPU/accelerator gradients and updates, saved-checkpoint diagnostics, observer instrumentation, bounded training, evaluation and plots.
- `test_lambda_training_audit_v24.py`: synthetic numerical, observer-neutrality, checkpoint/resume, MPS RNG, evaluation-cache and failure-reporting checks.
- `lambda_dt_mechanism_v23.ipynb`: completed V18-anchored mechanism study, retained unchanged.
- `lambda_mechanism_v23.py`: explicit experiment parents, checkpoint reuse/resume, causal label controls, teacher audits, fixed-state probes, dense lambda/RTG rollouts, benchmarks, and reports.
- `test_lambda_mechanism_v23.py`: fast synthetic interface, masking, label, RTG-reset, and resume tests. It does not run the research study.
- `lambda_dt_mechanism_v20.ipynb`: earlier two-seed confirmation study, retained with its original performance-gated protocol.
- `lambda_mechanism_v20.py`: V20 experiment definitions, same-state causal comparisons, optimization/frontier gates, RTG and interpolation evidence, chronological test gating, scorecards, and plots.
- `lambda_dt_mechanism_v19.ipynb`: completed one-seed mechanism screen that motivated V20.
- `lambda_mechanism_v19.py`: reusable V19/V20 experiment runner, statewise teacher/student theory diagnostics, evidence generation, and plots.
- `lambda_dt_heldout_frontier_v18.ipynb`: frozen empirical anchor that produced the current three-seed 2022-2024 frontier.
- `heldout_frontier_v18.py`: V18 coherent-teacher configuration, chronological gates, restart-safe runners, candidate freezing, held-out evaluation, diagnostics, and plots.
- `lambda_dt_mechanism_v17.ipynb`: completed diagnostic predecessor that exposed conflicting teacher targets, weak RTG evidence, and auxiliary-loss degradation.
- `lambda_mechanism_v17.py`: V17 teacher construction, causal controls, crossed lambda/RTG evaluation, and utilities reused by V18.
- `lambda_dt_mechanism_v16.ipynb`: completed predecessor that showed a robust risk response but also revealed that much of it was implemented through increasing cash exposure.
- `lambda_mechanism_v16.py`: V16 configurations, causal ablation matrix, RTG sensitivity evaluation, restart-safe runners, evidence tables, confidence intervals, and plots reused by V17.
- `lambda_dt_frontier_transfer_v15.ipynb`: frontier-recovery predecessor and source of the V16 consensus teachers.
- `frontier_transfer_v15.py`: V15 consensus-teacher configuration, endpoint-transfer model settings, direct utility objective, mechanism ablations, period evaluation, and reproducibility helpers.
- `lambda_dt_publication_frontier_v14.ipynb`: predecessor that established a wide teacher frontier but diagnosed collapse to an almost lambda-invariant autonomous policy.
- `frontier_publication_v14.py`: V14 configurations, paired-teacher diagnostics, mechanism controls, chronological gates, and publication plots.
- `frontier_recovery_v13.ipynb`: predecessor that diagnosed weak teacher-to-model transfer.
- `frontier_recovery_v13.py`: V13 configuration, bounded ablations, chronological gates, portfolio exports, inference, and plots reused by V14.
- `research_note_frontier_reproduction.ipynb`: clean, output-free fork of the exact pre-ablation `final_main_run.ipynb` block that generated the archived research-note tables and figures. Use it as the frozen regression baseline before changing one component at a time.
- `frontier_recovery_v12.ipynb`: completed predecessor that recovered risk sensitivity and exposed the missing cash-transfer mechanism.
- `frontier_recovery_v12.py`: V12 optimized teachers, ex-ante diagnostics, chronological gates, and plots reused by V13.
- `frontier_recovery_v11.ipynb`: completed predecessor used to diagnose V11 transfer behavior.
- `frontier_recovery.py`: frozen V11 configurations, validation gates, period evaluation, bootstrap inference, plots, and the lambda-wiring unit test.
- `frontier_recovery_v10.ipynb`: previous diagnostic run that established that the utility teachers had a frontier but the model transferred almost none of it.
- `final_main_run.ipynb`: previous full-universe experiment notebook and source of the archived V9 results. Keep it for comparison; it is not required by V11.
- `masked_full_universe.py`: full WRDS/CRSP point-in-time S&P 500 pipeline, asset-level models, training loop, backtesting, metrics, and plotting helpers.
- `lambda_dt_project_summary.tex`: maintained three-page report source, covering the formulation, unchanged historical Figure 1, completed V28 evidence, and the next experiments.
- `lambda_dt_project_summary.pdf`: compiled supervisor-facing report; the historical curve is explicitly distinguished from the latest results.
- `cleanup_2026-10-16.md`: exact removal inventory and preservation guarantees for the report/cache cleanup.
- `sp500_crsp.ipynb`: WRDS data acquisition notebook for historical S&P 500 constituents and daily price data.

Older / supporting notebooks:

- `DT_model.ipynb`: earlier standard DT baseline notebook.
- `lambda_DT_model.ipynb`: earlier lambda DT notebook.
- `lambda_DT_trajectory_model.ipynb`: development notebook for Lambda DT V1/V2 experiments before the final full-universe run.

## Latest Results

V28 completed all 12 new fits across three seeds. At the common middle return request, upgraded teachers plus quality weighting changed aggressive-lambda return/volatility from **5.45%/14.94%** to **5.84%/14.70%**, but middle-lambda return fell from **3.89% to 3.20%**. Risk responsiveness persisted; the entire frontier did not improve. For the original joint model at lambda 1, higher RTG added about 4.03 basis points/day in falling volatile markets and lost 3.38 in rising volatile markets. These are conditional associations, not causal evidence. Whole-period RTG return-effect intervals include zero. The upgraded model's 7.86% 63-session request achieved about 0.13% on average. Validation improved then deteriorated; selected checkpoints were at epochs 20-35 despite full 150-epoch training. The new notebook investigates these limitations rather than claiming they are solved.

### V27 Reference Results

V27 completed **eight configurations x three seeds x 150 epochs**, or **230,400 optimizer updates**. All 24 selected validation grids, 24 selected development grids, and 24 last-checkpoint validation grids finished. The fitted models compare RTG only, lambda only, both, neither, two history MLPs, shuffled RTG, and partially shuffled lambda. Training uses a common scaled action-MSE objective, not a curriculum or an explicit lambda-ordering penalty. The representative sampler now covers dates across each teacher; the earlier V26 first-date-only logging limitation does not apply to V27.

The following are **three-seed means on 2022-2024**, not an ensemble. Annual return is CAGR. `G` is the requested sum of daily returns over 63 sessions, **not an annual return**. These years are out of training but have been inspected repeatedly during research; they are development evidence, not a fresh final test.

| Model | Lambda | Requested G | Annual return | Annual volatility | Max drawdown |
| --- | ---: | ---: | ---: | ---: | ---: |
| RTG-only Transformer | Disabled | 3.12% | 3.82% | 13.69% | -15.52% |
| Lambda-only Transformer | 0.05 | Disabled | 4.55% | 15.07% | -19.91% |
| Joint Transformer | 0.05 | 3.12% | 5.45% | 14.94% | -17.60% |
| Joint Transformer | 20 | 3.12% | 2.91% | 12.98% | -13.79% |
| Joint Transformer | 1 | -1.61% | 3.41% | 13.69% | -16.46% |
| Joint Transformer | 1 | 7.86% | 4.73% | 13.67% | -13.73% |

- **Risk response:** joint-model volatility decreases at every adjacent lambda value for all three seeds and five RTG requests, in validation and development. The 15 curves per period share market history and are not independent replications. Drawdown does not always improve: it worsens with higher lambda in 2021.
- **RTG response, not calibrated achievement:** at lambda 1, the 7.86% request produces only about 0.36% average achieved return across nine complete 63-session development episodes per seed. Shorter year-end episodes are excluded from this calibration statistic, but included in full-period performance. Much of the return improvement comes from smaller 2022 losses (-6.46% versus -3.33% total calendar-year return), rather than substantially greater gains in every year.
- **Learning and selection:** joint validation MSE improves from 0.678 to 0.568, then rises to 0.585 by epoch 150. Selected epochs are 35/30/30. All fits still train for the full budget. Lower imitation loss does not automatically imply a better investment policy.
- **Mechanism evidence:** the mean development RTG endpoint return effect is +0.84 percentage points for the joint model versus +0.10 with shuffled RTG. Lambda shuffling is only partial: 61% of labels change and original/replacement log-lambda correlation remains about 0.52. It is not an uninformative-label null.
- **Uncertainty and alternatives:** the reported joint RTG endpoint return intervals include zero, whereas the lambda volatility intervals exclude zero. History MLPs remain competitive. Equal weight earns 6.12% at 15.62% volatility; inverse volatility earns 5.74% at 14.50%. Benchmark superiority and a calibrated two-control policy are not established.
- **Scope:** 120 teachers share one market history; the universe is 500 training-selected stocks plus fixed 5% cash, not all historical constituents. No costs or impact are included. The student does not guarantee the teachers' stock cap or a realized volatility ceiling.

Evidence: `data/outputs/lambda_rtg_v27/summary/metrics.csv`, `control_effects.csv`, `endpoint_intervals.csv`, `paired_model_comparisons.csv`, per-fit `history.csv` and `yearly.csv`, and `benchmarks/metrics.csv`. The complete plots are in `data/outputs/lambda_rtg_v27/plots/`. The historical Figure 1 remains unchanged and is not relabeled as a V27 result.

## Run Or Resume V28

Open **`lambda_dt_regime_teacher_v28.ipynb`**, restart the kernel, and choose **Run All** from the repository root. The completed V27 output directory and the shared Python modules are prerequisites; no earlier notebook variables are required. Keep V27 outputs at `data/outputs/lambda_rtg_v27/`. Do not rerun V27 merely to begin V28.

The first cells validate the saved V27 source fingerprints, CPU runtime, checkpoints and reconstructed data. Historical sources and results are never modified. A mismatch stops with an explanation rather than silently training a replacement baseline or using incompatible results.

The notebook runs:

| Stage | What changes | New neural fits |
| --- | --- | ---: |
| A1 | Attribute RTG effects to trailing trend/volatility regimes and prior portfolio losses; fixed-state probes | 0 |
| A2 | Compare portfolio-return, benchmark-return and time-only feedback at the same initial request | 0 |
| A3 | Compare fixed/cautious/recovery requests, conditional training support, and equally informed lambda-only/MLP controls | 0 |
| B1 | Learn a small cross-sectional ridge forecaster; generate 120 upgraded teachers matched to 120 original teachers | 0 DT fits |
| B2 | Original/upgraded teachers x uniform/quality-weighted MSE; reuse the original uniform baseline and add a matched upgraded lambda-only control | 12 |

New training uses seeds **42/84/126**, **150 epochs x 64 batches** per fit, batch size 12, width 160/depth 3/context 30, dropout 0.08, and CPU: **115,200 optimizer updates total**. There are no early stopping or performance gates. Every scheduled fit receives evaluation, including weak fits. V27's normalizer, learning-rate schedule, sampler and MSE scale remain fixed. Selection uses unweighted factual validation loss, not weighted training loss or development returns.

The frozen joint Transformer and joint MLP each have 45 reused grid requests and 39 new diagnostic requests per seed/period. The lambda-only Transformer adds two regime-adaptive lambda rules; the RTG-only Transformer is a reused reference. Each new model uses the original 9-lambda x 5-goal numeric grid. These are inference requests, **not additional trained models**. This is still a substantial CPU study; forecast construction, portfolio inference and uncertainty estimates take time in addition to training. No measured full-run duration is available yet.

Outputs are isolated in `data/outputs/lambda_regimes_v28/`: immutable protocol and plan; original/conditional support audits; forecaster folds and skill; disk-backed teachers; training-only quality weights; per-fit checkpoints/history; full portfolio paths, goals and actual lambdas; paired comparisons and validation-selected rules; teacher/student diagnostics; and figures. The forecaster's skill table counts incomplete-label exclusions: a 21-session label crossing a tradability gap is excluded from forecast fitting, which can introduce sample-selection bias and is not a fix for raw CRSP data quality. The historical Figure 1 is displayed without alteration. The selected-checkpoint loss audit additionally evaluates each model on a common original teacher target set so different teacher banks are not ranked by incomparable losses.

**Resume:** restart and Run All with unchanged code, settings and output directory. Completed fits do zero new updates. Partial training restores model, optimizer and RNG state; checkpoints occur every 16 updates, so at most 15 unsaved updates repeat after power loss. New inference checkpoints every 63 sessions within a request chunk. Completed chunks, forecasts, individual teachers, quality weights, paired summaries and selected-checkpoint loss audits are cached. One kernel should write to the directory. A changed scientific configuration requires a new directory; do not delete provenance files to bypass a mismatch.

Unsupported primary requests are recorded as unavailable. Sparse conditional requests fall back to the global middle request, with explicit fallback rates; all-fallback comparisons are inconclusive. Regimes use only past/current observed information. Forecast hyperparameters use purged training-only inner folds, and quality predictions use only earlier completed training episodes. Benchmark/clock updates are diagnostic interventions, not equivalent canonical RTG budgets. No guarantee of improved returns, risk budgets, efficient frontiers or publication novelty is implied.

Run the synthetic verification separately if desired:

```bash
MPLCONFIGDIR=/tmp/lambda-v28-mpl MPLBACKEND=Agg python -B -m unittest test_lambda_regimes_v28 -v
```

## Reproduce Or Resume V27

To **inspect** the completed study, open `lambda_dt_joint_control_v27.ipynb` and read the saved outputs; no rerun is needed. To reproduce or resume it, restart the kernel and choose **Run All** in the repository root. Install `requirements.txt` and materialize the WRDS files or use the existing processed market cache. V27 does not depend on earlier model checkpoints. It reuses matching V26 teacher arrays read-only when available, otherwise generates the same teachers into its own cache. Do not launch a new full study merely to refresh documentation.

The default budget is **24 fits: eight configurations x seeds 42/84/126**, each 150 epochs x 64 batches, batch size 12, width 160/depth 3/context 30, CPU. This remains a substantial laptop run, potentially several days. The nine-lambda/five-RTG grid is inference, not 45 additional training fits. There are no performance gates, early stopping, adaptive candidate searches or extra rolling-fold fits in V27.

The six primary models are RTG-only Transformer, lambda-only Transformer, joint Transformer, neither-input Transformer, lambda-only history MLP, and joint history MLP. Shuffled RTG and shuffled lambda add two controls. All use the same targets, sampling, fixed scaled-MSE objective and training budget. The Transformer input ablations use identical four-slot backbones with disabled controls replaced by constants; the RTG-only control is therefore DT-style rather than an exact canonical-DT reproduction. Previous actions remain disabled. MLPs receive ordered history. The old fixed composite loss is additionally logged, and loss samples span each teacher's period instead of only its first date.

Training is chronological: before October 2020, validation in 2021, development in 2022-2024. The notebook prints exact action boundaries. Development years have already been inspected and are not an untouched final test. RTG requests are sums of daily returns over up to 63 sessions, not annualized returns. The primary grid uses the same numeric requested return across lambda; secondary within-lambda quantiles are explicitly labeled. Unsupported requests remain unavailable rather than being silently replaced. Support checks are marginal, not full joint-state support guarantees.

Results are written to `data/outputs/lambda_rtg_v27/`. It includes `protocol.json`, `plan.csv`, audits, per-fit checkpoints/history/progress, validation diagnostics every 50 epochs, selected/last validation grids, selected development grids, full weights in `chunks/paths.npz`, fixed-state probes, teacher/benchmark metrics, paired uncertainty tables and plots. Only validation imitation loss chooses the checkpoint. Risk-budget request choices use validation and are carried unchanged to development; realized risk can still exceed the requested ceiling. The historical Figure 1 is displayed separately when present and is not overwritten.

**Resume:** restart the kernel and Run All with unchanged code, settings and output directory. Compatible completed fits perform zero new updates; partial fits resume model/optimizer/RNG state. Checkpoints occur every 16 completed batches, so up to 15 unsaved updates may repeat after power loss. Completed evaluation chunks are reused; only an unfinished chunk repeats. Do not run two kernels against the same output directory. Changed settings or source require a new output directory.

```bash
python -m unittest test_lambda_rtg_v27 -v
```

### Previous V26 Run Path

Install `requirements.txt`, materialize the WRDS data with Git LFS if necessary, then open **`lambda_dt_rtg_v26.ipynb`** in the repository root, restart the kernel, and select **Run All**. An existing processed WRDS market cache can also be used. No previous notebook variables or model checkpoints are required; the shared Python modules are required.

V26 defaults to 78 main fits (26 configurations x seeds 42/84/126), 150 epochs x 64 batches per fit, batch size 12, CPU, width 160/depth 3/context 30. A separate capacity ablation uses width 256/depth 4. The selected factual/no-RTG/shuffled triplet continues to 200 epochs in separate records; two earlier chronological folds add 12 fits. This is a multiday study. Full simulations run only at selected checkpoints, not every epoch.

All stages are scheduled; weak results do not silently skip experiments. Selection uses the mean fixed-action validation score across seeds, not development outcomes. Alternative goals are screened, not assumed to provide economic value. Expected-return commands and utility-to-go are marked as extensions of the original separate RTG/lambda formulation. The 2022-2024 period has already been inspected and is explicitly called development data.

Outputs are under `data/outputs/lambda_rtg_v26/`: `protocol.json`, resolved experiment definitions, validation decision ledgers, per-run checkpoints/history/summary, portfolio paths, calibration tables, plots, and evidence summaries. Teacher actions are disk-cached and market states are shared rather than copied per trajectory. Data use a training-selected 500-stock subset with point-in-time masks and fixed 5% cash, not the full historical constituent action space.

After interruption, restart the kernel and Run All with the **same settings and output directory**. Completed fits are restored with zero optimizer updates; partial fits resume model/optimizer/scheduler/RNG state. Atomic checkpoints occur every 32 completed batches, so up to 31 unsaved updates may repeat after power loss. Data preparation and checkpoint loading still take time. Change the output directory when changing scientific settings or source code; incompatible work is never silently reused.

Run the fast local checks without training the research study:

```bash
python -m unittest test_lambda_mechanism_v26 -v
```

### Previous V25 Run Path

1. Install dependencies.

```bash
pip install -r requirements.txt
```

2. Make sure Git LFS data files are materialized.

```bash
git lfs pull
```

3. Confirm that V18 completed and its checkpoints exist under `data/outputs/heldout_frontier_v18/`.

4. Keep the completed CPU pilot under `data/outputs/lambda_training_audit_v24_cpu_pilot/`. Open `lambda_dt_mechanism_v25.ipynb`, restart the kernel, and click `Run All`.

### Previous V25 Study

The notebook contains three explicit stages, each using **150 epochs x 64 batches = 9,600 updates per fit**, batch size 12, width 160, depth 3, context 30, dropout 0.08, and **CPU**. No architecture enlargement or new utility/ordering loss is mixed into these contrasts.

| Stage | What runs | New fits |
| --- | --- | ---: |
| A, enabled by default | Reuse the completed CPU seed 42 read-only; train seeds 84 and 126 with the same config | 2 |
| B, explicitly enabled | Datewise shuffled training lambda labels, compared with A on the same three seeds | 3 |
| C, explicitly enabled | Retain 45 causal cap/rebalance teacher variants; factual, removed, and within-lambda shuffled RTG, each on three seeds | 9 |

All stages together require **14 new fits / 134,400 updates**, approximately 24 training hours at the pilot's speed, plus preparation and evaluation. Stage A alone is roughly 3.4 training hours plus overhead. These are estimates, not deadlines. To enable later stages, set `RUN_B=True` and/or `RUN_C=True` in the settings cell and restart/Run All. Execution switches do not invalidate completed fits. There is no performance threshold that silently skips a negative result.

Label corruption affects gradient-training observations only. Actions, rewards, factual normalization, and sampler draws remain fixed; validation labels remain factual. Stage C adds policy variants on the same market history, not independent market samples. Its measured within-state/within-lambda RTG spread is nonzero, unlike the consensus baseline. Whether that improves useful return control is an experiment, not an assumed result.

Artifacts are under `data/outputs/lambda_mechanism_v25/`: source/environment/data fingerprints, separate experiment checkpoints, all portfolio paths, fixed-objective and selection histories, conditioning/teacher-error diagnostics, three-seed paired contrasts, local lambda sensitivity, annual results, causal equal-weight/inverse-volatility/momentum benchmarks, and paired block-bootstrap intervals. Supplemental RTG requests are derived from each lambda's training range. No development outcomes choose the request grid or checkpoints.

Restart and Run All with unchanged scientific settings to resume. Completed research fits perform zero new updates; missing inference diagnostics may still take time. Interrupted fits resume from the latest saved epoch, including optimizer/scheduler/RNG state. Old seed 42's model and reports are not copied into a fake newly trained run, modified, or overwritten. Its config, original source hashes, runtime, actual data, budget, and evaluation identities are checked before reuse. Do not delete manifests to bypass a mismatch. Use only one kernel per output directory.

The seven-goal roadmap is explicit in the notebook. Broader capacity/interface searches, an isolated portfolio-utility loss experiment, raw CRSP delisting/total-return verification, transaction costs, simpler neural baselines, and additional temporal folds are deferred, not claimed complete. The current 2022-2024 interval is repeatedly inspected development data; response curves are not automatically efficient frontiers. Seed bands are standard deviations, not confidence intervals. Historical Sharpe fields use CAGR/volatility and are not conventional excess-return Sharpe.

Fast checks, with no research training:

```bash
MPLCONFIGDIR=/tmp/lambda-dt-mpl MPLBACKEND=Agg python -m unittest test_lambda_mechanism_v25 test_lambda_training_audit_v24 test_lambda_mechanism_v23 -v
```

### Previous V24 Plan and Completed Pilot

The original plan below contained 12 fits, but the MPS preflight stopped before that queue. The completed follow-up instead trained **one CPU seed** of the zero-initialized token+FiLM model for all 9,600 updates, selecting epoch 144. Fixed validation loss improved from 0.5166 to 0.2999. Its development volatility fell from 15.79% to 13.25% across lambda endpoints, with fixed cash exposure. This is the positive control continued in V25, not evidence that all four original interfaces were confirmed.

The default run first checks identical weights and batches on CPU and the available accelerator, including backward passes on previously trained checkpoints. Eight disposable diagnostic updates per interface/backend test optimizer behavior with dropout disabled. They are not research-model training or warm starts. If no accelerator is available, the report explicitly states that backend equivalence was not tested.

The main study trains **12 fits: four configurations x seeds 42, 84, 126**, each for **150 epochs x 64 batches = 9,600 updates**, batch size 12. Compare zero-initialized token+FiLM, token-only, joint RTG/lambda embedding, and random lambda-token initialization with FiLM. Model width 160, depth 3, context 30, dropout 0.08, teachers, loss and optimizer remain fixed. RTG stays enabled. The last variant does not randomize the FiLM layer itself.

There are 115,200 planned updates, about 27% of V23's budget. This remains a substantive run, not an instant diagnostic. Evaluation uses 27 portfolio paths per checkpoint/period instead of V23's larger sweep. Data preparation is shared across the fits. No quality threshold skips an unfavorable experiment, and early stopping is disabled; validation still selects the minimum-score checkpoint. Numerical errors or gross CPU/accelerator discrepancies stop the preflight for investigation, rather than wasting the full training budget. This is a numerical-safety check, not a validation/frontier performance gate. Other fit failures are explicitly recorded.

Outputs are separate in `data/outputs/lambda_training_audit_v24/`: numerical audits, source/data/environment fingerprints, epoch checkpoints, fixed losses, sampled per-parameter gradient/clipping/update logs, conditioning probes, full portfolio paths, per-seed lambda/RTG plots, and paired block-bootstrap intervals. No existing notebook or saved model is overwritten. V18 curves are shown as **saved historical reference metrics**, not newly trained results.

To resume, restart the kernel and Run All with identical settings. Completed fits/evaluations are reused; interrupted training resumes at the last saved epoch. Checkpoints now capture MPS random state as well as CPU/CUDA and sampler state. Older checkpoints cannot recover an MPS random stream they never saved. This repairs a restart gap, not a demonstrated explanation for all frontier failures. Source/config/data/backend changes require a fresh output directory. Only one kernel should write to a given output directory.

For diagnostics only, set both `RUN_CONFIRMATION=False` and `RUN_DEVELOPMENT=False` in the notebook. The final seven-step roadmap explicitly defers broader capacity/loss searches, richer teachers, causal RTG/label ablations and theoretical extensions until a working baseline is reproducible. Weak or absent control is a reportable result, not something the notebook guarantees to fix.

Validation remains 2021 with a 63-session training embargo; 2022-2024 is repeatedly inspected development data. The universe remains the **training-selected 500-stock subset plus fixed 5% cash**, not a new full-universe experiment. Bootstrap intervals are conditional on learned models; seed bands are standard deviations, not confidence intervals. Read the final status table before interpreting partially completed runs.

Fast local checks (no research training):

```bash
MPLCONFIGDIR=/tmp/lambda-dt-mpl python -m unittest test_lambda_training_audit_v24 test_lambda_mechanism_v23 -v
```

### Previous V23 Study

V23 has 26 configurations and 45 new fits. All but the original-config replication use 150 epochs, 64 batches per epoch, and batch size 12. This is up to 424,128 optimizer updates, plus evaluation: a substantial run, not a short diagnostic. Main paired controls use seeds 42 and 84; the long baseline also uses 126. Single-seed interface/input-scale screens are explicitly exploratory.

The original three V18 checkpoints are loaded directly for a metric-level replay check, without retraining or overwriting them. The queue then tests label corruption/reversal and an ordering regularizer, sparse-grid interpolation, richer teacher support, RTG removal/shuffling/constant inputs and scale, annual RTG resets, horizon information, previous actions, a matched standard DT, conditional/state-only MLPs, initialization, and an earlier chronological fold. Losses and validation selection retain the V18 formulation unless the named ablation explicitly changes it.

Outputs live in `data/outputs/lambda_mechanism_v23/`. Each epoch saves training state; each completed evaluation saves metrics, full portfolio paths, and a completion marker. Restarting **Run All** reuses identical completed jobs and resumes interrupted training from the last saved epoch. This is cache reuse, not a performance-based skip. Errors are recorded and later jobs continue; inspect the final status table for incomplete experiments. Configuration/code changes are rejected within the same output root to avoid silently mixing runs.

The original 500-stock training-selected subset and fixed 5% cash sleeve remain. Validation is 2021, with a 63-session training embargo; 2022-2024 is model-held-out but repeatedly inspected development data, not a pristine final test. Longer training cannot guarantee a frontier or RTG usefulness.

Fast local checks:

```bash
MPLCONFIGDIR=.mplconfig python -m unittest test_lambda_mechanism_v23 -v
```

### Historical V20 Protocol

The default V20 notebook runs:

- Two-seed real, reversed, constant, and shuffled lambda-label experiments under identical settings.
- A shuffled-label regularizer control testing whether the auxiliary penalty can manufacture a frontier.
- Observed, absent, shuffled, and constant RTG; matched standard DT; and state-only behavior cloning.
- Token/FiLM versus RTG-lambda concatenation and random versus all-zero lambda initialization.
- Training on five lambda values and evaluation on four values omitted from training.
- An earlier fold with 2019 validation and a gated 2020-2021 test.
- Teacher-to-student ordering diagnostics, per-seed optimization gates, causal scorecards, and registered test evaluation.

Each V20 condition uses seeds 42 and 84, up to 96 epochs, and 32 same-date batches per epoch. A same-date batch contains the available teacher policies for one market state, making conditional lambda gradients directly comparable. Validation begins at epoch zero, but a causal result is accepted only if post-initialization optimization improves sufficiently. The 2022-2024 period is model-held-out but has been inspected by earlier versions, so V20 treats it as a registered confirmation rather than a pristine researcher holdout.

## Data

The current data path uses WRDS/CRSP.

Important files:

- `MSP500LIST.csv`: historical S&P 500 membership file with `permno`, start date, and end date.
- `data/raw/wrds_sp500_daily_membership_long.csv`: point-in-time daily WRDS/CRSP data for S&P 500 members.
- `data/processed/full_universe_masked/`: processed model cache built from the WRDS data.

The complete point-in-time matrix contains 1,936 historical S&P 500 members. At each date, the tradability mask determines which assets are eligible for allocation, and non-members or unavailable assets receive zero weight. V15-V18 select 500 of these assets using data ending before validation to shorten mechanism-development runs without introducing validation/test selection leakage.

The compact processed cache is local/regenerable and intentionally ignored by Git; it will be rebuilt from the raw WRDS files if missing. The current pipeline appends a clearly labeled constant-return cash proxy in memory; it does not modify the raw CRSP data.

If a data file appears as a Git LFS pointer instead of real data, run:

```bash
git lfs pull
```

If the WRDS raw files need to be rebuilt, rerun `sp500_crsp.ipynb`.

## Model Summary

The general standard DT implementation can receive:

```text
return-to-go, state, previous action
```

The general Lambda DT implementation can receive:

```text
lambda, return-to-go, state, previous action
```

`lambda` is a risk-control input inspired by the Lagrangian portfolio objective:

```text
return - lambda * risk
```

Low `lambda` should behave more return-seeking. High `lambda` should behave more risk-aware.

For the V15 identification run, RTG and previous actions are intentionally zeroed. The standard model therefore learns from market state alone, while the Lambda DT learns from market state plus lambda through the aggressive/defensive endpoint interpolation.

V16 re-enabled RTG and rebuilt it with annual boundaries. V18 restricts inference requests to the common RTG support shared across all lambda teachers and compares RTG-on and RTG-off policies under matched settings. Previous-action conditioning remains disabled so RTG and lambda effects are not confused with a teacher-policy identity shortcut.

The current implementation uses an asset-level architecture. Instead of directly mapping one huge flattened market vector to weights, the model applies shared parameters to each asset, scores each tradable stock, and then applies a masked allocation head so the output is long-only and sums to one. V15 learns aggressive and defensive endpoint policies and interpolates their allocations monotonically in normalized log-lambda.

## Features

The shared price feature set uses five per-asset features:

- 1-day return
- 20-day return
- 20-day rolling volatility
- 20-day moving-average gap
- Tradability mask

V15 additionally exposes four trailing, no-lookahead teacher sufficient statistics to the asset-level model:

- Shrunk blend of 63-, 126-, and 252-day expected return
- One-factor idiosyncratic volatility
- Market beta
- Estimated market-factor volatility

V15-V18 select 500 stocks before validation and append cash, giving a state dimension of:

```text
501 assets * 9 features = 4,509
```

## Offline Teacher Trajectories

The model is trained offline. It does not interact with the market during training. Instead, it imitates teacher trajectories generated from rule-based strategies.

V15 uses portfolio-level teachers with one explicit economic meaning for lambda. Expected returns blend three trailing horizons, while risk is a one-factor covariance model. For each lambda and implementation variant, projected accelerated gradient descent solves the long-only utility problem. V15 averages its variants into one consensus path per lambda, and V16 reuses those actions for controlled mechanism comparisons.

V18 averages nine concentration/rebalancing implementations into one consensus path at each of nine lambda values. This intentionally avoids presenting the same market state and lambda with contradictory action targets. Every teacher holds 5% cash, so a higher lambda can reduce risk only by changing the risky stock sleeve. The notebook verifies teacher separation in both the training period and 2021 before training starts.

The repository also retains the broader historical strategy library used in earlier experiments, including momentum, risk parity, minimum variance, mean-variance, stochastic, factor-style, CVaR, drawdown, volatility-targeted, and regime-specific policies.

## Lambda Versions

Lambda DT V1:

- Uses trajectory-wise lambda.
- One lambda value is assigned to an entire teacher trajectory.

Lambda DT V2:

- Uses step-wise lambda.
- Lambda can change inside a trajectory based on local rolling return-risk behavior.

The V15 core uses trajectory-wise objective lambdas on this grid:

```text
0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0
```

## Training Objective

The V18 candidate uses a fixed, curriculum-free imitation objective:

- Portfolio-scale active-share imitation.
- Jensen-Shannon allocation-distribution matching.
- A small SmoothL1 allocation term.
- No direct portfolio-utility, paired-endpoint, cash, entropy, or artificial lambda-ordering penalty.

This choice is deliberate: V17 found that the auxiliary objectives weakened held-out frontier transfer. V18 asks whether coherent economic teacher labels alone are sufficient. Low/high lambda samples are oversampled, while the fixed 5% cash head prevents cash from manufacturing the risk response.

Training uses:

- AdamW optimizer
- Learning-rate plateau scheduler
- Gradient clipping
- Fixed-objective training and validation logs
- Early stopping
- Chronological validation split

Optional V18 label controls retain the same architecture, loss, data, and update budget so lambda-label semantics are the intended changed variable.

## Validation And Test Protocol

The V18 protocol is chronological:

- Raw data window: 2012-01-01 to 2024-12-31
- Teacher trajectory range: 2012-2021
- Gradient-update block: 2012 through 2020 after a 63-session embargo
- Checkpoint-validation and candidate-selection block: 2021
- Frozen model-held-out test block: 2022-2024
- Validation embargo: 63 trading steps
- Researcher-unseen publication holdout: not currently available

The 2022-2024 period is not used for gradients, checkpoint selection, or candidate selection, but it appeared in earlier project iterations. The paper therefore needs a formally frozen rolling-origin protocol and must state that a pristine future holdout is unavailable.

## Historical Results

The archived V1/V2 run showed a clean but narrow realized lambda frontier. Final Main then became computationally expensive and nearly collapsed to equal-weight policies. V10 diagnosed conditional-policy collapse, V11 restored action separation, V12 transferred substantially lower risk at high lambda on its 2019 screen, and V13 showed that teacher-to-student frontier transfer remained weak.

V14 supplied the decisive diagnosis: its teachers had a wide frontier and training/validation losses improved, but the autonomous 2019 policy retained only a negligible fraction of the teacher endpoint separation. V15 improved transfer with consensus teachers and explicit endpoints. V16 then found a repeatable risk response while showing that increasing cash explained much of the effect and that RTG did not yet clearly improve out-of-sample performance.

V18 produced the current empirical anchor across seeds 42, 84, and 126 on 2022-2024. From lambda 0.05 to 20, mean annualized return moved from 6.23% to 3.21%, volatility from 15.85% to 13.51%, downside deviation from 11.41% to 9.66%, and maximum drawdown from -24.04% to -18.01%. Block-bootstrap intervals exclude zero for the volatility and downside reductions, but not for the return difference.

V19 found that meaningful labels generated strong action and ex-ante risk separation, while constant and shuffled labels largely removed it; the old ordering regularizer did not manufacture the effect. RTG changed model actions, but removing RTG preserved most of the lambda frontier. These were historical motivation for V20 and later studies, not a description of the current run. V26 subsequently tested RTG representations, utility/paired/auxiliary losses and capacity. V27 supplies the latest matched evidence summarized above.

## Current Report

[lambda_dt_project_summary.pdf](lambda_dt_project_summary.pdf) is the single maintained progress report, built from [lambda_dt_project_summary.tex](lambda_dt_project_summary.tex). Its four sections cover the problem, approach, results, and next steps in three pages. Figure 1 and its historical table are unchanged; a separate table below the main finding reports current V27 risk and RTG comparisons. The next steps focus on regime/feedback attribution, adaptive requests, teacher forecasts and quality-weighted learning.

The source figure remains at `data/outputs/lambda_mechanism_v19/frozen_v18_frontier.png`. Keep this file when rebuilding the report. Current source result tables are under `data/outputs/lambda_rtg_v27/summary/`; these local outputs are ignored by Git, while the compiled PDF is self-contained. The `.tex` file is required to maintain the PDF and is not a disposable build artifact.

Build into a temporary directory to avoid repopulating the repository with LaTeX auxiliary files (macOS TeX Live):

```bash
mkdir -p /tmp/lambda-dt-report-build
/Library/TeX/texbin/latexmk -pdf -pdflatex='/Library/TeX/texbin/pdflatex %O %S' -interaction=nonstopmode -halt-on-error -outdir=/tmp/lambda-dt-report-build lambda_dt_project_summary.tex
cp /tmp/lambda-dt-report-build/lambda_dt_project_summary.pdf lambda_dt_project_summary.pdf
```

The superseded research note and two standalone early plot PDFs were removed in the October 16 cleanup. Historical notebook prose may still name those old reports; no Python or notebook execution depends on them. See [cleanup_2026-10-16.md](cleanup_2026-10-16.md) for the full removal list. Original proposal/reference PDFs and all experiment outputs are retained.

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
- `masked_full_universe.py`: current point-in-time universe implementation, asset-level models, losses, training, diagnostics, and backtesting.
- `heldout_frontier_v18.py`: historical coherent-teacher frontier study and evidence gates, retained as an empirical anchor and dependency.
- `lambda_mechanism_v19.py`: historical mechanism/generalization runner and dependency of later studies.

## Cleanup Notes

Generated runtime outputs under `data/outputs/` are ignored by Git.

The repo also ignores:

- Python cache files
- Jupyter checkpoints
- Matplotlib local cache
- LaTeX build artifacts such as `.aux`, `.log`, and `.out`

Large data files and PDFs are managed through Git LFS according to `.gitattributes`.

The October 24 cleanup removes only 21 generated `.pyc` files in root `__pycache__/` and the generated `data/.mplconfig/fontlist-v390.json` font cache, approximately 1.3 MiB total. Python/Matplotlib recreate them when needed. No Python source, notebook, raw/processed dataset, model checkpoint, result table, original reference PDF, report source, or cleanup inventory is removed. There are no other root `.tex`/`.txt` files to discard: the maintained report source and `requirements.txt` are both necessary. The earlier cleanup inventory is retained for provenance.

## V28 Design: Regimes, Requests And Teacher Quality

**Implemented in `lambda_dt_regime_teacher_v28.ipynb`; research training is left for the user to run.** The new scientific question is whether RTG helps through market-state information, performance feedback, or genuinely better action selection, and whether improving teacher forecasts or their weighting changes that answer. Do not promise a 10% return or a better frontier before testing.

### What Is Actually New

An audit of the existing experiment definitions found prior tests of raw/excess/residual/percentile RTG, utility losses, paired-action losses, auxiliary prediction, larger models, input embeddings, no-RTG/shuffled controls, and earlier teacher-quality weighting. These are **not new ideas in this repository**. Annual breakdowns, fixed-state sensitivity, request support checks and matched risk-budget comparisons also already exist.

The proposed additions below are new **controlled comparisons relative to the audited studies**, not a claim of novelty in the research literature. Their controls and metrics are intentionally reused. In particular, quality weighting itself is not new; the new comparison isolates out-of-fold quality weights from an independently upgraded teacher forecaster in a matched 2 x 2 design.

### A1. Attribute RTG Benefits To Causal Market Regimes

- **Problem:** the current RTG improvement is dominated by 2022; year labels cannot identify a deployable mechanism.
- **Design:** reuse the selected joint Transformer, lambda-only Transformer and joint MLP for seeds 42/84/126. Define four states from the sign of trailing 60-session equal-weight market return and whether trailing 20-session volatility exceeds its training-period 67th percentile. Use only information available before the next allocation earns a return. Report all four states, not only a favorable one.
- **Comparison:** at fixed lambda values 0.05/1/20, compare low/middle/high initial RTG requests with otherwise identical policies. Attribute paired daily return differences to regime, year, and preceding portfolio loss; report sample counts and same-state action responses. Separate market stress from the policy's own prior losses rather than treating them as synonyms.
- **Readout:** conditional daily return/risk statistics, full chronological equity/drawdown paths, and paired date-block uncertainty. Do not compute drawdown by stitching disconnected regime days together. A single crisis period is descriptive evidence, not multiple independent regimes. No new neural fits.

### A2. Isolate Reward Feedback From The Passage Of Time

- **Problem:** a normal remaining RTG both shrinks with earned returns and grows relative to plan after losses. Current sweeps do not separate this feedback from return ambition.
- **Design:** keep the same initial request `G0`, lambda, market path and frozen policy. Compare (i) actual portfolio feedback, `G_t = G0 - sum(past portfolio returns)`; (ii) common-market feedback, `G_t = G0 - sum(past equal-weight benchmark returns)`; and (iii) no performance feedback, `G_t = G0 * remaining_sessions / initial_sessions`. Reset all three at the same episode boundaries. Use A1's three lambda and three request settings across all three seeds.
- **Readout:** compare action changes, episode outcomes, drawdowns after losses and support violations by regime. Each rollout uses its own realized returns, never future returns or another run's future path. Benchmark/clock arms deliberately change deployment semantics; they are mechanism interventions, **not equivalent canonical RTG budgets**. Only arm (i) is evaluated as exact remaining-return accounting. No new neural fits.
- **Interpretation:** if the benefit disappears without portfolio feedback, a recovery-budget mechanism becomes plausible; if benchmark feedback reproduces it, common market information may explain more. Neither contrast alone identifies a universal causal mechanism.

### A3. Test Adaptive, Feasible Episode-Start Requests

- **Problem:** a globally supported target may still be unsuitable for today's state. A target chosen after seeing the episode's outcome is not deployable.
- **Design:** change the initial request only at episode starts, using the then-observed regime, and subsequently use normal realized-reward budget updates. Compare three fixed goal fractions (0.1/0.5/0.9) with two predeclared rules: a cautious rule requests 0.1 in negative-trend/high-volatility episodes and 0.5 otherwise; a recovery rule requests 0.9 in that same state and 0.5 otherwise. These contrasting hypotheses prevent assuming in advance that stress calls for a higher target.
- **Support subtest:** independently compare the global training overlap with training RTG ranges conditioned on the episode-start regime and exact remaining horizon. Require at least 20 distinct training episodes per lambda/regime/horizon; teacher variants on the same dates do not count as independent episodes. Audit these counts before running this comparison: even full-length regime cells may be sparse. Insufficient cells fall back to the fixed global middle request, explicitly counted. If all cells fall back, report that conditional support could not be evaluated, rather than treating identical curves as evidence. Do not call an empirical range a feasibility guarantee.
- **Fair controls:** the existing lambda-only model must remain invariant to goal schedules. Also compare a small regime-adaptive lambda-only controller with the same observable regime information, under common validation risk ceilings, so generic timing information is not credited to RTG. Repeat inference on the frozen joint MLP. Lambda is otherwise fixed within each joint-policy comparison.
- **Readout:** compare request rules on validation, then carry the chosen rule unchanged to development; report every rule, realized risk-ceiling violations, goal errors and fallback rates. With only one validation year, no high-capacity scheduler or exhaustive mapping search is justified. This is a new deployment study, not another RTG-token ablation. No new neural fits.

### B1. Upgrade Forecasts While Keeping The Teacher Optimizer

- **Problem:** solving an optimization accurately cannot repair inaccurate expected-return forecasts. More trajectories alone need not improve quality.
- **Design:** use one small cross-sectional ridge forecaster of next-21-session excess return from the existing causal asset features. Obtain training predictions from expanding chronological folds; purge all training targets whose 21-session outcomes overlap a prediction fold. Freeze the final pre-validation forecaster for validation/development. Calibrate forecast units and select regularization using training folds only.
- **Matched teacher banks:** compare the existing 120 teachers with 120 teachers whose four signals are predeclared blends of the learned forecast and the original signal (learned shares 0.25/0.5/0.75/1), retaining three noise levels, two behavior seeds, five lambdas, the covariance estimate, optimizer, 4% stock cap, fixed cash and rebalance rule. Use a common warmup fallback to the original forecast before enough training history exists. No teacher is selected using development performance.
- **Readout:** first report forecast skill, teacher return/risk, concentration and within-state/within-lambda diversity. Then compare student imitation and realized performance. Always show teachers and students, even if the upgraded forecasts are worse. This separates a forecasting bottleneck from a distillation bottleneck; it does not guarantee 10% return.

### B2. Separate Teacher Quality From Loss Weighting

- **Problem:** current MSE treats good and weak examples equally, but changing data and loss simultaneously would hide which change mattered.
- **Design:** run the 2 x 2 matrix below with the same joint architecture, seeds, 150 x 64 update budget, original training-fitted normalization, date/teacher-slot sampler, validation sampling and checkpoint criterion. Recompute factual actions, rewards and RTG for each bank; weighting changes only the training loss, never lambda labels, the sampler or factual validation loss.

| Teacher bank | Uniform MSE | Quality-weighted MSE |
| --- | --- | --- |
| Existing 120 teachers | Reuse the three compatible V27 joint fits | Three new fits |
| Learned-forecast 120 teachers | Three new fits | Three new fits |

- **Quality construction:** estimate each teacher episode's utility from an auxiliary predictor trained only on earlier, fully realized training episodes. Use the same annualization as the teacher objective for return minus `6 * lambda * variance`. Subtract the contemporaneous median predicted utility within the same lambda/episode, standardize with earlier training data, exponentiate and cap weights to [0.5, 2], then normalize within that group. Early insufficient-history groups use weight 1. No validation/development outcomes, future-overlapping labels, or post-hoc relabeling are allowed. This reduces, but cannot eliminate, rewarding lucky teachers.
- **Readout:** report fixed unweighted train/validation MSE alongside the weighted training objective, effective sample size, weight/RTG coverage, teacher-to-student performance gaps and regime-specific joint-control curves. Better weighted loss alone is not success. Restrict weight-strength tuning to training folds, not the inspected development period.
- **Budget:** nine new joint fits plus three matched lambda-only fits for the predeclared learned-teacher/weighted-loss cell: **12 new neural fits**, not a Cartesian architecture search. Exact V27 baseline reuse is mandatory in this notebook. If its provenance cannot be verified, the run stops; three replacement baseline fits would require a separately registered matched design rather than silently mixing configurations. Forecast/quality predictors and inference also cost time; there is no reliable wall-clock estimate yet.

### Evidence And Follow-Up

Keep V27 and historical Figure 1 as read-only anchors. Every primary comparison retains the same lambda range and reports both risk-return curves and benchmark performance; do not smooth away or discard a worse curve. Use at least three training seeds for new neural comparisons. Check all predeclared arms, log missing support or failed fits explicitly, and do not automatically skip experiments because preliminary results are weak.

The already inspected 2022-2024 period remains retrospective development evidence. Additional historical walk-forward checks should use fixed date rules and purged horizons; they do not become fresh tests merely by being renamed. A positive claim requires added value at comparable realized risk, paired uncertainty and honest reporting of regime concentration, not a visual correlation alone.

In parallel, build a prior-work/baseline comparison matrix around risk-conditioned DT, preference-conditioned offline learning and teacher-student distillation. Yubo's meeting prioritizes a clear empirical method and comparisons before heavy theory. New embedding searches, a larger network, or position trading are subsequent studies justified by a specific gap, not hidden additions to this plan. No claim of literature novelty is made here.

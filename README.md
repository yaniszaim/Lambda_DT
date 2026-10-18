# Lambda Decision Transformer Research Demo

This repository studies risk-aware portfolio policies using standard and lambda-conditioned Decision Transformers. **V26 is the latest completed study**: it tests when return-to-go (RTG) adds useful information beyond market state and lambda. Risk control remains clear, while RTG's independent economic benefit varies by model and period. Earlier notebooks and results are retained unchanged. The accelerator numerical discrepancy and reliable two-axis control remain research limitations, not solved assumptions. The current supervisor-facing report is [lambda_dt_project_summary.pdf](lambda_dt_project_summary.pdf).

The main question is:

> Can a Decision Transformer learn portfolio actions from offline financial trajectories, and can adding a risk-control parameter `lambda` produce different risk-return behavior?

The current pipeline uses WRDS/CRSP historical S&P 500 data, point-in-time membership masks, offline teacher strategies, standard DT, Lambda DT variants, chronological validation, and out-of-sample backtesting.

## Main Files

Use these files first:

- `lambda_dt_rtg_v26.ipynb`: new complete study. **Restart Kernel and Run All**, without running an earlier notebook. Covers data diagnostics, 26 three-seed configurations, matched longer-training controls, development evaluation, two chronological confirmation folds, portfolio exports, and figures.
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
- `lambda_dt_project_summary.tex`: current three-page report source, covering the formulation, historical Figure 1, completed V26 evidence, and prioritized next steps.
- `lambda_dt_project_summary.pdf`: compiled supervisor-facing report; the historical curve is explicitly distinguished from the latest results.
- `cleanup_2026-10-16.md`: exact removal inventory and preservation guarantees for the report/cache cleanup.
- `sp500_crsp.ipynb`: WRDS data acquisition notebook for historical S&P 500 constituents and daily price data.

Older / supporting notebooks:

- `DT_model.ipynb`: earlier standard DT baseline notebook.
- `lambda_DT_model.ipynb`: earlier lambda DT notebook.
- `lambda_DT_trajectory_model.ipynb`: development notebook for Lambda DT V1/V2 experiments before the final full-universe run.

## Latest Results

V26 completed all 78 main fits, nine continuations, and 12 chronological-confirmation fits. The selected model's common-RTG development volatility falls from 17.87% to 14.23% across lambda endpoints, but its return curve is not an efficient frontier. Correct RTG improves the initial controlled-teacher model's validation score across all three seeds; the final selected family does not retain that consistent advantage over removed/shuffled controls. MSE training and a conditional MLP are promising exploratory alternatives, not confirmed replacements selected on development returns.

An interpretation audit also found a reporting limitation: with 120 teachers and `train_log_samples=192`, `evaluation_pairs` uses only the first training date per teacher. Actual gradient training samples the full training period. Representative loss logging, stronger portfolio-aligned validation, and focused matched RTG confirmations are next; this documentation update does not silently change training code or saved-run fingerprints.

## Current Run Path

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

## Current Results

The archived V1/V2 run showed a clean but narrow realized lambda frontier. Final Main then became computationally expensive and nearly collapsed to equal-weight policies. V10 diagnosed conditional-policy collapse, V11 restored action separation, V12 transferred substantially lower risk at high lambda on its 2019 screen, and V13 showed that teacher-to-student frontier transfer remained weak.

V14 supplied the decisive diagnosis: its teachers had a wide frontier and training/validation losses improved, but the autonomous 2019 policy retained only a negligible fraction of the teacher endpoint separation. V15 improved transfer with consensus teachers and explicit endpoints. V16 then found a repeatable risk response while showing that increasing cash explained much of the effect and that RTG did not yet clearly improve out-of-sample performance.

V18 produced the current empirical anchor across seeds 42, 84, and 126 on 2022-2024. From lambda 0.05 to 20, mean annualized return moved from 6.23% to 3.21%, volatility from 15.85% to 13.51%, downside deviation from 11.41% to 9.66%, and maximum drawdown from -24.04% to -18.01%. Block-bootstrap intervals exclude zero for the volatility and downside reductions, but not for the return difference.

V19 found that meaningful labels generated strong action and ex-ante risk separation, while constant and shuffled labels largely removed it; the old ordering regularizer did not manufacture the effect. RTG changed model actions, but removing RTG preserved most of the lambda frontier. Reversed labels, RTG-lambda concatenation, unseen-lambda interpolation, and the earlier fold remained unresolved, partly because several short controls selected epoch zero. V20 is designed to confirm the positive evidence with two seeds and make those unresolved tests optimization-valid.

## Current Report

[lambda_dt_project_summary.pdf](lambda_dt_project_summary.pdf) is the single maintained progress report, built from [lambda_dt_project_summary.tex](lambda_dt_project_summary.tex). Its four sections cover the problem, approach, results, and next steps in three pages. Figure 1 is the unchanged historical frontier; the latest V26 results appear separately, with explicit limitations and matched RTG comparisons.

The source figure remains at `data/outputs/lambda_mechanism_v19/frozen_v18_frontier.png`. Keep this file when rebuilding the report. Source result tables are under `data/outputs/lambda_rtg_v26/summary/`; these local outputs are ignored by Git, while the compiled PDF is self-contained.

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
- `heldout_frontier_v18.py`: active coherent-teacher held-out frontier study and evidence gates.
- `lambda_mechanism_v19.py`: active causal-mechanism and lambda-generalization study built on the frozen V18 result.

## Cleanup Notes

Generated runtime outputs under `data/outputs/` are ignored by Git.

The repo also ignores:

- Python cache files
- Jupyter checkpoints
- Matplotlib local cache
- LaTeX build artifacts such as `.aux`, `.log`, and `.out`

Large data files and PDFs are managed through Git LFS according to `.gitattributes`.

## Next Steps

First repair representative loss logging and reevaluate saved best/last checkpoints. Then confirm the raw-RTG controlled-teacher and MSE-loss variants with matched no-RTG/shuffled controls, three seeds, and chronological comparisons against the conditional MLP. Assess portfolio utility and goal calibration alongside imitation on validation periods; do not choose winners using the already inspected development years. Compare teacher quality with student performance, quantify forecast-risk ordering transfer, and retain broader-universe, transaction-cost, and novelty checks as further publication requirements. The current report explains why each step is needed.

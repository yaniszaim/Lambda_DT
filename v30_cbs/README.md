# V30: When Should a Risk-Conditioned Portfolio Policy Use RTG?

This is a separate, terminal-driven CBS ResearchGrid project. It does not change
earlier notebooks, results, or Bayes-FM. No job is submitted automatically.

**Primary question:** can information available *before acting* identify when
return-to-go (RTG) improves a portfolio beyond lambda alone, while retaining
lambda's risk control?

## What Is New

| Experiment | Problem | New evidence |
|---|---|---|
| Matched future branches | A successful RTG request may reflect luck. | Same observed history, lambda and numerical request; 32 independent future branches. Estimate conditional utility improvement, not just one realized return. |
| Hidden/changing regimes | Previous regime averages cannot establish a deployable rule. | Policies and gates see observed returns/features, not the simulator's true drift, volatility or signal strength. Half the evaluation starting conditions contain a training-excluded parameter combination. |
| Benefit gate | Always using RTG can hurt. | Fit a regularized predictor of joint-policy benefit, then select a threshold on separate gate-tuning data. Choose a separately trained lambda-only policy when evidence/support is inadequate. |
| Strong switching controls | A favorable result might come from generic switching. | Compare always lambda, always joint, fixed 50% episode switching, a falling/high-volatility rule, matched-rate random switching, and the learned gate. A future-informed oracle is diagnostic only. |
| Whole-controller grid | A gate could destroy lambda control or ignore return requests. | Export every lambda x RTG request, including fallback outcomes; measure risk, return, drawdown, diversification, turnover, support, activation and request error. |
| Chronological historical check | A gate trained with later-selected policies can leak future information. | Train policies before any gate-fit data, fit/tune gates later, evaluate last. Compare attention against a matched-history MLP. |

This is **not** a guaranteed frontier-improvement algorithm. Negative results,
disabled gates and unsupported requests remain visible. A gate combines two
policies; success would not yet establish a single DT with two independent,
reliably calibrated controls. No new trading task, teacher search, network-size
sweep, RTG shuffle study, or automatic expansion to hundreds of models is included.

## Scientific Design

Historical policy: the established V27 asset-level architecture and scaled action
MSE loss, lambda token plus FiLM, raw finite-horizon teacher RTG, fixed 5% cash.
The model uses 160 hidden units, 3 attention layers, 8 heads, dropout 0.08 and
30-step context. Training uses 150 epochs x 64 optimizer updates, batch 12.
These settings are deliberately retained rather than changing architecture,
teacher construction and loss simultaneously. No test-based early stopping.
The minimum *model-validation* loss selects a checkpoint; all configured updates
still run. Epoch-zero selection remains visible and is not artificially excluded.

The historical teacher bank has 120 causal strategy variants, constructed from
four forecasting families, three noise settings, two behavior seeds and five
lambdas. Their construction approximately optimizes forecast return minus
`6 * lambda * forecast variance`. The student's loss remains imitation, not
this utility directly. The gate's outcome label is the paired utility difference:

```text
U(lambda) = sum_t portfolio_return_t - 6 * lambda * sum_t daily_variance_t
benefit   = U(joint policy) - U(lambda-only policy)
```

Historical variance is estimated from information already observed; simulator
evaluation uses its known conditional variance. These are separate evidence
types, not interchangeable estimates of market truth. Gate input features are
observed return/volatility summaries, breadth, lambda, the numerical request and
limited interactions. A support check uses nearby TRAIN histories and realized
teacher labels. **That check is not a guarantee of expected-return feasibility.**

| Historical stage | Dates | Used for |
|---|---|---|
| Policy fit | 2012 warmup through 2015 | Weights, state normalization, request ranges, 500-stock selection |
| Policy validation | 2016 | Checkpoint selection only |
| Gate fit | 2017-2019 | Learn conditional utility benefit |
| Gate tune | 2020-2021 | Ridge penalty/benefit threshold and enable/disable decision |
| Retrospective evaluation | 2022-2024 | Score the fixed controller; no tuning |

Actions with forward outcomes outside their partition are excluded. Goal
episodes do not cross year boundaries. Only full 63-session historical episodes
enter the switching comparison; year-end fragments are excluded. Historical
annualized metrics therefore describe those retained sessions, not an
uninterrupted daily investment record. The final period was inspected in earlier
studies and is **not a new untouched publication test**. There are relatively few
independent historical episodes; scenarios and seeds do not create new markets.

The original unselected historical matrix is staged, then the 500-stock subset
is chosen using only the new policy-fit period. This is not the full 1,936-stock
action space. Earlier 2020-trained checkpoints cannot honestly be reused for a
2017 gate-training experiment. New earlier-cutoff fits are therefore necessary.

Simulator: five risky assets plus fixed cash, 42-step episodes, hidden persistent
regimes with switches, observed noisy signals, correlated market shocks, and
causal forecast-utility teachers. Its smaller transformer uses width 64, two
layers, 16-step context; 80 epochs x 50 updates, batch 64. It is mechanism
evidence, **not** a calibrated substitute for CRSP. No action changes the market
and no fees are added: the gate question stays in the portfolio-allocation task.
Forks hold the simulator's starting latent state fixed as well as its observed
history. They average subsequent shocks, not uncertainty about the initial
latent state. The fitted gate still receives only observed features.

Default total: **24 fits**, not 24 fits per grid point:

- Historical: lambda-only transformer, joint transformer, lambda-only history
  MLP, joint history MLP; each at seeds 42, 84 and 126: 12 fits.
- Simulation: the same four comparisons and three seeds: 12 fits.
- Five lambdas `[0.05, 0.2, 1, 5, 20]` x three numerical request fractions
  `[0.1, 0.5, 0.9]` are inference requests, not retraining.
- Simulated gate-fit/tune/evaluation use 90/30/60 starting histories respectively,
  each with 32 matched futures. Futures are averaged before gate fitting;
  confidence intervals resample histories, not individual grid points.

Request values are fixed from TRAIN labels and shared numerically across lambda.
If their central ranges have no intersection, pooled requests are exported with
that fact and support flags, rather than silently omitting difficult requests.
The gate chooses once per goal episode. It does not splice daily backtests or
pretend that zeroing RTG in a trained joint policy is the lambda-only control.

## Files

| File | Purpose |
|---|---|
| `config.json` | Scientific settings and bounded runtime settings |
| `stage.py` | Copy an immutable source dependency snapshot and minimal data from the parent repo |
| `run.py` | Terminal commands, task plan, job rendering, status and compact exports |
| `historical.py` | Adapter for the retained model/dataset, chronological historical rollouts |
| `simulation.py` | Hidden-regime simulator, teachers, small matched model pair and future forks |
| `training.py` | GPU-aware training, fixed-loss logs, best/last checkpoints, exact-state resume |
| `evaluation.py` | Gate fitting, baseline comparisons, paired evidence and figures |
| `runtime.py` | Checksums, immutable campaign identity, locks and GPU fail-closed checks |
| `inspect_cluster.sh`, `gpu_probe.sh` | Read-only inspection and harmless scheduled placement probe |
| `allocation.sh` | Deliberately refuses training until allocation mapping is established |
| `test_v30.py` | Small synthetic correctness tests, not research results |

Generated `payload/`, `results/`, `jobs/`, `logs/` and `exports/` are ignored by
Git. **Do not publish licensed WRDS data or credentials.** The payload contains
the source dependency closure and the full-universe processed cache (~47 MiB
total in this checkout), not old results/checkpoints or a local environment.
Use `stage.py --raw` in a fresh folder only if the raw CSV is needed (~1.3 GiB).
The cache inherits existing missing/delisting-return assumptions; V30 does not
claim to re-audit or fix those. Verify that your WRDS entitlement and CBS project
storage authorization cover this private use before transferring it.

## Confirmed vs Unverified

Confirmed locally: source/data snapshot can be staged; data is materialized;
the command plan contains 24 bounded fits. Small CPU tests check training,
resumption, causal features, gates and reports. Those are not GPU measurements.

From your cluster guide: Grid Engine plus `grid_run`; the CPU/GPU flags below
have worked; GPU masks were not reliably assigned; array concurrency limits
were unreliable. We do not use Slurm, arrays, automatic GPU picking or automatic
submission. Queue limits and devices must be rechecked.

**Not verified here:** live capacity, allocation policy for this project, current
CUDA driver, or GPU throughput. An SSH attempt from this environment timed out.
No job has been submitted. A one-time idle snapshot is not an allocation.

## 1. Stage and Transfer (Mac)

The payload is already staged in this working copy. To verify it:

```bash
cd "/Users/yaniszaim/Desktop/DT Research/v30_cbs"
python run.py verify
python run.py plan
python run.py render-jobs
```

For a fresh checkout without `payload/`, first run `python stage.py --source ..`.
Staging refuses to overwrite an existing snapshot. Changing source/data or
scientific settings requires a new campaign name; old results are not reused
under new settings. The source snapshot includes actual dirty files and hashes,
not merely a Git commit identifier.

Create the separate destination (Mac command), then transfer (Mac command):

```bash
ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 ymz2108@research.gsb.columbia.edu 'install -d -m 700 /shared/share_mala/ymz2108/lambda-dt-v30'
rsync -av --chmod=go-rwx --exclude='.venv' --exclude='__pycache__' --exclude='.pytest_cache' --exclude='results' --exclude='logs' --exclude='exports' "/Users/yaniszaim/Desktop/DT Research/v30_cbs/" ymz2108@researchfiles.gsb.columbia.edu:/shared/share_mala/ymz2108/lambda-dt-v30/
```

Do not add `--delete`. If rsync is unavailable, use scp from a clean copy without
environments/results. Leave `/shared/share_mala/ymz2108/bayes-fm` untouched.

## 2. Inspect and Install (CBS Login Node)

```bash
cd /shared/share_mala/ymz2108/lambda-dt-v30
bash inspect_cluster.sh > cluster-inspection.txt 2>&1
source "$HOME/.local/bin/env"
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

Inspect the driver version in `cluster-inspection.txt`. One explicitly pinned
installation candidate is PyTorch 2.5.1's CUDA 12.4 wheel, **only if that driver
and the intended node support it**. This wheel command follows the
[official PyTorch version installation table](https://pytorch.org/get-started/previous-versions/#v251):

```bash
uv pip install --python .venv/bin/python torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda)'
uv pip freeze --python .venv/bin/python > environment-installed.txt
.venv/bin/python run.py verify
.venv/bin/python run.py render-jobs
chmod +x gpu_probe.sh jobs/*.sh
```

This folder uses pinned requirements, not a uv lockfile: do not run
`uv sync --locked`. If CBS recommends another wheel, establish it *before* the
pilot and retain its version for the campaign. Installed versions, CUDA build,
device mask, hostname and GPU process snapshots are recorded with attempts.

## 3. Prepare Data and Probe Placement (CBS Login Node)

Preparation is CPU work and belongs in a scheduled job, not an interactive
training process on the login node. Submit independently; check other projects'
slot use before launching both:

```bash
grid_run --grid_submit=batch --grid_ncpus=4 --grid_mem=48G ./jobs/prepare_historical.sh
grid_run --grid_submit=batch --grid_ncpus=4 --grid_mem=16G ./jobs/prepare_simulation.sh
grid_run --grid_submit=batch --grid_gpu=1 --grid_ncpus=4 --grid_mem=48G ./gpu_probe.sh
```

Save each returned job ID and its submission command. Inspect its actual stdout
and stderr files. For example, replace `JOB_NUMBER`:

```bash
qstat
qstat -j JOB_NUMBER
tail -n 50 prepare_historical.sh.oJOB_NUMBER
tail -n 50 prepare_historical.sh.eJOB_NUMBER
```

The probe allocates no tensors and starts no model. Its output exposes the node,
mask and GPU process table. `allocation.sh` **currently fails if the mapping is
missing**. Do not fix that by setting GPU 0 or the first idle device. Determine
the supported scheduler-to-device mapping from the installed wrapper or CBS
support (`ResearchSupport@gsb.columbia.edu`), and put that approved dynamic mapping
in `allocation.sh`. Record its basis in `V30_ALLOCATION_EVIDENCE`.

For example, if CBS confirms that a particular scheduler variable holds the
assigned UUID, map *that verified variable* to `CUDA_VISIBLE_DEVICES`. We have
not invented a variable name. An inherited mask chosen on the login node is not
proof of allocation. The script is a guardrail, not a replacement for scheduler
isolation or institutional permission.

## 4. Real GPU Pilot, Then Campaign (CBS Login Node)

After historical preparation completes **and allocation mapping is verified**:

```bash
grid_run --grid_submit=batch --grid_gpu=1 --grid_ncpus=4 --grid_mem=48G ./jobs/pilot.sh
```

This runs 32 real optimizer updates on the actual historical model/data and saves
its outputs separately from research fits. Check its log, `nvidia-smi` placement,
and `results/v30_selective_rtg_01/pilots/historical_transformer_joint_s42/timing.json`.
Measure peak GPU memory and elapsed time before expanding. Its runtime estimate
includes startup/validation overhead and does not estimate the large simulator
evaluation; measure the first complete task too. No campaign ETA is claimed
before those measurements. The data pipeline may still be CPU-bound.

Start **one** real task, then review throughput/placement:

```bash
grid_run --grid_submit=batch --grid_gpu=1 --grid_ncpus=4 --grid_mem=48G ./jobs/historical_transformer_joint_s42.sh
```

Each generated task script trains and evaluates exactly its named model/seed.
Use `jobs/plan.json` to choose further tasks. Complete the matched lambda-only
task for that seed before drawing comparisons, then complete the other seeds
and MLP/simulator pairs. No metric threshold skips an arm.

Do not launch all 24 at once. Your observed GPU-queue limit was 12 CPU slots,
including other projects: three four-CPU jobs can fill it. Recheck current limits
and actual device isolation before choosing concurrency. Never cancel another
project to free capacity. No host-selection flags or array concurrency promises
are built into this workflow.

If direct execution is explicitly authorized **for this project**, an alternative
on the authorized GPU node is:

```bash
cd /shared/share_mala/ymz2108/lambda-dt-v30
export CUDA_VISIBLE_DEVICES=GPU-REPLACE_WITH_ALLOCATED_UUID
export V30_DIRECT_AUTHORIZATION='REPLACE_WITH_PROJECT_SPECIFIC_AUTHORIZATION'
mkdir -p logs
nohup .venv/bin/python -u run.py task --id historical_transformer_joint_s42 --device cuda --mode direct > logs/historical_transformer_joint_s42.log 2>&1 < /dev/null &
echo $!
```

This is an alternative, not an instruction to bypass scheduling. Record node,
PID and UUID; direct jobs do not appear in qstat. Restore environment variables
after reconnecting. `nohup` survives SSH disconnection, not a node reboot.

## 5. Monitor and Resume

On the login node, inspect logs and the small progress JSON directly. For a full
checksum-verified status view:

```bash
.venv/bin/python run.py status
qstat
```

Model/optimizer/RNG state is saved every 32 updates, at validation, and on a
handled SIGINT/SIGTERM. Sudden power loss/kill can lose at most the uncheckpointed
updates; it cannot promise zero loss. A partial historical data preparation
retains completed teacher arrays. Evaluation checkpoints each historical episode
or simulated starting-history group; it resumes from those shards.

Resubmit the **same task script**. Completed fits are verified, not retrained;
partial fits continue from `last.pt`, and missing evaluations run from `best.pt`.
Never delete completion records to force a retry. A lock prevents concurrent
duplicates; the OS releases it after process death. A source/config/software
incompatibility raises an error rather than silently reusing a checkpoint.

Training stops itself after the configured 20-hour budget and exits with code
75 after checkpointing. This is resumable, not success. Check the queue's actual
walltime. Evaluation also stops at an episode boundary when the job's remaining
20-hour budget is exhausted. Long evaluations save per-history shards, so a scheduler kill
does not require restarting evaluation from its beginning. An absent qstat entry
is not proof of completion: require the task's evaluation `complete.json`.

## 6. Analyze and Retrieve

Analysis can be submitted while other fits continue; it includes only complete,
checksummed matched pairs and identifies every missing pair. It trains only the
small ridge gates, not new portfolio models:

```bash
grid_run --grid_submit=batch --grid_ncpus=4 --grid_mem=16G ./jobs/report.sh
```

The report contains lambda curves, joint-control heatmaps, controller metrics,
paired utility intervals, gate settings/coefficients, request errors, and
per-history conditional benefits, lambda sensitivity, RTG calibration plots and
fixed-loss convergence curves. `analysis/*/conditional_benefit.csv` separates
even/odd independent future branches so apparent favorable conditions can be
checked on different shocks; `independent_futures.csv` pairs these halves directly.
Random-gate repeats are separate rows, not seeds.
Training curves remain available in each fit's `history.json`.

Compact export (submitted from the login node):

```bash
grid_run --grid_submit=batch --grid_ncpus=4 --grid_mem=16G ./jobs/export.sh
```

Download from **Mac**, not the cluster:

```bash
EXPORT_DIR="$HOME/Downloads/lambda-dt-v30-results-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$EXPORT_DIR"
scp -r ymz2108@researchfiles.gsb.columbia.edu:/shared/share_mala/ymz2108/lambda-dt-v30/exports "$EXPORT_DIR/"
open "$EXPORT_DIR"
```

Export omits raw data, weights and large checkpoints. Keep the complete cluster
results for resume and deeper analysis. Scheduler stdout/stderr remain in the
submission directory; retain them with the job-ID/command record.

## Local Verification

```bash
python -m pytest v30_cbs/test_v30.py -q
```

Run that command from the parent repo after staging. Tests use tiny fabricated
data and are not substitutes for a real GPU pilot. A useful result must show
conditional benefit *before acting*, incremental utility beyond fixed/random
gates, and preserved lambda risk control across seeds, while reporting goal
calibration honestly. A negative result is valuable evidence that observed
conditions do not yet support reliable selective RTG deployment.

# V31 Batch 1 on CBS: one launch, many experiments

You submit once. Each **worker** process runs the whole plan task by task: it prepares a fold, trains, evaluates, then moves to the next task. Tasks that are already done, or claimed by another worker, are skipped. When the last task finishes, the compact results are exported automatically, so you download once.

## What runs (84 tasks)

| Block | Tasks | What it answers | Direction |
|---|---|---|---|
| 0. V30 re-evaluation | 12 (no training) | All 12 V30 historical models on **every** session 2017–2024 (8 years, all out of sample for V30). Uses a 13-value λ grid, trading costs, the joint models' goal grid, and closed-loop online-λ controllers. Also tests whether moving λ beats holding cash at the same risk budget, and computes the ρ (label reliability) diagnostics. | B, D, practice fixes |
| 1. Walk-forward refits | 4 folds × 4 arms × 3 seeds = 48 | Arms: λ-only Transformer, λ-only MLP, joint, RTG-only. The universe is re-selected and the teachers rebuilt at each cutoff. Tests are 2017–18, 2019–20, 2021–22 and 2023–24; concatenated, they cover every session of 2017–2024. | practice fixes, comparisons |
| 2. Outcome label for risk | 4 × 3 = 12 | The goal slot carries **realized variance-to-go** instead of RTG. Theory predicts this label is controllable and RTG is not. | D |
| 3. Hindsight utility | 4 × 3 = 12 | λ-only model trained on imitation plus 0.1 × realized utility. Tests whether the student can beat its teachers. | C |

On top of each fit the evaluation computes, with no extra training:
- the dense λ grid and the goal requests;
- 52 controller variants: budgets of 8/10/12/14% volatility, each with a variance loss and a VaR-breach loss and two step sizes, run in three modes (λ + cash, cash only with base λ 0.05, cash only with base λ 1), plus ex-ante volatility targeting;
- daily turnover, so results can be reported net of 5, 10 and 20 bp costs;
- the equal-weight and teacher-average benchmarks on the same sessions.

Fold dates are in `config.json`: train through Dec of year Y−2, validate on Y−1, test on Y and Y+1.

**Time.** A V30 fit took about 25 min on the GPU, and the GPU sits mostly idle (runs are CPU-bound). So run 3 workers in parallel:
- **Folds:** preparing a fold (500 stocks, 120 teachers) took 7.3 min on the Mac; budget 10–15 min on CBS CPUs. It peaks at about 6 GB of RAM and writes a 1.1 GB file. Each worker prepares a different fold.
- **Fits:** 72 fits × about 25 min ÷ 3 workers ≈ 10 h.
- **V30 re-evaluation:** under 1 h in total.

**Expect roughly 11–13 h of wall time.** Measure with the pilot before trusting this.

## 0. On the Mac: check and transfer

```bash
cd "/Users/yaniszaim/Desktop/DT Research/v31_cbs"
/opt/anaconda3/bin/python run.py verify          # payload checksums
/opt/anaconda3/bin/python run.py plan | tail -3   # 84 tasks: 12 V30 re-evaluations and 72 new fits
/opt/anaconda3/bin/python -m pytest test_v31.py -q
```

Create the project folder on CBS (private, separate from V30 and Bayes-FM), then copy the code and payload. Do **not** use `--delete`.

```bash
ssh -o ConnectTimeout=20 ymz2108@research.gsb.columbia.edu 'install -d -m 700 /shared/share_mala/ymz2108/lambda-dt-v31'
rsync -av --chmod=go-rwx --exclude='.venv' --exclude='__pycache__' --exclude='.pytest_cache' \
  --exclude='results' --exclude='logs' --exclude='exports' --exclude='config_smoke.json' \
  "/Users/yaniszaim/Desktop/DT Research/v31_cbs/" \
  ymz2108@researchfiles.gsb.columbia.edu:/shared/share_mala/ymz2108/lambda-dt-v31/
```

The payload holds licensed WRDS-derived data (about 48 MB). It stays private on CBS, as it did for V30.

## 1. On the CBS login node: environment and checks

```bash
ssh -o ConnectTimeout=20 -o ServerAliveInterval=30 -o ServerAliveCountMax=3 ymz2108@research.gsb.columbia.edu
cd /shared/share_mala/ymz2108/lambda-dt-v31
ln -s /shared/share_mala/ymz2108/lambda-dt-v30/.venv .venv     # reuse V30's working env (torch 2.5.1+cu124)
.venv/bin/python -c 'import torch, numpy, pandas; print(torch.__version__, torch.version.cuda)'
.venv/bin/python run.py verify
.venv/bin/python run.py plan | tail -3
ls /shared/share_mala/ymz2108/lambda-dt-v30/results/v30_selective_rtg_01/prepared/historical/prepared.pt
chmod +x gpu_status.sh start_worker.sh stop_worker.sh
```

V31 only **reads** V30's prepared data and checkpoints. It never writes into `lambda-dt-v30`.

## 2. Find a GPU (login node, read-only)

```bash
./gpu_status.sh
# or only some nodes:  NODES="researchgpu06 researchgpu07" ./gpu_status.sh
```

How to choose:
- Pick **one node**. Prefer GPUs marked `idle`.
- If none is idle, a GPU with 8 GB or more free and low utilization can be shared, but only under the team's sharing arrangement. V30 ran this way on researchgpu06, GPU 4.
- Each worker needs about 1–2 GB of GPU memory, 4 CPU threads, and up to about 8 GB of host RAM (it can hold two prepared folds). Before starting 3 workers, check `free -g` on the node.
- Never kill other users' processes.

## 3. Pilot (on the chosen GPU node)

```bash
ssh researchgpu06.gsb.columbia.edu          # replace with your chosen node
cd /shared/share_mala/ymz2108/lambda-dt-v31
nproc; uptime                               # make sure there are spare CPU cores
nvidia-smi                                  # re-check right before launching
export V31_DIRECT_AUTHORIZATION="User confirmed team permission to share occupied GPUs"
./start_worker.sh 4 pilot                   # replace 4 with your GPU index
```

The pilot first prepares fold f2023, which is a long CPU step. It then runs 32 real updates and a 5-session evaluation check. To follow it:

```bash
tail -f logs/pilot-*.log                    # Ctrl+C stops viewing only
cat results/v31_batch1_01/pilots/f2023_tf_joint_s42/timing.json
cat results/v31_batch1_01/pilots/f2023_tf_joint_s42/evaluation_check/timing.json
nvidia-smi -i 4
```

Continue only if the log ends with `Pilot complete.` Look at `peak_gpu_memory_bytes` and `seconds_per_update_including_validation`; V30's full fits ran at about 0.15 s per update.

## 4. Launch the batch (same node)

```bash
./start_worker.sh 4          # worker w4 on GPU 4
./start_worker.sh 5          # worker w5 on GPU 5, if a second GPU is usable
./start_worker.sh 4 w4b      # or a second worker on the same GPU, if it has room
```

Notes:
- Start **3 workers in total**.
- Keep all of them on **this one node**: the task locks only work within a single machine.
- Each launch prints a PID and a log path, and appends a line to `logs/workers.tsv`.
- You can log out; `nohup` keeps the workers running.

## 5. Monitor (log back in to the same node)

```bash
ssh ymz2108@research.gsb.columbia.edu
ssh researchgpu06.gsb.columbia.edu
cd /shared/share_mala/ymz2108/lambda-dt-v31
.venv/bin/python run.py status               # every task: complete / fitted / checkpointed (updates) / not started
cat logs/workers.tsv
ps -u "$(whoami)" -o pid,etime,args | grep "run.py worker"
tail -n 30 logs/worker-w4-*.log
ls results/v31_batch1_01/failures 2>/dev/null   # tracebacks of failed tasks (the worker moves on)
nvidia-smi -i 4
```

`qstat` will not show these jobs, because they are direct runs. Checking a few times a day is enough.

**Stopping or restarting:**
- `./stop_worker.sh w4` stops a worker cleanly: it checkpoints first.
- To resume, re-run the same `./start_worker.sh` command. Completed tasks are verified and skipped, and a partial fit continues from its last checkpoint.
- If a task failed, send me the traceback. After a fix, a fresh worker retries it.
- Never delete `complete.json` files or locks to force a rerun.
- If the code changes, the campaign refuses to mix versions. Change the `campaign` name in `config.json` for a new run.

## 6. Results

The last worker to finish runs `report` and `export` automatically. You can also run them by hand at any time; they include whatever is complete:

```bash
.venv/bin/python run.py export
ls -t exports/ | head -1
```

Download on the **Mac** (new terminal, not inside SSH):

```bash
mkdir -p "$HOME/Downloads/lambda-dt-v31-results"
scp -r "ymz2108@researchfiles.gsb.columbia.edu:/shared/share_mala/ymz2108/lambda-dt-v31/exports/v31_batch1_01_*" "$HOME/Downloads/lambda-dt-v31-results/"
scp "ymz2108@researchfiles.gsb.columbia.edu:/shared/share_mala/ymz2108/lambda-dt-v31/logs/*.log" "$HOME/Downloads/lambda-dt-v31-results/"
```

The export is a few hundred MB at most. It contains:
- **Report CSVs:** `walk_forward.csv`, `controllers.csv`, `lambda_vs_cash.csv`, `calibration.csv`, `rho_vs_slope.csv`, `paired_vs_tf_lambda.csv`, `matched_risk_vs_tf_lambda.csv`, `benchmarks.csv`.
- **Per-task files:** summaries, episodes, daily strategy returns, fit histories and timings.

It omits checkpoints and market data. The daily returns are derived from WRDS data: keep them private.

## Files

| File | Role |
|---|---|
| `config.json` | Folds, arms, λ grid, controllers, costs, V30 location |
| `run.py` | `plan`, `verify`, `status`, `prepare`, `pilot`, `task`, `worker`, `report`, `export` |
| `historical.py` | Fold preparation, variance relabelling, hindsight loss, continuous-calendar rollout, diagnostics |
| `controllers.py` | Online λ / cash controllers with the conformal-decision-theory update |
| `analysis.py` | Metrics, walk-forward report, calibration, guarantee check, bootstrap tests |
| `training.py`, `runtime.py` | V30's resumable training loop and safety layer (locks, checksums, campaign identity) |
| `gpu_status.sh`, `start_worker.sh`, `stop_worker.sh` | GPU survey, launch on one GPU UUID, graceful stop |
| `test_v31.py` | Unit tests (controllers, metrics); not research results |
| `payload/` | Frozen V26/V27 source and the processed data cache, copied from V30 (same checksums) |

## Verified locally before transfer

- **Unit tests:** controllers meet their budgets through a simulated crisis, the breach rate stays at or under α, and metrics and Holm correction are correct.
- **End-to-end smoke run on the real data cache:** prepare, fit and evaluate all 6 arms, then report and export. It used tiny settings (40 stocks, 5 teachers, 8 updates), so its numbers are not results.
- **V30 re-evaluation path:** gives results identical to the fold path for the same checkpoint.
- **Two concurrent workers:** every task ran exactly once, and the fold was prepared once.
- **Pilot command.**
- **Not tested here:** CUDA. The GPU path is V30's unchanged training code, and the pilot is the GPU check.

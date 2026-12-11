# V32 (lean): split run — CBS GPUs for the historical half, this Mac for the simulator half

| Where | Blocks | Tasks | Status / time |
|---|---|---|---|
| **Mac** (`v32/sim/`) | S-D controllability law, S-B λ vs cash, S-A goals, S-F trading costs, S-E λ recovery | 336 small CPU tasks | Already running: 4 low-priority workers, about 1.5 h total |
| **CBS** (`v32/`) | H1 execution rules on 30 V30/V31 checkpoints; B2 controllers and A1 goals (CPU, after H1); D2 horizon-21 fits; H2 cost-aware fits (after their teacher prep) | 136 tasks: 48 fits, 30 inference, 58 CPU | About 5–6 h with 3 workers, 4–4.5 h with 4 (estimate; the pilot measures) |

**Settings:**
- The primary cost is **5 bp per dollar traded**; results are also reported at 0, 2, 10 and 20 bp.
- V30 and V31 checkpoints and prepared folds are only **read**; nothing is written into `lambda-dt-v30` or `lambda-dt-v31`.
- No new data preparation: D2 and H2 reuse V31's prepared folds.

## 1. Mac: upload

```bash
cd "/Users/yaniszaim/Desktop/DT Research/v32"
/opt/anaconda3/bin/python run.py plan | tail -1        # {... } total 136
ssh -o ConnectTimeout=20 ymz2108@research.gsb.columbia.edu 'install -d -m 700 /shared/share_mala/ymz2108/lambda-dt-v32'
rsync -av --chmod=go-rwx --exclude='.venv' --exclude='__pycache__' --exclude='.pytest_cache' \
  --exclude='results' --exclude='logs' --exclude='exports' --exclude='sim' \
  "/Users/yaniszaim/Desktop/DT Research/v32/" \
  ymz2108@researchfiles.gsb.columbia.edu:/shared/share_mala/ymz2108/lambda-dt-v32/
```

## 2. CBS login node: environment, input check, GPU survey

```bash
ssh -o ServerAliveInterval=30 -o ServerAliveCountMax=3 ymz2108@research.gsb.columbia.edu
cd /shared/share_mala/ymz2108/lambda-dt-v32
ln -s /shared/share_mala/ymz2108/lambda-dt-v30/.venv .venv
.venv/bin/python run.py verify       # "Verified 22 payload files." and "V30/V31 inputs: all present."
.venv/bin/python run.py plan | tail -1
chmod +x *.sh
./gpu_status.sh
```

Pick one node with 3–4 GPUs that are idle, or have at least 10 GB free and low utilization. **All workers must run on that one node.**

## 3. GPU node: pilot (about 15 min)

```bash
ssh researchgpu05.gsb.columbia.edu                 # your chosen node
cd /shared/share_mala/ymz2108/lambda-dt-v32
free -g; uptime                                    # ("cores visible: 1" from nproc is the OMP_NUM_THREADS quirk; ignore it)
export V32_DIRECT_AUTHORIZATION="User confirmed team permission to use CBS GPUs"
./start_worker.sh 1 pilot                          # replace 1 with a free GPU index
tail -f logs/pilot-*.log                           # wait for: PILOT PASSED   (Ctrl+C stops viewing only)
```

**What the pilot runs:**
- one H1 inference task;
- the f2017 H2 teacher preparation, a parallel CPU pool of 8 processes;
- short D2 and H2 fits (32 updates each), each with a 5-session evaluation.

**What it gives you:** it checks every new GPU code path on the cluster. Its H1 and H2-prep outputs are kept and reused by the batch.

## 4. Launch the batch (same node, one worker per GPU)

```bash
./start_worker.sh 1          # w1 on GPU 1
./start_worker.sh 4          # w4 on GPU 4
./start_worker.sh 0          # w0 on GPU 0 (and a 4th if one is free)
```

- Each worker runs the plan in this order: H1 → H2 teacher preps → D2 fits → H2 fits → B2/A1 controller and goal replays → benchmarks.
- A task waits until its inputs exist; finished tasks are skipped.
- When the last task finishes, a worker writes the compact export automatically. You can log out at any time.

## 5. Monitor (log in to the same node)

```bash
cd /shared/share_mala/ymz2108/lambda-dt-v32
.venv/bin/python run.py status                     # per-kind counts, tasks running now, failure count
ps -u "$(whoami)" -o pid,etime,args | grep "[r]un.py worker"
tail -n 20 logs/worker-w1-*.log
ls results/v32_hist_01/failures 2>/dev/null        # normally empty; if not, cat the file and send it to me
```

- **Stop a worker cleanly:** `./stop_worker.sh w1`. It sends SIGTERM, then forces the stop after 90 s; checkpoints are kept.
- **Restart:** re-run the same `./start_worker.sh` command.
- **Don't edit any file in this folder after launch.** The campaign refuses to mix code versions.

## 6. When `run.py status` shows 136/136: download (new Mac terminal)

```bash
mkdir -p "/Users/yaniszaim/Desktop/DT Research/lambda-dt-v32-results"
scp -r "ymz2108@researchfiles.gsb.columbia.edu:/shared/share_mala/ymz2108/lambda-dt-v32/exports/v32_hist_01_*" "/Users/yaniszaim/Desktop/DT Research/lambda-dt-v32-results/"
scp "ymz2108@researchfiles.gsb.columbia.edu:/shared/share_mala/ymz2108/lambda-dt-v32/logs/*.log" "/Users/yaniszaim/Desktop/DT Research/lambda-dt-v32-results/"
```

**What the export contains (tens of MB):**
- summaries and daily strategy returns;
- execution-rule and controller results;
- fit histories.

**What it leaves out:**
- per-stock market arrays, target weights and teacher weight files;
- checkpoints.

These stay on CBS. The daily returns are WRDS-derived: keep them private and out of git.

## Mac half (already running)

```bash
cd "/Users/yaniszaim/Desktop/DT Research/v32/sim"
/opt/anaconda3/bin/python run_sim.py status     # 336 tasks
./start_local.sh 4                              # restart (resumes) if the Mac was shut down
```

- **Results:** `v32/sim/results/v32_sim_01/report/`, written automatically when the last task finishes.
- **Resource use:** the workers run single-threaded at nice 10, under `caffeinate -i`.

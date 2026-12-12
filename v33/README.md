# V33: Phases 0–2 on this Mac (CPU only; no CBS needed except one small download)

One campaign, `v33_mac_01`, with 307 tasks. It runs as 5 single-threaded workers at low priority under `caffeinate`, so it uses at most 5 of the 10 cores. A stopped or crashed worker resumes from the last checkpoint.

```bash
cd "/Users/yaniszaim/Desktop/DT Research/v33"
/opt/anaconda3/bin/python run.py status   # progress by task type, running tasks, failures
./stop_local.sh                           # clean stop; checkpoints are kept
./start_local.sh 5                        # (re)start 5 workers; finished work is skipped
tail -f logs/worker-w1-*.log
```

**Don't edit any `.py` file in this folder while the campaign runs.** The campaign signature covers the code and the config, and the workers refuse to mix versions. `report_v33.py` is the only exception.

## Data

Nothing here depends on CBS:
- **Folds:** the four walk-forward folds were rebuilt locally from the same payload data cache and code as V31 (`prep_folds.py` → `results/prep/`).
  - **f2017, f2021, f2023:** bit-identical to V31 (same data signature).
  - **f2019:** identical up to floating-point rounding (`mse_scale` agrees to 8 significant digits).
- **V31 and V32 inputs:** the V31/V32 exports, now in `../results/runs/v31/` and `../results/runs/v32/`, are read-only inputs.

Two inputs arrive later. The tasks that need them simply wait; the workers exit when nothing else is left.

| Waiting task | Needs | How to provide it |
|---|---|---|
| `p0b2_*` (30): exact replays of the corrected controllers on the V30/V31 checkpoints | `cbs_mirror/v32_h1/<source>/{targets,market,complete}.npz/json` | the rsync command below, then `./start_local.sh 1` |
| `p0audit_ciz` (1): CRSP v2 vs legacy returns, 2024 overlap only | `data/wrds_2025/crsp_dsf_v2_sp500_20240101_20251231.parquet` | save `daily` from Untitled-1.ipynb, then `./start_local.sh 1` |

```bash
mkdir -p "/Users/yaniszaim/Desktop/DT Research/cbs_mirror/v32_h1"
rsync -av --prune-empty-dirs --include='*/' --include='targets.npz' --include='market.npz' --include='complete.json' --exclude='*' \
  ymz2108@researchfiles.gsb.columbia.edu:/shared/share_mala/ymz2108/lambda-dt-v32/results/v32_hist_01/h1/ \
  "/Users/yaniszaim/Desktop/DT Research/cbs_mirror/v32_h1/"
```

**2025 is the untouched holdout (Phase 3).** No task reads 2025 returns, and the config validator rejects any fold that tests on 2025.

## What runs

| Phase | Tasks | What |
|---|---|---|
| 0.1 | `p0b2_*` | Controllers without clipping at the safe end, alongside the V32 clipped versions; memoryless daily loss limit; drawdown cushion (trailing one-year peak); volatility-targeting baselines (EWMA, Moreira–Muir) |
| 0.2 | `p0a1_*` | Goal scheduler with interpolated lookup (the `roundup` rows reproduce V32 exactly) |
| 0.4 | `p0select` | Selection protocols: (a) V32; (b) rule on average λ, λ risk-matched to equal weight; (c) expanding pooled rule (no look-ahead); (d) the rule frozen for 2025 |
| 0.5 | `p0audit`, `p0audit_ciz` | CRSP exits inside test windows (delisting exposure) and the CIZ cross-check |
| 1.1 | `p1yubo_*` | Yubo's Q1–Q5 from the rebuilt teacher bank and the V31 joint-model evaluations |
| 1.2 | `p1labels_*`, `p1gate` | Reliability of rtg, atg, prt and vtg on the real teacher bank, and the pre-registered go/no-go for 2.3 |
| 1.3 | inside `p0b2_*` and `p2ctrl_*` | Volatility-targeting baselines at the same budgets |
| 2.1/2.2 | `p2bank_*`, `tf_*`, `p2ctrl_*` | Adjustable-cash teachers (`tf2`) and equal-weight-anchored teachers (`tfa`); learned-cash students (4 folds × 2 seeds); execution rules; controllers |
| 2.3 | `ret_*`, `sim_sd2_*`, `sim_q6_*` | Return-command students (alpha-to-go, planned return-to-go), gated by 1.2; simulator: within-label law and Q6 |
| 2.4 | `p2goals_*` | Goal scheduler: V32 design vs a conservative design (non-overlapping windows), with calibration |
| 2.5 | `h2sprep_*`, `h2s_*` | H2 rescue on f2019 and f2023: smoothed teacher aims, DAgger (3 rounds), turnover controller with a no-trade fallback |
| sim | `sim_sb_*` | S-B rerun with the corrected controller (plus the clipped version for comparison) |

## Outputs

- **Working results:** `results/v33_mac_01/` (licensed-data derived; gitignored).
- **Summary:** when the last runnable task finishes, a worker writes `report/report.md` and `report/summary.json`.
- **Export:** it also exports a compact copy, now in `../results/runs/v33/`. Market arrays, target weights, teacher actions and checkpoints stay in `results/`.
- **Re-running the report:** `python report_v33.py` at any time.

**Paths after the December 2026 clean-up.** The exports and the CBS mirror moved from the repository
root to `../results/runs/` (`v31/`, `v32/`, `v33/`, `cbs_mirror/`). `config.json`, `config_smoke.json`
and `run.py` still name the old root-level folders on purpose: the campaign signature covers these
files, so editing them would stop the finished `v33_mac_01` campaign from resuming. A new campaign
should point to `results/runs/` instead.

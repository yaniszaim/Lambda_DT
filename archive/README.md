# Archive: versions V1–V29

This folder holds the original pipeline and the studies that led to the current design (May–November
2026). It is kept for reference and is not maintained. The current experiments are in `v30_cbs/`
to `v33/`. Each of them carries its own copy of the modules it needs, in `payload/legacy/`.

| Files | What they are |
|---|---|
| `dataset.py`, `features.py`, `strategies.py`, `backtest.py`, `metrics.py`, `decision_transformer.py`, `lambda_decision_transformer.py`, `experiment_config.py`, `experiment_runner.py`, `plots.py`, `utils.py` | First pipeline: data, features, teacher strategies, models and backtests |
| `sp500_crsp.ipynb`, `data_download.py` | Data download: CRSP through WRDS (`data_download.py` also has an early Yahoo Finance path) |
| `masked_full_universe.py` | Full S&P 500 universe with point-in-time membership masks, and the asset-level masked Transformer |
| `DT_model.ipynb`, `lambda_DT_model.ipynb`, `lambda_DT_trajectory_model.ipynb`, `final_main_run.ipynb` | First Decision Transformer and λ-DT runs |
| `frontier_*`, `research_note_frontier_reproduction.ipynb`, `lambda_dt_publication_frontier_v14.ipynb`, `lambda_dt_frontier_transfer_v15.ipynb`, `*heldout_frontier_v18*` | V10–V18: recovering the risk–return frontier with λ |
| `lambda_mechanism_v16`–`v26`, `lambda_dt_mechanism_*.ipynb`, `*training_audit_v24*` | V16–V26: why the model first ignored λ, and how to make λ matter |
| `rtg_*_v26.py`, `lambda_dt_rtg_v26.ipynb`, `lambda_rtg_v27.py`, `joint_evaluation_v27.py`, `lambda_dt_joint_control_v27.ipynb` | V26–V27: return-to-go conditioning |
| `lambda_regimes_v28.py`, `regime_evaluation_v28.py`, `lambda_dt_regime_teacher_v28.ipynb` | V28: market regimes and teachers |
| `controllability_v29.py`, `historical_control_v29.py`, `controlled_market_v29.py`, `lambda_dt_controllability_v29.ipynb` | V29: controllability, and the first market simulator |
| `test_*.py` | Tests for the studies above |
| `requirements.txt`, `v26_base_config.json` | Dependencies and the base configuration |

The scripts and notebooks read `data/` by relative path, so run them from the repository root. Their
outputs went to `data/outputs/`.

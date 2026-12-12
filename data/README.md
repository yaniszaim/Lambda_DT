# Data

The project uses daily CRSP stock data for S&P 500 members, obtained through WRDS. These data are
licensed and cannot be redistributed, so this folder is empty on GitHub. Anyone with WRDS access can
rebuild it. The query that lists S&P 500 members and their returns is in
[`archive/sp500_crsp.ipynb`](../archive/sp500_crsp.ipynb).

The code expects these files:

| Path | Content |
|---|---|
| `raw/wrds_sp500_daily_membership_long.csv` | Daily returns, prices and shares outstanding for every S&P 500 member, 2012–2024, with membership start and end dates |
| `raw/wrds_sp500_daily_raw_all_permnos.csv` | The same daily stock file for every security that was ever a member |
| `processed/full_universe_masked/wrds_sp500_full_masked_compact_20120101_20241231.npz` (+ `_metadata.json`) | Daily return matrix with point-in-time membership masks, built by [`archive/masked_full_universe.py`](../archive/masked_full_universe.py). This is the input of the V30–V33 experiments. |
| `wrds_2025/` | The 2024–2025 extract reserved for the final held-out test of 2025 |

Each experiment folder works from its own copy of the processed matrix, in `payload/inputs/`. That copy is git-ignored as well.

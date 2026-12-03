# Data

The notebooks use two CSV files from the Kaggle dataset
[MLB Pitcher Arsenal 2020-2025](https://www.kaggle.com/datasets/yasunorim/mlb-pitcher-arsenal-2020-2025)
(`yasunorim/mlb-pitcher-arsenal-2020-2025`), built from Baseball Savant / Statcast leaderboards.

| File | Rows | One row per | Used in |
|---|---|---|---|
| `pitcher_arsenal_wide.csv` | ~5,700 | pitcher and season (12 pitch types × 10 metrics side by side) | P1, P2, P4 (Savant arm angle) |
| `pitcher_arsenal.csv` | ~25,000 | pitch type, pitcher and season (long format) | P3, P4, P5 |

**You normally do not need to do anything.** `pitching_utils.find_csv()` looks for each file in this
folder first and, if it is missing, downloads the dataset from Kaggle with `kagglehub` (public dataset,
no API key needed).

If the download does not work (e.g. no internet access), download the two CSV files from the Kaggle
page above and put them in this `data/` folder. The CSV files are listed in `.gitignore`, so they are
not committed to the repository.

# CS 133 Project: What Makes a Pitch Successful?

**MLB Pitching Stats Group**: Jonah Wong (016950128) and Ethan Nepo (016868228)

We use Statcast pitch-arsenal data for every MLB pitcher from 2020 to 2026 to find out which physical
traits of a pitch (velocity, spin, movement, arm angle) go with missing bats, and we build a
machine-learning model that predicts a pitch's **whiff %** from those traits.

## Repository structure

```
CS133_Project/
├── README.md                     <- this file: setup and how to run
├── requirements.txt              <- Python packages needed
├── pitching_utils.py             <- shared module: data loading, cleaning, feature engineering
├── data/
│   └── README.md                 <- where the CSV files come from (downloaded automatically)
├── P1_initial_exploration.ipynb  <- data background, missing values, data types, first plots
├── P2_EDA_questions.ipynb        <- filtering, scatter, distribution and interactive line plot
├── P3_interactive.ipynb          <- interactive plots, choropleth plan, Panel dashboard
├── P4_proposal_EDA.ipynb         <- the 5 EDA questions from our proposal (violin, heatmap, hexbin, pair, box)
└── P5_ML_whiff_model.ipynb       <- machine learning: predicting whiff % (4 models + 2 baselines)
```

The notebooks are numbered in the order they were built and can be run in any order. All of them
import `pitching_utils.py`, so the data is loaded and cleaned the same way everywhere.

## Setup

### Option A: run locally (recommended)

Requires Python 3.10 or newer.

```bash
# 1. Get the code
git clone https://github.com/jonahwongg/CS133_Project.git
cd CS133_Project

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

# 3. Install the dependencies
pip install -r requirements.txt

# 4. Start Jupyter and open any notebook
jupyter lab
```

### Option B: Google Colab

Open a notebook in Colab (File → Open notebook → GitHub → paste the repository URL) and choose
**Runtime → Run all**. The first cell of each notebook clones this repository so that
`pitching_utils.py` can be imported. Colab already has most packages; if one is missing, run
`!pip install panel geopy kagglehub` in a cell.

### Data

Nothing to download by hand: the first time a notebook runs, `pitching_utils.find_csv()` downloads the
[Kaggle dataset](https://www.kaggle.com/datasets/yasunorim/mlb-pitcher-arsenal-2020-2025) with
`kagglehub` (public, no API key). Without internet access, download `pitcher_arsenal.csv` and
`pitcher_arsenal_wide.csv` from Kaggle and put them in `data/`. See [`data/README.md`](data/README.md).

## How to run each part

| Part | Notebook | Run time | Notes |
|---|---|---|---|
| Data exploration | P1, P2, P4 | < 1 min each | Static seaborn plots; P2 Q5 is an interactive plotly chart. |
| Interactive component | P3 | < 1 min | Widgets respond only while the notebook's kernel is running. |
| Machine learning | P5 | about 2-3 min | Hyperparameter tuning with 5-fold cross-validation (the random forest takes the longest). |

### Running the dashboard as a web app

The Panel dashboard at the end of P3 can also be served as a standalone web page:

```bash
panel serve P3_interactive.ipynb --show
```

This opens the *Pitch Arsenal Explorer* in your browser. Pick a pitch type, a metric, a plot type
and filters; the **Download plot (.html)** button saves the current plot as an interactive HTML file.

## Methods in brief

**Data cleaning** (`pitching_utils.clean_long`): remove duplicates, set data types, and keep missing
outcome stats as missing (not 0), since they mean the pitch never ended a plate appearance. We also
derive throwing hand (from release side), an arm-slot estimate (angle of the release point), and
hand-adjusted horizontal break. Rate stats are only analyzed for pitches thrown 100+ times in a season.

**Machine learning** (P5):
- **Target:** whiff % of a pitch type in a season.
- **Features:** speed, spin, movement, release point and arm slot, the pitch's gaps from the pitcher's
  own fastball, usage %, pitch type and hand. Other outcome columns are excluded to prevent leakage.
  Usage % is included as a repertoire/deployment signal for prediction, not as a physical trait or a
  causal explanation of whiff rate.
- **Split:** A fixed 80/20 pitcher-level split, so no pitcher appears in both sets.
- **Pipeline:** median imputation + scaling for numbers, one-hot encoding for categories.
- **Models and selection:** Ridge regression, random forest and gradient boosting are compared across
  two feature setups over the same full-pitch population. Five-fold `GroupKFold` cross-validation
  on training pitchers tunes Ridge's penalty and ranks each setup/model by mean pitch-weighted
  RMSE; only the winner is scored on the test set. Partial-family scores are not compared with
  all-pitch scores, and the same pitcher-level split is reused throughout P5.
- **Baselines:** Training-pitch-weighted league-average and pitch-type-average whiff %.
- **Metrics:** Pitch-weighted RMSE (main), MAE and R².

## Main results

- Splitters, sliders and sweepers miss the most bats (median whiff % about 32-34%), sinkers the fewest
  (about 14%), with large differences between pitchers (P4, Q1).
- A slider's **speed gap from the pitcher's own fastball** predicts its whiff % better than any of its
  raw traits (P4, Q2).
- Higher arm angles give four-seamers more vertical "ride" (r = 0.67 with Savant's arm angle), but low-angle fastballs still get more whiffs (P4, Q3).
- P5 selects the feature setup and model using training-only grouped cross-validation,
  then reports the winner's held-out test scores beside both baseline rows. Re-run the notebook to
  refresh those scores after changes to the selection procedure.

## Data source

Baseball Savant (MLB Advanced Media / Statcast) leaderboards, compiled on Kaggle by `yasunorim`:
<https://www.kaggle.com/datasets/yasunorim/mlb-pitcher-arsenal-2020-2025>.

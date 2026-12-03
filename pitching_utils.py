"""Shared data helpers for the CS 133 MLB pitching project.

Every notebook in this repository imports from this module, so the data is
loaded, cleaned and transformed the same way everywhere.

The module is split into four parts:

1. Constants: dataset names, pitch-type lists and plot colors.
2. Loading: find the CSV locally or download it from Kaggle.
3. Cleaning and feature engineering for the long file (``pitcher_arsenal.csv``),
   which has one row per pitch type, per pitcher, per season.
4. Small calculation helpers used by several notebooks.

Example
-------
>>> from pitching_utils import load_long, clean_long, filter_reliable
>>> df = clean_long(load_long())
>>> sliders = filter_reliable(df, pitch_types=['Slider'])
"""

from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Constants
# ---------------------------------------------------------------------------

#: Kaggle dataset that holds both CSV files.
KAGGLE_DATASET = "yasunorim/mlb-pitcher-arsenal-2020-2025"
#: Long format: one row per pitch type, per pitcher, per season.
LONG_FILE = "pitcher_arsenal.csv"
#: Wide format: one row per pitcher, per season (used in P1 and P2).
WIDE_FILE = "pitcher_arsenal_wide.csv"

#: Folders searched (in order) before downloading from Kaggle.
SEARCH_DIRS = [
    Path("data"),
    Path("."),
    Path("/content"),                 # file uploaded to Google Colab
    Path("/content/drive/MyDrive"),   # file in Google Drive (mounted in Colab)
]

#: The 8 common pitch types. Slurve, forkball, screwball and knuckleball are
#: together under 1% of rows, too rare to analyze on their own.
MAIN_PITCHES = ["4-Seam Fastball", "Sinker", "Cutter", "Slider", "Sweeper",
                "Curveball", "Changeup", "Split-Finger"]

#: Broad pitch families used for coloring plots.
PITCH_GROUP = {
    "4-Seam Fastball": "Fastball", "Sinker": "Fastball", "Cutter": "Fastball",
    "Slider": "Breaking ball", "Sweeper": "Breaking ball", "Curveball": "Breaking ball",
    "Changeup": "Offspeed", "Split-Finger": "Offspeed",
}

#: Pitch-type prefixes used in the wide file's column names (e.g. ``ff_whiff_pct``).
WIDE_PITCH_CODES = {
    "ff": "Four-seam", "si": "Sinker", "fc": "Cutter", "sl": "Slider", "st": "Sweeper",
    "sv": "Slurve", "cu": "Curveball", "ch": "Changeup", "fs": "Splitter",
    "fo": "Forkball", "sc": "Screwball", "kn": "Knuckleball",
}

#: Outcome columns (results of the pitch). These must never be used as model
#: inputs when predicting another outcome, because they are measured at the
#: same time as the target (data leakage).
OUTCOME_COLS = ["pa", "run_value", "run_value_exact", "run_value_per_100", "whiff_pct",
                "k_pct", "put_away_pct", "ba", "xba", "slg", "xslg", "woba", "xwoba",
                "hard_hit_pct", "launch_angle_avg", "exit_velocity_avg", "barrel_pct"]

#: Colorblind-safe colors used consistently across notebooks.
HAND_COLORS = {"R": "#257de0", "L": "#f47230"}
GROUP_COLORS = {"Fastball": "#257de0", "Breaking ball": "#f47230", "Offspeed": "#00b894"}


# ---------------------------------------------------------------------------
# 2. Loading
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def _download_dataset() -> Path:
    """Download the shared Kaggle dataset once per Python process."""
    import kagglehub
    return Path(kagglehub.dataset_download(KAGGLE_DATASET))


def find_csv(filename: str) -> str:
    """Return a path to ``filename``, downloading the dataset if needed.

    The folders in :data:`SEARCH_DIRS` are checked first. If the file is not
    found, the dataset is downloaded from Kaggle with ``kagglehub`` (public
    dataset, so no API key is needed).

    Parameters
    ----------
    filename : str
        Name of the CSV file, e.g. ``"pitcher_arsenal.csv"``.

    Returns
    -------
    str
        Path to the CSV file.

    Raises
    ------
    FileNotFoundError
        If the file is not found locally and cannot be downloaded.
    """
    for folder in SEARCH_DIRS:
        candidate = folder / filename
        if candidate.exists():
            return str(candidate)

    try:
        folder = _download_dataset()
        candidate = Path(folder) / filename
        if candidate.exists():
            return str(candidate)
    except Exception as err:  # no internet, blocked host, package missing, ...
        print(f"Kaggle download failed: {err}")

    raise FileNotFoundError(
        f"Could not find {filename}. Download it from "
        f"https://www.kaggle.com/datasets/{KAGGLE_DATASET} and put it in the data/ folder.")


def load_long() -> pd.DataFrame:
    """Load the raw long-format file (one row per pitch type, pitcher and season)."""
    return pd.read_csv(find_csv(LONG_FILE))


def load_wide() -> pd.DataFrame:
    """Load the raw wide-format file (one row per pitcher and season)."""
    return pd.read_csv(find_csv(WIDE_FILE))


# ---------------------------------------------------------------------------
# 3. Cleaning and feature engineering (long file)
# ---------------------------------------------------------------------------

def infer_hand(raw: pd.DataFrame) -> pd.Series:
    """Infer each pitcher's throwing hand from his release point.

    ``release_x`` is measured from the catcher's point of view, so a
    left-hander releases the ball on the positive side and a right-hander on
    the negative side. We use the median over all of a pitcher's pitches and
    seasons, which is robust to an odd pitch or two.

    Parameters
    ----------
    raw : DataFrame
        Long-format data with ``pitcher_id`` and ``release_x`` columns.

    Returns
    -------
    Series
        ``'L'`` or ``'R'`` for each ``pitcher_id`` (the Series index).
    """
    median_side = raw.groupby("pitcher_id")["release_x"].median()
    return pd.Series(np.where(median_side > 0, "L", "R"), index=median_side.index, name="hand")


def clean_long(raw: pd.DataFrame) -> pd.DataFrame:
    """Clean the long-format data and add the derived columns used in the project.

    Cleaning steps
    --------------
    * Drop exact duplicate rows and duplicate (pitcher, season, pitch type) keys.
    * Strip whitespace from text columns and set clear data types
      (``season`` as int, ``in_arsenal_stats`` as bool).
    * Outcome stats (whiff %, xwOBA, ...) are missing when a pitch never ended a
      plate appearance (``in_arsenal_stats`` is False). These rows are kept here,
      but :func:`filter_reliable` drops them before any rate is analyzed.
      Missing values are *not* filled with 0, because 0% whiff would be wrong.

    Derived columns
    ---------------
    hand : 'L' or 'R', inferred from release point (see :func:`infer_hand`).
    arm_slot : estimated arm angle in degrees, ``atan2(release_z, |release_x|)``.
        Higher = more over the top, lower = more sidearm.
    hb_arm : horizontal break in inches, positive = toward the throwing-arm side
        for both hands (raw ``break_x`` has opposite signs for L and R).
    hb_glove : ``-hb_arm``, positive = toward the glove side (useful for sliders).
    pitcher : display name, e.g. "Gerrit Cole" instead of "Cole, Gerrit".
    pitch_group : Fastball / Breaking ball / Offspeed (NaN for rare pitch types).

    Parameters
    ----------
    raw : DataFrame
        Output of :func:`load_long`.

    Returns
    -------
    DataFrame
        A cleaned copy; the input is not modified.
    """
    df = raw.drop_duplicates().copy()
    df = df.drop_duplicates(subset=["pitcher_id", "season", "pitch_type"], keep="first")

    # Consistent text and data types
    for col in ["player_name", "team", "pitch_type", "pitch_name"]:
        df[col] = df[col].astype(str).str.strip()
    df["season"] = df["season"].astype(int)
    df["in_arsenal_stats"] = df["in_arsenal_stats"].astype(bool)

    # Derived columns
    df["hand"] = df["pitcher_id"].map(infer_hand(df))
    df["arm_slot"] = np.degrees(np.arctan2(df["release_z"], df["release_x"].abs()))
    df["hb_arm"] = np.where(df["hand"] == "L", df["break_x"], -df["break_x"])
    df["hb_glove"] = -df["hb_arm"]
    df["pitcher"] = df["player_name"].str.split(", ").str[::-1].str.join(" ")
    df["pitch_group"] = df["pitch_name"].map(PITCH_GROUP)
    return df.reset_index(drop=True)


def filter_reliable(df: pd.DataFrame, min_pitches: int = 100,
                    pitch_types: list[str] | None = None,
                    require: str | list[str] = "whiff_pct") -> pd.DataFrame:
    """Keep rows with a large enough sample for rate stats to be meaningful.

    Rates such as whiff % swing wildly for a pitch thrown only a few times, so
    most analyses keep pitches thrown at least ``min_pitches`` times in a season.

    Parameters
    ----------
    df : DataFrame
        Cleaned long-format data (output of :func:`clean_long`).
    min_pitches : int, default 100
        Minimum number of times the pitch was thrown in the season.
    pitch_types : list of str, optional
        Pitch names to keep. Defaults to :data:`MAIN_PITCHES`.
    require : str or list of str, default "whiff_pct"
        Column(s) that must be non-missing.

    Returns
    -------
    DataFrame
        Filtered copy.
    """
    pitch_types = MAIN_PITCHES if pitch_types is None else pitch_types
    require = [require] if isinstance(require, str) else list(require)
    keep = (df["pitches"] >= min_pitches) & df["pitch_name"].isin(pitch_types)
    return df[keep].dropna(subset=require).copy()


def primary_fastball(df: pd.DataFrame) -> pd.DataFrame:
    """Return each pitcher-season's primary fastball (the four-seamer or sinker he threw most).

    Parameters
    ----------
    df : DataFrame
        Cleaned long-format data (all pitch types, before filtering).

    Returns
    -------
    DataFrame
        Indexed by (``pitcher_id``, ``season``) with columns ``fb_avg_speed``,
        ``fb_break_z_induced`` and ``fb_hb_arm``.
    """
    fastballs = df[df["pitch_type"].isin(["FF", "SI"])]
    top = (fastballs.sort_values("pitches", ascending=False)
                    .drop_duplicates(["pitcher_id", "season"]))
    cols = ["avg_speed", "break_z_induced", "hb_arm"]
    return top.set_index(["pitcher_id", "season"])[cols].add_prefix("fb_")


def add_fastball_gaps(rows: pd.DataFrame, full: pd.DataFrame) -> pd.DataFrame:
    """Add each pitch's difference from the pitcher's own primary fastball.

    Off-speed and breaking pitches work partly by looking like the fastball and
    then differing from it, so these "gap" features measure that contrast.

    New columns
    -----------
    speed_gap : mph slower than the primary fastball.
    ivb_gap : inches more drop (less induced vertical break) than the fastball.
    hb_gap : inches more glove-side movement than the fastball.

    For the primary fastball itself every gap is 0. A pitcher-season with no
    four-seamer or sinker gets NaN (handled later by imputation).

    Parameters
    ----------
    rows : DataFrame
        Rows to add the columns to (e.g. a filtered subset).
    full : DataFrame
        Cleaned data with *all* pitch types, used to find each primary fastball.

    Returns
    -------
    DataFrame
        Copy of ``rows`` with the three gap columns added.
    """
    out = rows.join(primary_fastball(full), on=["pitcher_id", "season"])
    out["speed_gap"] = out["fb_avg_speed"] - out["avg_speed"]
    out["ivb_gap"] = out["fb_break_z_induced"] - out["break_z_induced"]
    out["hb_gap"] = out["fb_hb_arm"] - out["hb_arm"]
    return out.drop(columns=["fb_avg_speed", "fb_break_z_induced", "fb_hb_arm"])


def add_savant_arm_angle(rows: pd.DataFrame, wide: pd.DataFrame) -> pd.DataFrame:
    """Attach Baseball Savant's measured ``arm_angle`` (from the wide file) to long-format rows.

    Savant's arm angle is measured from the shoulder and is more accurate than our
    ``arm_slot`` estimate, but it is only available for about a third of
    pitcher-seasons. Rows without it get NaN.

    Parameters
    ----------
    rows : DataFrame
        Long-format rows with ``pitcher_id`` and ``season``.
    wide : DataFrame
        Output of :func:`load_wide`.

    Returns
    -------
    DataFrame
        Copy of ``rows`` with an ``arm_angle`` column (degrees).
    """
    angles = wide[["pitcher_id", "season", "arm_angle"]].drop_duplicates(["pitcher_id", "season"])
    return rows.merge(angles, on=["pitcher_id", "season"], how="left", validate="many_to_one")


# ---------------------------------------------------------------------------
# 4. Calculation helpers
# ---------------------------------------------------------------------------

def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    """Weighted average that ignores rows where either value or weight is missing.

    Used for "pitch-weighted" averages, so that a pitch thrown 1,500 times
    counts more than one thrown 100 times.

    Returns NaN if no rows are left.
    """
    mask = values.notna() & weights.notna() & (weights > 0)
    if not mask.any():
        return float("nan")
    return float(np.average(values[mask], weights=weights[mask]))


def in_colab() -> bool:
    """Return True when running inside Google Colab."""
    return "COLAB_RELEASE_TAG" in os.environ or "google.colab" in sys.modules

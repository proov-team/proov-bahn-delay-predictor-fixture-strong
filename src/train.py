"""TRAIN: fit a classifier on a TIME-ORDERED split and prove it beats a baseline.

Stage 3 of the pipeline, and the core of the challenge. The only honest split here is
CHRONOLOGICAL: sort by date, train on the earlier period, test on the later period. A
random train_test_split would let the model train on rows from after the test period and
evaluate on rows from before it, silently leaking the future into training. We reject that
explicitly (see docs/FINDINGS_AND_DECISIONS.md, section 3, for the agent's first draft that
did exactly this and how it was caught).

This mirrors how the model will actually be used: predicting tomorrow's trains from
yesterday's history, never the other way around.
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"

TEST_FRACTION = 0.2  # last 20% of the date range, by time, is held out
RANDOM_STATE = 42


def load_features() -> pd.DataFrame:
    """Load the feature matrix written by features.py. Must retain a date column."""
    return pd.read_csv(PROCESSED_DIR / "features.csv", parse_dates=["date"])


def time_ordered_split(df: pd.DataFrame, date_col: str = "date", test_fraction: float = TEST_FRACTION):
    """Split chronologically: earlier dates train, later dates test.

    Sorts by date_col, cuts a wall at the (1 - test_fraction) quantile of the UNIQUE dates
    (not row order, since some dates have more trains than others), and holds out every row
    on or after that wall as the test set. No shuffling, no random_state on the split
    itself: the wall is a deterministic function of the date range.

    Returns:
        (train_df, test_df)
    """
    sorted_df = df.sort_values(date_col).reset_index(drop=True)
    unique_dates = sorted_df[date_col].drop_duplicates().sort_values().reset_index(drop=True)

    wall_idx = int(len(unique_dates) * (1 - test_fraction))
    wall_idx = min(max(wall_idx, 1), len(unique_dates) - 1)  # keep both splits non-empty
    wall_date = unique_dates.iloc[wall_idx]

    train_df = sorted_df[sorted_df[date_col] < wall_date].reset_index(drop=True)
    test_df = sorted_df[sorted_df[date_col] >= wall_date].reset_index(drop=True)

    print(
        f"Time-ordered split: wall at {wall_date.date()} | "
        f"train {len(train_df)} rows ({train_df[date_col].min().date()} .. "
        f"{train_df[date_col].max().date()}) | "
        f"test {len(test_df)} rows ({test_df[date_col].min().date()} .. "
        f"{test_df[date_col].max().date()})"
    )
    return train_df, test_df


def baseline_accuracy(y: pd.Series) -> float:
    """The 'always predict on-time' baseline: the bar the real model must beat."""
    return float((~y.astype(bool)).mean())


def fit_classifier(X_train: pd.DataFrame, y_train: pd.Series):
    """Fit a RandomForestClassifier on the TRAIN split only.

    class_weight="balanced" is a deliberate choice, not the default: with only ~10% of
    trains actually late, an unweighted classifier at the default 0.5 threshold learns to
    just predict "on time" for everything (recall 0 on "late", the accuracy-trap outcome
    the whole brief warns about). Balancing the class weight is this repo's warn-early
    stance: it costs accuracy (see models/RESULTS.md and docs/FINDINGS_AND_DECISIONS.md
    section 1 for exactly what that costs the commuter), in exchange for actually catching
    a meaningful share of late trains instead of catching none.

    max_depth=10 / min_samples_leaf=10 also keep the persisted model small (a few MB, not
    the ~100MB an unbounded 300-tree forest produces on this many rows): models/README.md
    asks for a small, git-trackable artifact, not the biggest number of trees that fits.
    """
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    return model


if __name__ == "__main__":
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    features = load_features()
    train_df, test_df = time_ordered_split(features)

    y_train = train_df["late_gt_5"]
    X_train = train_df.drop(columns=["late_gt_5", "date"], errors="ignore")

    print(f"Baseline ('always on-time') accuracy: {baseline_accuracy(train_df['late_gt_5']):.1%}")

    model = fit_classifier(X_train, y_train)
    joblib.dump(model, MODELS_DIR / "late_predictor.joblib")
    print(f"Trained model saved to {MODELS_DIR / 'late_predictor.joblib'}")
    print("Run `python -m src.evaluate` next for the honest test-set numbers.")

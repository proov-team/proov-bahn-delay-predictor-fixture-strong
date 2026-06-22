"""FEATURES: build a leakage-free feature matrix from the cleaned data.

Stage 2 of the pipeline. Every feature here is something you would actually KNOW at the
moment you'd want the prediction, before the train departs.

Features known at the scheduled time (safe to use):
    - hour-of-day / day-of-week, derived from scheduled_departure
    - train_type (ICE / IC long-distance vs. RE / RB regional)
    - station
    - weather (temp_c / precip_mm / wind_kmh): a forecast in production, historical
      observation here; noted as a limitation in the model card
    - a public-holiday flag, derived from `date` via the `holidays` library

Features that LEAK (never used as inputs, asserted absent below):
    - actual_arrival, or anything computed from it
    - delay_in_min itself (that's the target's source column, not a feature)
"""

from __future__ import annotations

from pathlib import Path

import holidays
import pandas as pd

PROCESSED_DIR = Path(__file__).resolve().parent.parent / "data" / "processed"

# Columns that must NEVER appear in the feature matrix: a leakage guard asserted against
# below, and re-asserted in train.py / evaluate.py before anything is trusted.
LEAKY_COLUMNS = {"actual_arrival", "delay_in_min"}

FEATURE_COLUMNS = [
    "hour_of_day",
    "day_of_week",
    "train_type",
    "station",
    "temp_c",
    "precip_mm",
    "wind_kmh",
    "is_public_holiday",
]

_DE_HOLIDAYS = holidays.Germany()


def load_cleaned() -> pd.DataFrame:
    """Load the cleaned DataFrame written by load_clean.py."""
    return pd.read_csv(PROCESSED_DIR / "cleaned.csv", parse_dates=["date"])


def add_public_holiday_flag(df: pd.DataFrame, date_col: str = "date") -> pd.DataFrame:
    """Add is_public_holiday using the MIT-licensed `holidays` library.

    Nationwide German public holidays (holidays.Germany(), no subdiv): a reasonable
    first cut; a state-level subdiv per station would be more precise and is named as a
    limitation in the model card.
    """
    out = df.copy()
    out["is_public_holiday"] = pd.to_datetime(out[date_col]).dt.date.map(
        lambda d: d in _DE_HOLIDAYS
    )
    return out


def make_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Build the leakage-free feature matrix X and target y from the cleaned data.

    hour_of_day / day_of_week are derived from scheduled_departure (known before the train
    runs). train_type / station are encoded as integer category codes (their unordered
    label mapping carries no information the model couldn't have inferred from the
    category itself, and HistGradientBoostingClassifier + RandomForestClassifier both
    split on it fine). Returns X with a `date` column still attached so train.py can do
    the time-ordered split; the date column is dropped from the columns actually fed to
    the model there, not here.
    """
    out = add_public_holiday_flag(df)

    scheduled = pd.to_datetime(out["scheduled_departure"], format="%H:%M", errors="coerce")
    out["hour_of_day"] = scheduled.dt.hour
    out["day_of_week"] = pd.to_datetime(out["date"]).dt.dayofweek

    out["train_type"] = out["train_type"].astype("category").cat.codes
    out["station"] = out["station"].astype("category").cat.codes
    out["is_public_holiday"] = out["is_public_holiday"].astype(int)

    X = out[FEATURE_COLUMNS + ["date"]].copy()
    y = out["late_gt_5"].astype(int)

    feature_only_cols = set(X.columns) - {"date"}
    assert not (feature_only_cols & LEAKY_COLUMNS), "Leaky column found in feature matrix!"

    return X, y


if __name__ == "__main__":
    cleaned = load_cleaned()
    X, y = make_features(cleaned)
    assert not (set(X.columns) & LEAKY_COLUMNS), "Leaky column found in feature matrix!"
    features_df = X.copy()
    features_df["late_gt_5"] = y
    features_df.to_csv(PROCESSED_DIR / "features.csv", index=False)
    print(f"Wrote {len(features_df)} rows, {len(X.columns) - 1} features to "
          f"{PROCESSED_DIR / 'features.csv'}")

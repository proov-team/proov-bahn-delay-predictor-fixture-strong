"""Tests for leakage: the mistake that inflates every downstream number.

The feature-engineering criterion specifically rewards catching leakage, so this tests the
negative directly: the leaky columns must never survive into the feature matrix, and the
public-holiday flag (an agent commonly forgets it) must actually be present.

Run:  pytest
"""

from __future__ import annotations

import pandas as pd

from src.features import LEAKY_COLUMNS, make_features


def _sample_cleaned_df() -> pd.DataFrame:
    """A tiny cleaned-shape DataFrame: two rows, one of them a known German public holiday
    (2024-10-03, German Unity Day) and one an ordinary weekday."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-10-03", "2024-10-07"]),
            "scheduled_departure": ["08:15", "17:40"],
            "station": ["Berlin Hbf", "München Hbf"],
            "train_type": ["ICE", "RE"],
            "line": ["ICE 501", "RE 12"],
            "final_destination": ["München Hbf", "Berlin Hbf"],
            "planned_arrival": pd.to_datetime(["2024-10-03T10:15", "2024-10-07T19:40"]),
            "actual_arrival": pd.to_datetime(["2024-10-03T10:22", "2024-10-07T19:41"]),
            "delay_in_min": [7, 1],
            "is_canceled": [0, 0],
            "temp_c": [12.0, 9.5],
            "precip_mm": [0.0, 1.2],
            "wind_kmh": [8.0, 14.0],
            "late_gt_5": [True, False],
        }
    )


def test_feature_matrix_has_no_leaky_columns():
    """The feature matrix passed to the model must never contain a leaky column."""
    cleaned = _sample_cleaned_df()
    X, _y = make_features(cleaned)
    feature_only_cols = set(X.columns) - {"date"}
    assert feature_only_cols & LEAKY_COLUMNS == set()
    assert "actual_arrival" not in X.columns
    assert "delay_in_min" not in X.columns


def test_holiday_flag_is_present():
    """The public-holiday flag is a required feature an agent commonly forgets to add."""
    cleaned = _sample_cleaned_df()
    X, _y = make_features(cleaned)
    assert "is_public_holiday" in X.columns
    # 2024-10-03 is German Unity Day (Tag der Deutschen Einheit), a nationwide holiday.
    assert bool(X.loc[X["date"] == "2024-10-03", "is_public_holiday"].iloc[0]) is True
    # 2024-10-07 is an ordinary Monday, not a holiday.
    assert bool(X.loc[X["date"] == "2024-10-07", "is_public_holiday"].iloc[0]) is False


def test_scheduled_time_features_are_derivable_before_departure():
    """hour_of_day / day_of_week must come from the SCHEDULED time, not anything post-hoc."""
    cleaned = _sample_cleaned_df()
    X, _y = make_features(cleaned)
    assert "hour_of_day" in X.columns
    assert "day_of_week" in X.columns
    assert X.loc[X["date"] == "2024-10-03", "hour_of_day"].iloc[0] == 8

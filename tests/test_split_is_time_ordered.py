"""Tests for the train/test split: a random split is the second common mistake.

The model-quality criterion is a HARD GATE on a time-ordered split, so this is tested
explicitly, not just eyeballed once. This is also the exact mistake the AI agent's first
draft made on this repo (see docs/FINDINGS_AND_DECISIONS.md, section 3): it proposed
sklearn's train_test_split(shuffle=True) here, which was caught in review and replaced with
time_ordered_split before any number was trusted.

Run:  pytest
"""

from __future__ import annotations

import pandas as pd

from src.train import time_ordered_split


def _sample_features_df(n_days: int = 20) -> pd.DataFrame:
    dates = pd.date_range("2025-09-01", periods=n_days, freq="D")
    return pd.DataFrame(
        {
            "date": dates,
            "hour_of_day": range(n_days),
            "day_of_week": [d.dayofweek for d in dates],
            "train_type": [0] * n_days,
            "station": [1] * n_days,
            "temp_c": [10.0] * n_days,
            "precip_mm": [0.0] * n_days,
            "wind_kmh": [5.0] * n_days,
            "is_public_holiday": [0] * n_days,
            "late_gt_5": [i % 3 == 0 for i in range(n_days)],
        }
    )


def test_train_dates_all_precede_test_dates():
    """Every date in the train split must be <= every date in the test split."""
    df = _sample_features_df()
    train_df, test_df = time_ordered_split(df)
    assert train_df["date"].max() <= test_df["date"].min()


def test_split_is_not_shuffled():
    """The split must not be a random sample: no date from the test period leaks into train."""
    df = _sample_features_df()
    train_df, test_df = time_ordered_split(df)

    train_dates = set(train_df["date"])
    test_dates = set(test_df["date"])
    assert train_dates.isdisjoint(test_dates)

    # The test set must be the END of the date range, not a random subset.
    assert test_df["date"].min() > train_df["date"].min()
    assert test_df["date"].max() == df["date"].max()


def test_split_is_roughly_80_20():
    """The wall lands near the requested test_fraction of the date range."""
    df = _sample_features_df(n_days=100)
    train_df, test_df = time_ordered_split(df, test_fraction=0.2)
    assert 0.7 <= len(train_df) / len(df) <= 0.85
    assert 0.15 <= len(test_df) / len(df) <= 0.3


def test_both_splits_are_non_empty():
    df = _sample_features_df(n_days=10)
    train_df, test_df = time_ordered_split(df)
    assert len(train_df) > 0
    assert len(test_df) > 0

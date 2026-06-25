"""Tests for the target rule: late_gt_5 = delay_in_min > 5, the 5-minute edge case, and
honest cancellation handling.

Deutsche Bahn counts anything under 6 minutes as on time, so the correct rule is strictly
greater than 5: a 5-minute-late train is on time, a 6-minute-late train is late. An
off-by-one here (`>= 5` or `> 6`) quietly shifts the whole class balance. Cancellations must
be dropped from the target, never counted as on-time (a cancelled train has no
delay_in_min, so treating the gap as 0 minutes is a silent lie about performance).

Run:  pytest
"""

from __future__ import annotations

import pandas as pd

from src.load_clean import LATE_THRESHOLD_MIN, clean


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2025-09-01", "2025-09-01", "2025-09-02", "2025-09-02"]),
            "scheduled_departure": ["08:00", "09:00", "10:00", "11:00"],
            "station": ["Berlin Hbf"] * 4,
            "train_type": ["ICE", "RE", "IC", "RB"],
            "line": ["ICE 501", "RE 12", "IC 200", "RB 8"],
            "final_destination": ["München Hbf"] * 4,
            "planned_arrival": pd.to_datetime(
                ["2025-09-01T10:00", "2025-09-01T11:00", "2025-09-02T12:00", "2025-09-02T13:00"]
            ),
            "actual_arrival": pd.to_datetime(
                ["2025-09-01T10:05", "2025-09-01T11:06", pd.NaT, "2025-09-02T13:00"]
            ),
            "delay_in_min": [5, 6, None, 0],
            "is_canceled": [0, 0, 1, 0],
            "temp_c": [15.0, 15.0, 16.0, 16.0],
            "precip_mm": [0.0, 0.0, 2.0, 2.0],
            "wind_kmh": [10.0, 10.0, 12.0, 12.0],
        }
    )


def test_late_threshold_constant_is_five():
    assert LATE_THRESHOLD_MIN == 5


def test_five_minutes_late_is_on_time():
    """delay_in_min == 5 must be on-time (late_gt_5 is False): the strict '> 5' edge."""
    cleaned = clean(_sample_raw_df())
    row = cleaned.loc[cleaned["delay_in_min"] == 5]
    assert len(row) == 1
    assert bool(row["late_gt_5"].iloc[0]) is False


def test_six_minutes_late_is_late():
    """delay_in_min == 6 must be late (late_gt_5 is True): rejects an off-by-one '> 6' rule."""
    cleaned = clean(_sample_raw_df())
    row = cleaned.loc[cleaned["delay_in_min"] == 6]
    assert len(row) == 1
    assert bool(row["late_gt_5"].iloc[0]) is True


def test_cancellations_are_dropped_not_counted_as_on_time():
    """A cancelled train (is_canceled=1, delay_in_min=NaN) must be excluded from the target,
    never silently counted as on-time."""
    raw = _sample_raw_df()
    n_canceled_in_raw = int(raw["is_canceled"].sum())
    assert n_canceled_in_raw == 1

    cleaned = clean(raw)
    assert len(cleaned) == len(raw) - n_canceled_in_raw
    assert not cleaned["is_canceled"].astype(bool).any()


def test_on_time_zero_delay_is_on_time():
    """A train that ran exactly on schedule (delay_in_min == 0) must be on-time."""
    cleaned = clean(_sample_raw_df())
    row = cleaned.loc[cleaned["delay_in_min"] == 0]
    assert len(row) == 1
    assert bool(row["late_gt_5"].iloc[0]) is False

"""LOAD + CLEAN: load the real delay data and make the on-time rate honest.

Stage 1 of the pipeline. Loads the Deutsche Bahn punctuality slice (real schema, see
data/SOURCES.md), parses timestamps, drops cancellations with a count report, and defines
the target honestly.

The target rule (Deutsche Bahn's own line: anything under 6 minutes is on time):
    late_gt_5 = delay_in_min > 5

Cancellations: a cancelled train (is_canceled == 1) has NO actual arrival time and no
delay_in_min. Treating a missing delay as 0 (on-time) inflates the on-time rate. This
pipeline DROPS cancelled rows from the late-prediction target and reports how many were
dropped, so the honest on-time rate is computed only over trains that actually ran.
"""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

# The bundled practice slice ships with the template repo; when this repo is pushed for
# real, data/bahn_delays.csv is copied in alongside the code (see NOTES.md). BAHN_DATA lets
# the pipeline point at any real cut without touching the code.
DEFAULT_DATA_PATH = REPO_ROOT / "data" / "bahn_delays.csv"

LATE_THRESHOLD_MIN = 5  # late_gt_5 = delay_in_min > LATE_THRESHOLD_MIN (Deutsche Bahn's own line)

TIMESTAMP_COLUMNS = ["planned_arrival", "actual_arrival"]


def load_raw(path: Path | None = None) -> pd.DataFrame:
    """Load the raw delay data.

    Reads BAHN_DATA if set, else falls back to data/bahn_delays.csv. This is the practice
    slice by default; point BAHN_DATA at a real Hugging Face pull (data/SOURCES.md) for
    final numbers.
    """
    if path is None:
        env_path = os.environ.get("BAHN_DATA")
        path = Path(env_path) if env_path else DEFAULT_DATA_PATH

    if not path.exists():
        raise FileNotFoundError(
            f"No data file at {path}. Set BAHN_DATA to a real CSV pull, or use the bundled "
            "practice slice at data/bahn_delays.csv (see data/SOURCES.md)."
        )

    df = pd.read_csv(path)

    df["date"] = pd.to_datetime(df["date"])
    for col in TIMESTAMP_COLUMNS:
        df[col] = pd.to_datetime(df[col], errors="coerce")

    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw data and define the target honestly.

    Drops cancelled rows (is_canceled == 1) from the late-prediction target and prints a
    count report of how many were dropped. Defines late_gt_5 = delay_in_min > 5 for every
    remaining (non-cancelled) row. Keeps actual_arrival in the returned frame for auditing
    only; features.py must never read it as an input.
    """
    n_total = len(df)
    n_canceled = int(df["is_canceled"].fillna(0).astype(int).sum())
    n_ran = n_total - n_canceled

    print(
        f"Cancellation count report: {n_canceled} of {n_total} rows "
        f"({n_canceled / n_total:.1%}) are cancelled and are DROPPED from the late target "
        f"(never counted as on-time). {n_ran} rows actually ran."
    )

    ran = df[df["is_canceled"].fillna(0).astype(int) == 0].copy()

    if ran["delay_in_min"].isna().any():
        n_missing = int(ran["delay_in_min"].isna().sum())
        print(
            f"Warning: {n_missing} non-cancelled rows are missing delay_in_min; dropping "
            "them too (can't derive the target without a delay value)."
        )
        ran = ran.dropna(subset=["delay_in_min"])

    ran["delay_in_min"] = ran["delay_in_min"].astype(float)
    ran["late_gt_5"] = ran["delay_in_min"] > LATE_THRESHOLD_MIN

    return ran.reset_index(drop=True)


def report_on_time_rate(df: pd.DataFrame) -> float:
    """Print and return the honest on-time rate after cleaning (sanity check)."""
    rate = 1.0 - df["late_gt_5"].mean()
    print(f"Honest on-time rate (trains that ran): {rate:.1%} (n={len(df)})")
    return rate


if __name__ == "__main__":
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_raw()
    cleaned = clean(raw)
    report_on_time_rate(cleaned)
    cleaned.to_csv(PROCESSED_DIR / "cleaned.csv", index=False)
    print(f"Wrote {len(cleaned)} cleaned rows to {PROCESSED_DIR / 'cleaned.csv'}")

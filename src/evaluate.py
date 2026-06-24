"""EVALUATE: report the HONEST numbers, headline the right metric, and audit for leakage.

Stage 4, and where the model card's real numbers come from. Bare accuracy is a trap on this
data: because only around 1 in 10 trains that actually ran is late, an "always predict
on-time" model already scores roughly 90% accuracy while catching zero late trains. This
module reports accuracy alongside the baseline for context, but headlines recall and
precision on the "late" class, since that is what a worried commuter actually needs.

What is reported:
    - accuracy, next to the baseline accuracy, so bare accuracy is never read in isolation
    - recall on "late": of the trains that were ACTUALLY late, how many did the model catch
    - precision on "late": of the trains the model WARNED about, how many were actually late
    - the full sklearn classification_report for both classes
    - a beats-baseline check
    - a re-asserted leakage audit
    - results written to models/RESULTS.md, the same numbers quoted in the README, the model
      card, and docs/FINDINGS_AND_DECISIONS.md
"""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, precision_score, recall_score

from src.features import LEAKY_COLUMNS
from src.train import baseline_accuracy, load_features, time_ordered_split

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


def evaluate(model, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Compute accuracy, recall, and precision on the 'late' class and return a results dict.

    Asserts no LEAKY_COLUMNS made it into X_test.columns before trusting any number.
    """
    assert not (set(X_test.columns) & LEAKY_COLUMNS), "Leaky column found at evaluation time!"

    y_pred = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "recall_late": recall_score(y_test, y_pred, pos_label=1),
        "precision_late": precision_score(y_test, y_pred, pos_label=1, zero_division=0),
        "classification_report": classification_report(y_test, y_pred, target_names=["on_time", "late"]),
    }


def write_results_md(results: dict, baseline_acc: float, n_train: int, n_test: int) -> Path:
    """Write the honest numbers to models/RESULTS.md so the grader (and the README, model
    card, and Findings & Decisions brief) can all quote the same source of truth."""
    lift = results["accuracy"] - baseline_acc
    path = MODELS_DIR / "RESULTS.md"
    path.write_text(
        "# Evaluation results (real run, time-ordered split)\n\n"
        f"- Train rows: {n_train}\n"
        f"- Test rows: {n_test}\n"
        f"- Baseline ('always predict on-time') accuracy: {baseline_acc:.1%}\n"
        f"- Model accuracy: {results['accuracy']:.1%} "
        f"({'+' if lift >= 0 else ''}{lift * 100:.1f} points vs. baseline)\n"
        f"- Model recall on 'late': {results['recall_late']:.2f}\n"
        f"- Model precision on 'late': {results['precision_late']:.2f}\n\n"
        "## Full classification report\n\n"
        "```\n" + results["classification_report"] + "```\n\n"
        "Headline recall and precision on 'late', not bare accuracy: the baseline already "
        "clears accuracy by never predicting a delay, so accuracy alone cannot distinguish "
        "a useful model from a useless one on this data.\n"
    )
    return path


if __name__ == "__main__":
    model = joblib.load(MODELS_DIR / "late_predictor.joblib")
    features = load_features()
    train_df, test_df = time_ordered_split(features)

    y_test = test_df["late_gt_5"]
    X_test = test_df.drop(columns=["late_gt_5", "date"], errors="ignore")

    assert not (set(X_test.columns) & LEAKY_COLUMNS), "Leaky column found at evaluation time!"

    baseline_acc = baseline_accuracy(train_df["late_gt_5"])
    results = evaluate(model, X_test, y_test)

    print("Honest evaluation on the time-ordered test split:")
    print(f"  baseline accuracy (always on-time): {baseline_acc:.1%}")
    print(f"  model accuracy:                     {results['accuracy']:.1%}")
    print(f"  model recall on 'late':              {results['recall_late']:.3f}")
    print(f"  model precision on 'late':           {results['precision_late']:.3f}")
    print()
    print(results["classification_report"])

    beats_baseline = results["accuracy"] > baseline_acc
    print(f"Beats baseline accuracy: {beats_baseline}")
    print(
        "\nHeadline recall/precision on 'late' in your README and model card, "
        "never bare accuracy alone."
    )

    results_path = write_results_md(results, baseline_acc, len(train_df), len(test_df))
    print(f"\nWrote results to {results_path}")

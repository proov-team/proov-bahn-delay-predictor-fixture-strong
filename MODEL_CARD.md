# Model card: Bahn Delay Predictor

## What this model does

Predicts whether a scheduled German train will arrive **more than 5 minutes late**
(`late_gt_5 = delay_in_min > 5`), using only signals known at scheduled-departure time:
hour of day, day of week, train type, station, weather observations (temperature,
precipitation, wind), and a public-holiday flag. It does not predict cancellations, and it
does not predict how late a late train will be, only whether it crosses the 5-minute line.

## Training data

A 46,000-row slice of Deutsche Bahn punctuality data (Sep-Dec 2025, three major stations:
Berlin Hbf, München Hbf, Frankfurt(Main) Hbf), joined with Deutscher Wetterdienst daily
weather observations by station and date. 2,171 rows (4.7%) are cancelled trains, dropped
from the target entirely (a cancelled train has no arrival time and is never counted as
on-time). The remaining 43,829 rows split chronologically: 34,643 train rows (2025-09-01 to
2025-11-12), 9,186 test rows (2025-11-13 to 2025-12-01). Both sourced under CC BY 4.0 (`Data
source: Deutsche Bahn AG, licensed under CC BY 4.0`; `Source: Deutscher Wetterdienst`); see
`data/SOURCES.md` for full attribution and provenance.

## Model

`sklearn.ensemble.RandomForestClassifier(n_estimators=100, max_depth=10,
min_samples_leaf=10, class_weight="balanced", random_state=42)`, trained on the 8 features
above with `station` and `train_type` as integer category codes. `class_weight="balanced"`
is the key non-default choice: at 10% base rate, the unweighted default learns to predict
"on time" for every row (recall 0 on "late") and that model is worthless, even though it
would report a higher raw accuracy than this one. `max_depth` and `min_samples_leaf` are
capped mainly to keep the persisted model small enough to commit (about 4.6MB), not to
improve accuracy.

## Results (real run, held-out time-ordered test set, 9,186 rows)

| Metric | Baseline ("always predict on-time") | This model |
|---|---|---|
| Accuracy | 89.9% | 67.8% |
| Recall on "late" | 0.00 | **0.65** |
| Precision on "late" | 0.00 | **0.18** |

Full `classification_report`:

```
              precision    recall  f1-score   support

     on_time       0.95      0.68      0.79      8306
        late       0.18      0.65      0.28       880

    accuracy                           0.68      9186
   macro avg       0.56      0.66      0.54      9186
weighted avg       0.87      0.68      0.74      9186
```

**Accuracy is much lower than the baseline, on purpose.** The "always on-time" baseline
scores 89.9% by never predicting a delay, which means it also has 0% recall: it would warn
zero commuters, ever. Trading 22 points of accuracy to catch 65% of trains that are
actually going to be late, at the cost of roughly 4.5 false alarms for every real one
caught (precision 0.18), is a deliberate design choice tied to what a worried commuter
needs, not an oversight. Whether that's the right tradeoff for a given deployment is a
threshold call, discussed in `docs/FINDINGS_AND_DECISIONS.md`, section 1.

## Honest limitations

- **Weak signal, not a strong classifier.** Recall 0.65 and precision 0.18 mean this model
  catches most late trains but is wrong about 4 times out of 5 when it does warn. It is a
  real, working first model tuned hard toward recall, not a production-grade alerting
  system, and the false-alarm rate at this setting would need to come down before a real
  commuter-facing app should ship it as-is.
- **Narrow scope.** Trained on three major hub stations over a 3-month window (September
  through early December 2025). It has no evidence about smaller regional stations, other
  seasons (winter storms, summer heat), or years with different scheduling patterns, and
  should not be trusted to generalize to any of those without retraining.
- **Historical weather, not a forecast.** `temp_c` / `precip_mm` / `wind_kmh` are the
  weather that actually occurred, joined after the fact. A real deployment predicting
  tomorrow's trains would need a weather *forecast* as the input, which carries its own
  error the historical join here doesn't capture.
- **City-level weather-station matching.** Weather is joined by station and date at
  roughly city-level precision, not matched to the exact rail platform. This is a reasonable
  first cut, not exact.
- **Nationwide holiday flag, not per-state.** `holidays.Germany()` was used without a
  `subdiv`, so state-specific holidays (which vary across Germany's 16 states) are not
  captured precisely; only nationwide holidays are guaranteed correct.
- **What I'd fix next**: a live weather-forecast feed instead of historical observations, a
  per-station holiday subdiv, more months of training data across more seasons, and a
  calibration check on the predicted probabilities before picking a single fixed threshold
  for production.

## Not affiliated

This is an independent, ProoV-owned educational case study using real, license-clean
German open data under nominative fair use. It is not affiliated with, endorsed by, or
sponsored by Deutsche Bahn AG or the Deutscher Wetterdienst.

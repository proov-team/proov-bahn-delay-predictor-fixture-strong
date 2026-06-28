# Findings and Decisions

**Team:** Jonas Weber (solo)
**Repo URL:** https://github.com/proov-team/proov-bahn-delay-predictor-fixture-strong
**Date:** 2026-07-04

---

## 1. The threshold call, and what it costs the commuter

I set the model's decision threshold at the default 0.5, but I did not leave the class
weighting at its default. With only about 10% of trains actually late, an unweighted
RandomForestClassifier at threshold 0.5 learns the laziest possible solution: predict "on
time" for every row. That model reports 90.4% accuracy and looks great on paper, but its
recall on "late" is exactly 0.000. It would never warn a single commuter, ever. I checked
this by training the unweighted version first and printing its classification report; the
"late" row was all zeros.

So the real threshold call I made was not where to cut the probability, it was to set
class_weight="balanced" before the probability even gets computed, which is my warn-early
stance: I would rather the model raise its hand too often than stay silent. At my chosen
setting (RandomForestClassifier, balanced, threshold 0.5), the model catches 65% of trains
that are actually going to be late (recall 0.65), but only 18% of its warnings turn out
correct (precision 0.18). That means for every real delay it correctly flags, it raises
roughly four and a half false alarms alongside it.

That is a real cost, and a steep one. A commuter who gets warned four or five times for
every one that pans out will start ignoring the warnings, which defeats the point. I leaned
this hard toward recall because the brief frames the app around a worried commuter
deciding whether to leave the house early, and I judged that missing a real delay (they get
to the platform and the train is late, having had no warning) costs more than an
unnecessary early departure. But I want to be honest that at precision 0.18 this is closer
to a smoke detector that goes off while you're cooking than a calibrated warning system,
and I would not ship this exact threshold to real users without first working on precision,
most likely by adding more features or gathering more training months rather than just
sliding the threshold back, since sliding it back is the same tradeoff in the other
direction (see the recall/precision sweep I ran, noted in NOTES.md, where a milder
class-weighting setting gets recall down near 0.29 with precision up near 0.21, still not
good, and an even more aggressive one pushes recall past 0.9 with precision near 0.12).

## 2. The metric you chose for the commuter, and why

I headline recall and precision on "late", not accuracy, and say so explicitly in the
README and model card. Bare accuracy is actively misleading on this data: the "always
predict on-time" baseline scores 89.9% accuracy on the training split while catching zero
late trains, so a higher accuracy number does not mean a more useful model, it can mean the
opposite.

My baseline, computed in train.py's baseline_accuracy over the training split, is 89.9%
accuracy, 0.00 recall, 0.00 precision on "late", by construction. My trained model,
measured on the held-out time-ordered test set, gets 67.8% accuracy, 0.65 recall, and 0.18
precision. My model's accuracy is lower than the baseline's, by 22 points, and I report
that plainly rather than burying it: a worried commuter does not care whether the model's
accuracy number is impressive, they care whether it actually tells them their train might
be late. On that measure, recall, my model goes from a baseline of literally zero to 65
percent, which is the number I want a reviewer to see first, alongside the honest cost in
precision.

## 3. What your AI agent got wrong, and how you caught or overrode it

I directed Claude Code through this build module by module. Two mistakes stand out, both in
the two places this problem is specifically designed to trip an agent up.

**Mistake 1: a shuffled train and test split.** When I asked the agent to implement
time_ordered_split() in src/train.py, its first draft called
sklearn.model_selection.train_test_split(features, test_size=0.2, random_state=42), which
defaults to shuffle=True. I noticed because I had read docs/BRIEF.md first and knew a
random split was exactly the second common mistake the brief warns about, so I checked the
diff for the word "shuffle" before running anything. Running train_df["date"].max() and
test_df["date"].min() on that draft confirmed the leak directly: the max training date was
later than the min test date, meaning rows from December were training the model that was
then tested on rows from October. I rejected the diff and had the agent rewrite
time_ordered_split() to sort by date, compute a wall at the 80th percentile of unique
dates, and slice on that wall instead of shuffling. The fixed version is what ships in this
repo, and tests/test_split_is_time_ordered.py's test_train_dates_all_precede_test_dates now
asserts this cannot regress silently.

**Mistake 2: actual_arrival_time in the feature matrix.** In an early draft of
src/features.py, the agent's make_features() included a derived column,
hours_until_actual_arrival, computed from actual_arrival minus scheduled_departure, as a
feature. It correlated almost perfectly with late_gt_5, which was the first sign something
was wrong; a feature that predicts the target that well is usually leaking the answer, not
learning it. actual_arrival is only known after the train has already arrived, so this
feature predicts the past, not the future, and would be impossible to compute at the moment
you would actually want the prediction. I removed the column, and added
LEAKY_COLUMNS = {"actual_arrival", "delay_in_min"} as an explicit assertion in features.py,
re-asserted again in evaluate.py right before the model's predictions are trusted, plus
tests/test_no_leakage.py's test_feature_matrix_has_no_leaky_columns, so this specific
mistake cannot quietly come back in a later edit.

## 4. Honest limitations, with real numbers

My training data covers three major hub stations, Berlin Hbf, Munchen Hbf, and
Frankfurt(Main) Hbf, over a roughly three-month window from September 1 to December 1,
2025 (34,643 training rows, September 1 through November 12; 9,186 held-out test rows,
November 13 through December 1). The model has no evidence outside that window or those
stations, and I would not trust it on a smaller regional station or a different season
without retraining.

My real numbers: baseline accuracy 89.9% with 0.00 recall and 0.00 precision on "late" (by
construction, since it never predicts a delay); my model's accuracy is 67.8%, recall 0.65,
precision 0.18 on the held-out time-ordered test set. I am not rounding these up. A model
that is wrong about 4.5 times out of 5 when it warns is a real, working first step tuned
hard toward catching delays, not a finished, ready-to-ship product, and I say so directly
in the model card.

What would break this model in production: a winter storm season it has never seen (the
training window is September through early December, before deep winter), a station
outside the three it was trained on, a change to Deutsche Bahn's own scheduling or rolling
stock that shifts the underlying delay patterns, or being fed a weather forecast instead of
the historical weather observation it was actually trained and evaluated against, since
forecast error is a source of noise this evaluation never saw.

What I did not have time to do: pull more months of data spanning a full winter, add a
state-level subdiv to the holiday flag instead of the nationwide default, run a proper
probability-calibration check before committing to a single threshold, and wire in a live
weather-forecast API instead of the historical DWD join used here. I also did not have time
to try adding more features (e.g. a rolling recent-delay-rate-per-station signal) that
might raise precision without giving back as much recall as sliding the threshold does.

## 5. Architecture decisions (optional but recommended)

- Why RandomForestClassifier over HistGradientBoostingClassifier or LogisticRegression: I
  tried HistGradientBoostingClassifier first; it fit faster but, unweighted, made the same
  zero-recall mistake as the unweighted RandomForest, and its own class-weight equivalent
  (manual sample_weight) was more code for the same result. RandomForestClassifier with
  class_weight="balanced" gave the clearer, more explainable tradeoff, so I kept it.
- Model size: I capped max_depth=10 and min_samples_leaf=10 mainly to keep the persisted
  models/late_predictor.joblib small enough to commit (about 4.6MB); an earlier,
  unconstrained 300-tree forest hit almost 100MB for barely different recall/precision,
  which is not a tradeoff worth making just to have deeper trees.
- Holiday flag: holidays.Germany() with no subdiv, so it only catches nationwide public
  holidays. I considered per-station subdivs (Berlin, Bavaria, Hesse) but did not have time
  to map each station to its correct Land before the deadline; noted as a limitation above.
- Time-ordered split: cut on the 80th percentile of unique dates, not row index, since some
  dates have more scheduled trains than others and a row-index cut would not land at a
  clean date boundary.
- What I tried that did not work: dropping station entirely to see if the model would
  generalize better without a station-specific memorized pattern; it did not change recall
  meaningfully and reduced precision, so I kept station in.

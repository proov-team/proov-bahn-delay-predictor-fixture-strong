# Challenge brief: Bahn Delay Predictor

> A ProoV **Deep Project**. The interactive briefing on projectstudy.in is ungraded; your
> **grade comes only from the artifact you submit here**: this repo plus a short Findings &
> Decisions brief. This document is the full version of the challenge.

## The setup

German trains are famously late. A commuter checking the board at 8:00 has no way to know,
before they leave the house, whether their train is actually going to show up on time. That
question is answerable from data Deutsche Bahn already publishes: planned vs. actual
arrival times, cancellations, train type, station, route, joined with public weather
observations and the calendar.

You are a **junior machine-learning engineer**. You build the model that could have warned
that commuter.

## The deliverable: a repo AND a brief

Your graded deliverable has two parts.

### 1. The model repo (public GitHub)

A working **train-delay predictor** that runs the real ML loop end to end:

```
  LOAD + CLEAN ──▶ FEATURES ──▶ TRAIN ──▶ EVALUATE
  honest target,    leakage-     time-      beats baseline,
  cancellations      free        ordered    recall/precision
  handled            signals     split      on "late" headlined
```

- **LOAD + CLEAN** (`src/load_clean.py`): load the delay data, parse timestamps, and define
  the target `late_gt_5` (delay strictly greater than 5 minutes; Deutsche Bahn counts under
  6 minutes as on time). **Cancelled trains have no actual arrival time and must be dropped
  or flagged, never counted as on-time.** This is the first mistake a fast AI agent makes on
  this data: averaging cancellations in as if they arrived on schedule inflates the on-time
  rate and lies about performance.
- **FEATURES** (`src/features.py`): engineer features known **at the scheduled time only**:
  hour-of-day, day-of-week, train type (ICE/IC long-distance vs. RE/RB regional), station,
  weather (temperature/precipitation/wind), and a public-holiday flag (the `holidays`
  library). **No leaky columns**: never the actual arrival time or anything derived from the
  delay itself, since that only exists after the train has already run.
- **TRAIN** (`src/train.py`): fit a scikit-learn classifier on a **TIME-ordered split**
  (earlier dates train, later dates test) against a documented baseline ("always predict
  on-time" + the historical late-rate). A random `train_test_split` leaks the future and must
  be rejected; this is the second mistake a fast agent makes here.
- **EVALUATE** (`src/evaluate.py`): report honest metrics: recall and precision on the
  minority **"late"** class, a beats-baseline check, and a documented leakage audit. Bare
  accuracy on this data is a trap: an "always on-time" model already scores around 90%
  accuracy while catching zero late trains, so a model, or a README, that leads with accuracy
  alone is the third mistake a fast agent makes.

A runnable **README** ties it together: setup steps, **data attribution** to Deutsche Bahn
and the Deutscher Wetterdienst (CC BY 4.0), the **not-affiliated-with-Deutsche-Bahn-AG
disclaimer**, and a **model card** with real numbers and honest limitations, no
99%-accuracy over-claims.

### 2. The Findings & Decisions brief (`docs/FINDINGS_AND_DECISIONS.md` → PDF)

A short written brief, exported to **PDF** and uploaded at submit, that explains *your team's*
work. See [`docs/FINDINGS_AND_DECISIONS.md`](FINDINGS_AND_DECISIONS.md) for the skeleton with
instructional stubs for each required section:

- **The threshold call and its cost**: where you set the alert threshold (warn early for
  higher recall vs. warn only when confident for higher precision), and what that choice
  costs the commuter (more false alarms, or more missed real delays).
- **The metric you chose for the commuter, and why**: recall or precision on "late", tied to
  what a worried commuter actually needs, never bare accuracy.
- **What your AI agent got wrong, and how you caught or overrode it.**
- **Honest limitations, with real numbers**: what stations/months the model has actually
  seen, what it doesn't generalize to, and where the recall/precision numbers actually land.

The brief must be **consistent with the repo**: a brief describing work the repo doesn't
contain, or a repo whose behaviour the brief can't explain, is a strong negative signal.

## The leakage trap (read this twice)

The single hardest part of this challenge is building a model that is honestly evaluated, not
one that merely *looks* good. Three specific mistakes are easy to make and easy to miss:

1. **Cancellations counted as on-time.** A cancelled train has no actual arrival: treating
   its missing delay as `0` (on-time) inflates the on-time rate and hides the true rate of
   lateness.
2. **A feature that only exists after the outcome.** The actual arrival time, or anything
   computed from the delay itself, is not knowable at the moment you'd actually want the
   prediction, before the train departs. Using it as a feature "predicts" the past, not the
   future.
3. **A random train/test split.** Splitting rows randomly lets the model train on rows from
   *after* the test period and evaluate on rows from *before* it; it silently leaks the
   future into training and inflates every number that follows. The only honest split for a
   time-series problem like this is chronological: earlier dates train, later dates test.

A model that gets any of these wrong can still report a high accuracy number. That number is
a lie. The evaluator, and any engineer reading your repo, checks for exactly these three
things before trusting anything else in the README.

## Milestones

This is a **team Deep Project**, up to 4 members, on a 14-day window. Dates are computed per
team from your start date; these are the **checkpoints**, not calendar dates:

1. **Day 4: Repo scaffolded + honest data.** Repo set up from the template; the real dataset
   is loaded and cleaned; cancellations are handled correctly and the target `late_gt_5` is
   defined. Report what you set up, what's blocking you, and a commit link.
2. **Day 9: Model beats baseline on a time-ordered split.** A trained classifier, evaluated
   on a TIME-ordered split, provably beats the baseline, with recall/precision on "late"
   reported. Report what works, and one leakage issue you caught and fixed.
3. **Day 12: Model card + findings brief ready for review.** The README and model card state
   real numbers and honest limitations; `docs/FINDINGS_AND_DECISIONS.md` documents your
   threshold call, your metric choice, what your agent got wrong, and your limitations. Link
   the drafts.

## Data & sources

The dataset is **real, public, and license-clean**. See [`data/SOURCES.md`](../data/SOURCES.md)
for exactly where to get it and how to cut a workable slice:

- **Deutsche Bahn punctuality data** (planned vs. actual arrival/departure times, delay in
  minutes, cancellation flag, train type, station/route): **CC BY 4.0**, attribute
  "Deutsche Bahn, CC BY 4.0".
- **Deutscher Wetterdienst (DWD)** weather observations (temperature, precipitation, wind),
  joined by station and date: **CC BY 4.0 / GeoNutzV**, free including commercial use with a
  source note.
- **German public holidays** via the MIT-licensed `holidays` Python library: deterministic,
  no data-license entanglement.

## Fair use & integrity

This is an independent, ProoV-owned educational case study. It is **not affiliated with,
endorsed by, or sponsored by** Deutsche Bahn AG or the Deutscher Wetterdienst. **IBM Bob** is
a recommended AI coding tool, mentioned nominatively; this project is not affiliated with
IBM. Your certificate claims only what your **repo and brief** demonstrate.

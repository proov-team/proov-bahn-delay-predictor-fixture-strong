# models/

Your trained model artifact goes here (e.g. `late_predictor.joblib` or `.pkl`, written by
`src/train.py` via `joblib.dump`). Keep this folder git-tracked and the artifact small: this
is evidence the grader can point to that a model actually exists, not just code that claims
to produce one.

Do not commit large intermediate files (raw datasets, full grid-search logs) here; only the
final model you'd actually ship.

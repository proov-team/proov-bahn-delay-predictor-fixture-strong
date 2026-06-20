# Schema reference: the in-app practice slice

This is the exact schema of the small, **declared-synthetic** slice used in the interactive
briefing on projectstudy.in (`bahn_delays.csv`, 46,000 rows, generated to mirror the real
Deutsche Bahn data's schema and distributions, not real records). Use it as a reference for
what columns to expect from your real pull. See [`SOURCES.md`](SOURCES.md) for where to get
the real thing.

| Column | Type | Notes |
|---|---|---|
| `date` | `YYYY-MM-DD` | Sep-Nov 2025 window in the practice slice |
| `scheduled_departure` | `HH:MM` | Known before the train runs; safe to use as a feature |
| `station` | string | e.g. Berlin Hbf / München Hbf / Frankfurt(Main) Hbf |
| `train_type` | string | ICE / IC (long-distance) vs. RE / RB (regional) |
| `line` | string | e.g. `"ICE 587"` |
| `final_destination` | string | |
| `planned_arrival` | ISO datetime | Known before the train runs; safe to use as a feature |
| `actual_arrival` | ISO datetime or empty | **LEAK: only known AFTER the train runs.** Empty if cancelled. Never use as a feature. |
| `delay_in_min` | int or empty | The target source: `late_gt_5 = delay_in_min > 5`. Empty if cancelled. |
| `is_canceled` | 0/1 | A cancelled train has **no** actual arrival time; drop or flag it, never count it as `0` minutes late (on-time). |
| `temp_c` / `precip_mm` / `wind_kmh` | float | Daily weather, joined by station + date |

## What's already defined vs. what you derive

- **No precomputed target column.** You derive `late_gt_5` yourself from `delay_in_min`
  (`> 5`, not `>= 5`; Deutsche Bahn counts anything under 6 minutes as on time, so a
  5-minute-late train is on time and a 6-minute-late train is late).
- **No precomputed holiday flag.** Derive it yourself from `date` using the `holidays`
  library. This is one of the features an agent commonly forgets to add.

## Class balance (in the practice slice; expect something similar in the real pull)

- Cancellations: roughly 4.7% of rows.
- Late (`delay_in_min > 5`, among trains that actually ran): roughly 10%.
- This means an "always predict on-time" baseline already scores roughly 90% accuracy while
  catching zero late trains. This is the reason bare accuracy is the wrong metric to headline.

## Attribution (for the real data; required in your README + model card)

- `Data source: Deutsche Bahn AG, licensed under CC BY 4.0` (processed/aggregated data; not
  endorsed by Deutsche Bahn AG)
- `Source: Deutscher Wetterdienst` (weather; CC BY 4.0)
- Public holidays via the MIT-licensed `holidays` Python library.

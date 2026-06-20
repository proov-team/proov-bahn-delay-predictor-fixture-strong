# Where to get the real data (start here)

The same declared-synthetic practice slice from the in-app briefing ships in this template as
`data/bahn_delays.csv`, so your pipeline runs end to end on day zero. **Your final numbers
should come from the real thing.** This is a curated guide to the two
real, license-clean, public sources and how to cut a workable slice from them.

## Primary dataset: Deutsche Bahn punctuality data

| | |
|---|---|
| **Source** | [`huggingface.co/datasets/piebro/deutsche-bahn-data`](https://huggingface.co/datasets/piebro/deutsche-bahn-data) |
| **What it is** | Planned-vs-actual arrival/departure times, `delay_in_min`, `is_canceled`, `train_type`, station and route, collected four times a day from Deutsche Bahn's public Station Data + Timetables APIs since July 2024. |
| **Size** | The full set is roughly 172 million rows / 53.5 GB in Parquet, far more than you need for a first honest model. |
| **License** | **CC BY 4.0** on the data (attribute Deutsche Bahn); the collection code is MIT. Commercial use is allowed **with attribution**. |
| **Attribution string** | `Data source: Deutsche Bahn AG, licensed under CC BY 4.0` |

**How to cut a workable slice:**
1. Use the Hugging Face `datasets` library (`pip install datasets`) to stream or download a
   date-range + station subset rather than pulling the whole 53.5 GB.
2. A good starting cut: **2-4 months of data** across **2-4 major stations** (e.g. Berlin
   Hbf, München Hbf, Frankfurt(Main) Hbf, Hamburg Hbf) gives you tens of thousands of rows,
   enough to train and to hold out a clean, later time window for your time-ordered test set.
3. Keep the raw pull under `data/raw/` (git-ignored by default, see the repo's
   `.gitignore`) and write your cleaned, feature-ready slice to `data/processed/` (small
   enough to commit, so the grader can see exactly what you trained on).

## Weather: Deutscher Wetterdienst (DWD)

| | |
|---|---|
| **Source** | [DWD Climate Data Center (CDC)](https://opendata.dwd.de/climate_environment/CDC/): daily station observations (temperature, precipitation, wind). |
| **License** | **CC BY 4.0 / GeoNutzV**: free including commercial use, with a source note. |
| **Attribution string** | `Source: Deutscher Wetterdienst` |

Join weather to the delay data by **station + date**. DWD publishes daily observations per
weather station; you'll need to map each rail station to its nearest DWD station (a rough
city-level match is fine for a first model, note this as a limitation rather than pretending
it's exact).

## Public holidays

Use the MIT-licensed [`holidays`](https://pypi.org/project/holidays/) Python library
(`holidays.Germany(...)`, with the relevant `subdiv` for state-level holidays if you want that
precision) to derive a deterministic public-holiday flag. No data-license entanglement: it's
a pure calendar computation, not a dataset you need to attribute for content.

## The schema to expect

See [`sample_slice_schema.md`](sample_slice_schema.md) for the exact columns the in-app
practice slice uses; your real pull from Hugging Face will have similar fields, but check
column names against the dataset card, since the real source may name a few of them
differently.

## Honesty note

If your team can't get a real pull working in time (rate limits, Hugging Face access issues,
running low on the milestone clock), it is far better to **say so plainly** in
`docs/FINDINGS_AND_DECISIONS.md` and train on the in-app practice slice than to claim a real
pull you didn't actually do. The practice slice is declared synthetic (see
[`sample_slice_schema.md`](sample_slice_schema.md)), and using it honestly, with that stated,
scores far better than an undisclosed shortcut.

# Data

The dataset is a **private benchmark corpus** and is **not distributed with this repository.** Only the
schema is documented here so the code is intelligible; the raw incidents, labels, and log files are withheld
on purpose (they belong to the benchmark and the model must never be trained on external copies of them).

To run the pipeline, place the corpus under `./dataset/public/` at the repository root:

```
dataset/public/
├── train.csv                 # labeled incidents (inputs + train-only labels)
├── test.csv                  # unlabeled incidents (inputs only)
├── sample_submission.csv     # a valid weak submission template
├── train/logs/*.log          # raw incident log streams
└── test/logs/*.log
```

## Schema

Each **row is one incident**. Inputs (present in both `train.csv` and `test.csv`):

| Column | Meaning |
| --- | --- |
| `id` | opaque integer incident id |
| `log_file` | relative path to the raw log stream |
| `incident_text` | raw incident log stream with event ids inline |
| `events_json` | JSON list of observed event objects (see below) |
| `fleet_hint` | noisy free-text hint; may be absent |
| `event_count` | number of observed events |
| `prompt` | the task instruction |

Each **event** object in `events_json` has: `event_id`, `ts_ms` (coarse, asynchronous timestamp),
`service_code`, `template_id`, `raw_line` (the raw log text, in one of four dialects), and `severity`.

**Train-only labels:**

| Column | Meaning |
| --- | --- |
| `causal_edges_json` | JSON list of `[parent_event_id, child_event_id]` pairs |
| `root_cause_id` | an observed `event_id`, or the literal `UNKNOWN` |
| `concurrent_pairs_json` | JSON list of unordered `[event_id_a, event_id_b]` pairs |

## Submission format

A CSV with exactly one row per test `id` and exactly these columns, in order:

```
id, causal_edges_json, root_cause_id, concurrent_pairs_json, confidence
```

written to `./working/submission.csv`. `confidence` is a finite float in `[0, 1]`; `root_cause_id` is an
observed event id or `UNKNOWN`; the two JSON columns are lists of integer pairs.

## Note on integrity

The benchmark explicitly forbids using row order, ids, filenames, timestamps, or event counts as
shortcuts, and forbids external labeled incident datasets. This project honors that: predictions come from a
model that reads the incident log text and event stream, and the only training data used is the provided
training split.

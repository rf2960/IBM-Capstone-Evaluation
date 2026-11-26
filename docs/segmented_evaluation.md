# Evaluating segmented trajectories

Each segment enters the existing evaluator as its own sequence of code snapshots. The model sees history from that segment. Targets and persistence checks also stay inside it.

## Reproduce the boundary check

From the repository root, with the dependencies installed:

```bash
python -m evaluation.cli --config configs/segmented_baseline.example.yaml
python -m pytest -q tests/test_segmented_evaluation.py
```

The synthetic test joins seven snapshots into one trajectory, then evaluates the same snapshots as two segments of four and three. For each baseline:

| Scoring quantity | Joined trajectory | Two segments |
|---|---:|---:|
| Next-edit tasks (h=1) | 5 | 3 |
| Two-step tasks (h=2) | 4 | 1 |
| Next-edit tasks with enough snapshots to score persistence | 4 of 5 | 1 of 3 |

At h=1, the cut removes the task whose target would cross the boundary and the task whose immediately previous snapshot would come from the preceding segment. Of the three remaining next-edit tasks, two still receive immediate scores but lack the follow-up required for Stable F1. With the example's threshold of two snapshots, the persistence check needs the target and at least one subsequent snapshot in the same segment. These counts illustrate boundary behavior on synthetic data.

The CLI writes `summary.csv`, `prediction_level.csv`, and `segmented_input_audit.json` in `results/segmented_baseline_example/`. The audit counts input segments, segments in the selected split, segments too short to form a task, and segments loaded.

## Use the team export

Copy the example config, set a new output directory, and point it to an export with one row per segment. JSONL, JSON, CSV with a JSON-encoded `states` array, and Parquet are supported. Each row needs:

- `segment_id` and `trajectory_id`, as strings. Use globally unique segment IDs and preserve the parent trajectory ID.
- `developer_id` and `split`, as strings. Each developer must belong to one of `train`, `val`, or `test`.
- `states`, the ordered code snapshots from that segment.

Select a partition explicitly with `dataset.split`. Supply all partitions in the same export if you want the loader to check for developer overlap across them. One- and two-snapshot segments are counted and skipped because the current protocol requires a previous, current, and target state. A task-level export containing only `current_code`, `target_code`, and `n_future_states` still needs a companion snapshot export. Stable F1 needs the follow-up code to check whether a matched edit survives.

Record the team's detector version and horizon unit alongside the first real run. For a before/after comparison, keep the developer split and metric settings fixed and report task counts and persistence eligibility first. To compare scores on shared tasks, use original snapshot identities to align their targets and ensure the persistence comparison uses a common observation window.

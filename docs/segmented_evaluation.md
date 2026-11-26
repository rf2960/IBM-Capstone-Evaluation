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

## Compare before and after on the same tasks

```bash
python -m evaluation.segmentation_audit --raw /path/to/trajectories_raw.parquet --split-manifest /path/to/user_grouped_split_manifest.csv --split test
```

This diagnostic keeps the existing developer split and inserts one midpoint cut in each trajectory with at least six snapshots. To check specific boundaries, pass `--cuts` with a JSON object mapping original trajectory IDs in the selected split to lists of cut positions. A cut at index 4 starts the new segment at the fifth original snapshot. This comparison covers contiguous cuts that preserve all snapshots. An export that removes, merges or reorders snapshots needs explicit original snapshot mapping before its scores can be paired.

- `coverage.csv` counts removed tasks by reason and counts how often a retained next-edit task loses enough follow-up to score Stable F1.
- `scores.csv` shows baseline metrics on all original tasks, on original tasks that survive the cut, and on segmented tasks. Stable F1 in this table uses each cohort's own available follow-up.
- `paired_checks.csv` compares predictions and immediate scores for retained tasks, keyed by original trajectory and snapshot positions. It checks Stable F1's underlying block counts and match credit on tasks with the same first two scoring snapshots (the target and the following state).

The midpoint check measures sensitivity to an imposed boundary on the existing data. For team results, use the agreed detector and its export. Pair scores by original snapshot position so repeated code text does not tie together different tasks.

### Controlled result on the existing test split

Ruochen ran the audit on all 180 strict trajectories in the existing developer-grouped test split. The midpoint rule cut 94 trajectories. Both baselines used the same snapshots, split, scoring code and persistence threshold throughout.

| Horizon | Original tasks | Retained tasks | Removed tasks | Original tasks eligible for Stable F1 | Retained tasks eligible for Stable F1 |
|---|---:|---:|---:|---:|---:|
| 1 | 1,436 | 1,248 | 188 | 1,256 | 974 |
| 2 | 1,256 | 974 | 282 | — | — |
| 5 | 909 | 555 | 354 | — | — |

At horizon 1, 188 tasks disappeared, split evenly between crossing the boundary for the previous snapshot and for the target. Another 94 tasks survived but lost the follow-up needed for Stable F1. Across all horizons, both baselines produced identical predictions and audited immediate scores for every retained pair. Stable F1's block counts and match credit agreed on all 974 pairs with a common persistence window.

Repeat-last-edit's overall false-intervention rate moved from 41.18% (56/136) to 38.98% (46/118). Re-scoring the original on those same 118 no-edit targets gives 38.98% too. That difference comes from which targets qualify. Stable F1 was 0.0513 on the original retained-task cohort with its original follow-up and 0.0532 after the cut, alongside a drop from 1,068 to 974 persistence-eligible tasks in that cohort. These results support reporting task counts and common-window checks beside any metric changes from the team's eventual export.

## Use the team export

Copy the example config, set a new output directory, and point it to an export with one row per segment. JSONL, JSON, CSV with a JSON-encoded `states` array, and Parquet are supported. Each row needs:

- `segment_id` and `trajectory_id`, as strings. Use globally unique segment IDs and preserve the parent trajectory ID.
- `developer_id` and `split`, as strings. Each developer must belong to one of `train`, `val`, or `test`.
- `states`, the ordered code snapshots from that segment.

Select a partition explicitly with `dataset.split`. Supply all partitions in the same export if you want the loader to check for developer overlap across them. One- and two-snapshot segments are counted and skipped because the current protocol requires a previous, current, and target state. A task-level export containing only `current_code`, `target_code`, and `n_future_states` still needs a companion snapshot export. Stable F1 needs the follow-up code to check whether a matched edit survives.

Record the team's detector version and horizon unit alongside the first real run. For a before/after comparison, keep the developer split and metric settings fixed and report task counts and persistence eligibility first. To compare scores on shared tasks, use original snapshot identities to align their targets and ensure the persistence comparison uses a common observation window.

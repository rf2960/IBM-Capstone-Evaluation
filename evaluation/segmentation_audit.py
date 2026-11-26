"""Compare split-only segment boundaries against original snapshot positions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from .datasets import load_dataset
from .metrics import aggregate_prediction_scores, score_prediction
from .predictors import BASELINE_PREDICTORS
from .schemas import EvalTask, Session
from .tasks import build_tasks


IMMEDIATE_FIELDS = (
    'exact_match', 'matched_edit_credit', 'predicted_edit_blocks', 'observed_edit_blocks',
    'false_intervention', 'reference_change_lines', 'remaining_rework_lines',
)
STABLE_FIELDS = ('stable_reference_blocks', 'stable_predicted_blocks', 'stable_match_credit')
SCORE_COLUMNS = (
    'cohort', 'horizon', 'baseline', 'n_tasks', 'exact_match', 'location_content_edit_f1',
    'false_intervention_eligible_tasks', 'false_intervention_rate', 'rework_eligible_tasks',
    'pooled_rework_reduction', 'persistence_eligible_tasks', 'stable_f1',
)


def midpoint_cuts(sessions: list[Session]) -> dict[str, list[int]]:
    """Controlled stress check: create two segments of at least three states."""
    return {s.session_id: [len(s.states) // 2] for s in sessions if len(s.states) >= 6}


def make_segments(source: Session, cuts: list[int]) -> tuple[list[tuple[int, Session]], list[int]]:
    if (
        not isinstance(cuts, list)
        or any(type(cut) is not int or not 0 < cut < len(source.states) for cut in cuts)
        or cuts != sorted(set(cuts))
    ):
        raise ValueError(f'{source.session_id}: cuts must be unique, increasing interior indices')

    ends = []
    segments = []
    edges = [0, *cuts, len(source.states)]
    for start, stop in zip(edges, edges[1:]):
        ends.extend([stop] * (stop - start))
        if stop - start >= 3:
            segments.append((start, Session(
                f'{source.session_id}::segment@{start}', source.states[start:stop],
                source.metadata,
            )))
    return segments, ends


def compare_boundaries(
    sessions: list[Session], cuts: dict[str, list[int]], horizons: tuple[int, ...] = (1, 2, 5),
    persistence_min_consecutive: int = 2,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Return coverage, baseline scores and paired parity summaries without code or IDs."""
    if not sessions or len({s.session_id for s in sessions}) != len(sessions):
        raise ValueError('Expected a nonempty cohort with unique original trajectory IDs')
    if not horizons or any(type(h) is not int or h < 1 for h in horizons) or len(set(horizons)) != len(horizons):
        raise ValueError('Expected unique positive integer horizons')
    if type(persistence_min_consecutive) is not int or persistence_min_consecutive < 1:
        raise ValueError('Expected a positive integer persistence threshold')
    if not isinstance(cuts, dict) or set(cuts) - {s.session_id for s in sessions}:
        raise ValueError('Cut manifest must only reference trajectories present in the selected cohort')

    prepared = [(s, *make_segments(s, cuts.get(s.session_id, []))) for s in sessions]
    n_cut = sum(bool(cuts.get(s.session_id)) for s in sessions)
    coverage, scores, parity = [], [], []
    for h in horizons:
        counts = dict(raw_tasks=0, shared_tasks=0, lost_prior_only=0, lost_target_only=0,
                      lost_both=0, raw_persistence_eligible=0, segmented_persistence_eligible=0,
                      lost_persistence_on_shared=0)
        rows = []
        checks = {name: dict(paired_immediate_tasks=0, prediction_mismatches=0, immediate_mismatches=0,
                            paired_stable_tasks=0, stable_mismatches=0)
                  for name in BASELINE_PREDICTORS}
        for source, segments, segment_ends in prepared:
            paired = {
                offset + task['anchor']: task
                for offset, segment in segments for task in build_tasks([segment], h)
            }
            for raw in build_tasks([source], h):
                anchor = raw['anchor']
                segmented = paired.pop(anchor, None)
                counts['raw_tasks'] += 1
                stable_raw = h == 1 and len(raw['future']) >= persistence_min_consecutive
                counts['raw_persistence_eligible'] += int(stable_raw)
                stable_segmented = False
                if segmented is None:
                    lost_prior = segment_ends[anchor - 1] != segment_ends[anchor]
                    lost_target = anchor + h >= segment_ends[anchor]
                    if not (lost_prior or lost_target):
                        raise RuntimeError('Segment builder lost a task whose inputs and target are in one segment')
                    reason = 'lost_both' if lost_prior and lost_target else (
                        'lost_prior_only' if lost_prior else 'lost_target_only'
                    )
                    counts[reason] += 1
                else:
                    _check_pair(raw, segmented)
                    counts['shared_tasks'] += 1
                    stable_segmented = h == 1 and len(segmented['future']) >= persistence_min_consecutive
                    counts['segmented_persistence_eligible'] += int(stable_segmented)
                    counts['lost_persistence_on_shared'] += int(stable_raw and not stable_segmented)

                for name, predict in BASELINE_PREDICTORS.items():
                    prediction, current = _score(raw, predict, name, 'raw_all', persistence_min_consecutive)
                    rows.append(current)
                    if segmented is None:
                        continue
                    rows.append({**current, 'cohort': 'raw_on_shared_tasks'})
                    segmented_prediction, after = _score(
                        segmented, predict, name, 'segmented', persistence_min_consecutive,
                    )
                    rows.append(after)
                    check = checks[name]
                    check['paired_immediate_tasks'] += 1
                    check['prediction_mismatches'] += int(prediction != segmented_prediction)
                    check['immediate_mismatches'] += int(
                        any(current[field] != after[field] for field in IMMEDIATE_FIELDS)
                    )
                    if stable_segmented:
                        # _check_pair verified the segmented future is an exact prefix.
                        # Stable F1 uses only its first k states in both scores.
                        check['paired_stable_tasks'] += 1
                        check['stable_mismatches'] += int(
                            any(current[field] != after[field] for field in STABLE_FIELDS)
                        )
            if paired:
                raise RuntimeError('Segment builder produced an anchor absent from the original trajectory')

        coverage.append({'horizon': h, 'trajectories': len(sessions), 'trajectories_cut': n_cut, **counts})
        parity.extend({'horizon': h, 'baseline': name, **check} for name, check in checks.items())
        if rows:
            summary = aggregate_prediction_scores(pd.DataFrame(rows), eligible_sessions=len(sessions))
            scores.append(summary.loc[:, list(SCORE_COLUMNS)])

    return (pd.DataFrame(coverage),
            pd.concat(scores, ignore_index=True) if scores else pd.DataFrame(columns=SCORE_COLUMNS),
            pd.DataFrame(parity))


def _check_pair(raw: dict, segmented: dict) -> None:
    if any(raw[field] != segmented[field] for field in ('previous', 'current', 'target')):
        raise RuntimeError('Aligned tasks must have identical previous, current and target snapshots')
    if raw['future'][:len(segmented['future'])] != segmented['future']:
        raise RuntimeError('Aligned tasks must share the same initial follow-up snapshots')
    if raw['history'][-len(segmented['history']):] != segmented['history']:
        raise RuntimeError('A segment must use a suffix of the original history')


def _score(task: dict, predict, name: str, cohort: str, threshold: int) -> tuple[str, dict]:
    model_input = EvalTask.from_legacy(task).prediction_request().as_input_dict()
    prediction = predict(model_input)
    return prediction, score_prediction(task, prediction, cohort=cohort, model_name=name,
                                        persistence_min_consecutive=threshold)


def _select_split(sessions: list[Session], path: Path, split: str) -> list[Session]:
    manifest = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = ['session_id', 'user_id', 'split']
    if not set(required) <= set(manifest.columns) or manifest[required].eq('').any().any():
        raise ValueError('Split manifest requires populated session_id, user_id and split columns')
    manifest['split'] = manifest['split'].replace({'validation': 'val'})
    if manifest.session_id.duplicated().any() or not manifest.split.isin(['train', 'val', 'test']).all():
        raise ValueError('Split manifest has duplicate sessions or an unknown split')
    if manifest.groupby('user_id').split.nunique().gt(1).any():
        raise ValueError('A developer appears in multiple partitions in the split manifest')
    assignments = manifest.set_index('session_id')[['user_id', 'split']].to_dict('index')
    selected = []
    for session in sessions:
        assignment = assignments.get(session.session_id)
        if not assignment or assignment['user_id'] != session.metadata.get('user_id'):
            raise ValueError('Split manifest does not match the strict raw trajectory cohort')
        if assignment['split'] == split:
            selected.append(session)
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, required=True, help='Preprocessed DECODE trajectory Parquet')
    parser.add_argument('--split-manifest', type=Path, required=True)
    parser.add_argument('--split', choices=['train', 'val', 'test'], default='test')
    parser.add_argument('--cuts', type=Path, help='JSON object mapping trajectory IDs to cut indices')
    parser.add_argument('--output', type=Path, default=Path('results/segmentation_audit'))
    args = parser.parse_args()

    sessions = load_dataset({'type': 'decode', 'path': args.raw, 'cohort': 'strict_no_missing_states'})
    sessions = _select_split(sessions, args.split_manifest, args.split)
    cuts = json.loads(args.cuts.read_text(encoding='utf-8')) if args.cuts else midpoint_cuts(sessions)
    coverage, scores, parity = compare_boundaries(sessions, cuts)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in [('coverage', coverage), ('scores', scores), ('paired_checks', parity)]:
        frame.assign(split=args.split, boundary_source='manifest' if args.cuts else 'midpoint_check').to_csv(
            args.output / f'{name}.csv', index=False,
        )
    print(coverage.to_string(index=False))
    mismatches = ['prediction_mismatches', 'immediate_mismatches', 'stable_mismatches']
    if parity[mismatches].to_numpy().any():
        raise SystemExit('Paired scores differ. Inspect paired_checks.csv.')


if __name__ == '__main__':
    main()

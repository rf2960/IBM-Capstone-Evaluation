import json
from dataclasses import replace
from pathlib import Path

import pytest

from evaluation.config import load_config
from evaluation.datasets import load_segmented_dataset
from evaluation.runner import evaluate_baselines, run_experiment
from evaluation.tasks import build_tasks


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / 'examples/segmented_sessions.jsonl'


def test_segmented_baselines_keep_history_target_and_followup_within_each_segment(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    cfg = load_config(ROOT / 'configs/segmented_baseline.example.yaml')
    cfg = replace(cfg, output=replace(cfg.output, directory=str(tmp_path)))
    sessions, _ = load_segmented_dataset(EXAMPLE, split='test')
    assert [s.session_id for s in sessions] == ['demo-A', 'demo-B']
    assert {s.metadata['user_id'] for s in sessions} == {'001'}

    joined = [{'session_id': 'demo', 'states': [state for s in sessions for state in s.states]}]
    raw_tasks = list(build_tasks(joined, 1))
    assert raw_tasks[2]['target'] == sessions[1].states[0]
    assert raw_tasks[3]['history'][-2] == sessions[0].states[-1]

    for horizon in cfg.evaluation.horizons:
        tasks = list(build_tasks(sessions, horizon))
        expected = {
            (s.session_id, anchor): (s.states[:anchor + 1], s.states[anchor + horizon:])
            for s in sessions for anchor in range(1, len(s.states) - horizon)
        }
        actual = {
            (task['session_id'], task['anchor']): (task['history'], tuple(task['future']))
            for task in tasks
        }
        assert actual == expected
        assert all(tuple(task['future'])[0] == task['target'] for task in tasks)

    _, detailed, summary = run_experiment(cfg)
    assert len(detailed) == 8
    raw_summary = evaluate_baselines(joined, (1, 2), 'joined_synthetic')
    for baseline in ('no_change', 'repeat_last_edit'):
        raw = raw_summary[raw_summary.baseline.eq(baseline)].set_index('horizon')
        segmented = summary[summary.baseline.eq(baseline)].set_index('horizon')
        assert raw.n_tasks.to_dict() == {1: 5, 2: 4}
        assert segmented.n_tasks.to_dict() == {1: 3, 2: 1}
        assert raw.loc[1, 'persistence_eligible_tasks'] == 4
        assert segmented.loc[1, 'persistence_eligible_tasks'] == 1
        assert segmented.loc[1, 'persistence_censored_tasks'] == 2
    assert json.loads((tmp_path / 'segmented_input_audit.json').read_text()) == {
        'split': 'test', 'segments_in_export': 4, 'segments_in_selected_split': 3,
        'segments_with_fewer_than_three_states': 1, 'segments_loaded': 2,
    }


@pytest.mark.parametrize(('key', 'value', 'message'), [
    ('split', 'train', 'Developer 001 appears in multiple splits'),
    ('developer_id', '002', 'Trajectory demo has multiple developers'),
    ('segment_id', 'demo-A', 'Duplicate segment_id'),
    ('states', ['a', None], 'sequence of code strings'),
])
def test_segmented_loader_rejects_bad_export(tmp_path, key, value, message):
    rows = [json.loads(line) for line in EXAMPLE.read_text().splitlines()][:2]
    rows[1][key] = value
    path = tmp_path / 'segments.json'
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match=message):
        load_segmented_dataset(path, split='test')


def test_task_only_export_needs_ordered_snapshots(tmp_path):
    path = tmp_path / 'task.json'
    path.write_text(json.dumps([{
        'segment_id': 'one', 'trajectory_id': 'demo', 'developer_id': '001', 'split': 'test',
        'current_code': 'x = 0', 'target_code': 'x = 1', 'n_future_states': 2,
    }]))
    with pytest.raises(ValueError, match='Supply one row per segment'):
        load_segmented_dataset(path, split='test')

import pytest

from evaluation.schemas import Session
from evaluation.segmentation_audit import _select_split, compare_boundaries


def example() -> Session:
    return Session(
        'demo', ('x = 0\n', 'x = 1\n', 'x = 1\ny = 0\n', 'x = 1\ny = 0\n',
                 'items = []\n', 'items = [1]\n', 'items = [1, 2]\n'), {'user_id': '001'},
    )


def test_pairs_by_original_position_and_separates_loss_of_followup():
    coverage, scores, paired = compare_boundaries([example()], {'demo': [4]}, (1, 2))
    by_horizon = coverage.set_index('horizon')
    assert by_horizon.loc[1, [
        'raw_tasks', 'shared_tasks', 'lost_prior_only', 'lost_target_only',
        'lost_both', 'raw_persistence_eligible', 'segmented_persistence_eligible',
        'lost_persistence_on_shared',
    ]].tolist() == [5, 3, 1, 1, 0, 4, 1, 1]
    assert by_horizon.loc[2, ['raw_tasks', 'shared_tasks']].tolist() == [4, 1]
    assert paired.paired_immediate_tasks.tolist() == [3, 3, 1, 1]
    assert paired.paired_stable_tasks.tolist() == [1, 1, 0, 0]
    assert not paired.filter(like='mismatches').to_numpy().any()
    assert set(scores.cohort) == {'raw_all', 'raw_on_shared_tasks', 'segmented'}


def test_single_snapshot_segment_can_lose_both_prior_and_target():
    coverage, _, _ = compare_boundaries([example()], {'demo': [3, 4]}, (1,))
    assert coverage.loc[0, ['raw_tasks', 'shared_tasks', 'lost_both']].tolist() == [5, 2, 1]


def test_cut_manifest_rejects_unknown_trajectory_and_invalid_index():
    with pytest.raises(ValueError, match='selected cohort'):
        compare_boundaries([example()], {'other': [4]})
    with pytest.raises(ValueError, match='increasing interior indices'):
        compare_boundaries([example()], {'demo': [7]})


def test_legacy_manifest_validation_label_and_developer_overlap(tmp_path):
    manifest = tmp_path / 'splits.csv'
    manifest.write_text('session_id,user_id,split\ndemo,001,validation\n', encoding='utf-8')
    assert _select_split([example()], manifest, 'val') == [example()]
    manifest.write_text('session_id,user_id,split\ndemo,001,validation\nother,001,test\n', encoding='utf-8')
    with pytest.raises(ValueError, match='multiple partitions'):
        _select_split([example()], manifest, 'val')

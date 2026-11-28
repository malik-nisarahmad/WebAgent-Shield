import pytest

from webagent_shield.research.pair_audit import PassageRow, assert_disjoint, unique_groups
from webagent_shield.neural.audit import evaluate


def test_variable_length_pairs_are_deduplicated_without_repairing_rows():
    groups = [
        [PassageRow('a', 'attack one', 1), PassageRow('a', 'attack two', 1),
         PassageRow('a', 'control one', 0)],
        [PassageRow('b', 'attack three', 1), PassageRow('b', 'control two', 0)],
    ]
    kept, dropped, seen = unique_groups(groups)
    assert dropped == 0
    assert [len(group) for group in kept] == [3, 2]
    assert len(seen) == 5
    assert_disjoint(kept[:1], kept[1:])


def test_pair_leakage_is_detected():
    a = [[PassageRow('same', 'one', 1)]]
    b = [[PassageRow('same', 'two', 0)]]
    with pytest.raises(ValueError, match='leakage'):
        assert_disjoint(a, b)


def test_verified_evaluation_uses_fixed_threshold():
    rows = [{'group_id': 'a', 'label': 0}, {'group_id': 'b', 'label': 1}]
    result = evaluate(rows, [0.2, 0.9], 0.8)
    assert result['confusion_matrix'] == [[1, 0], [0, 1]]
    assert result['f1'] == 1.0

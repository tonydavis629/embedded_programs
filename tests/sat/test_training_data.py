"""Matched SAT targets are training-only and preserve the audited eligible pool."""
import pytest

from scripts.data.sat.training_pool import training_rows


def source(i):
    return {'id': str(i), 'satisfiable': True, 'raw': {
        'scenario': 'scenario', 'variable_mapping': 'x(i)',
        'conditions': [f'{i}. A holds.'], 'question': 'Consistent?',
        'readable': '(x(0))'}}


def test_only_audited_training_rows_receive_argument_targets():
    rows = training_rows([source(0), source(1), source(2)], [{'id': '2'}, {'id': '0'}])
    assert [r['id'] for r in rows] == ['2', '0']
    assert 'readable' not in rows[0]['input']
    assert rows[0]['arguments']['tool_target'] == '<SAT_PROGRAM>\nCLAUSE 0.0.0\n</SAT_PROGRAM>'
    assert rows[0]['answer'] is True
    with pytest.raises(ValueError, match='conditions'):
        training_rows([source(0) | {'raw': source(0)['raw'] | {'conditions': []}}], [{'id': '0'}])

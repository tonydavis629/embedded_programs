"""Answer-level Brier laws merge aliases and retain all failed output mass."""
import pytest

from embedded_programs.evaluation.paper_study.supervision import score_frozen
from embedded_programs.evaluation.paper_study.data import write_jsonl


def test_numeric_aliases_merge_before_the_brier_square(tmp_path):
    from embedded_programs.evaluation.paper_study.answer_marginal import answer_law, distribution_brier

    law = answer_law({'id': 'a', 'pred': '1000', 'answer_support': ['1000', '1e3', '2'],
                      'probs': [.2, .3, .1], 'failure_p': .4}, task='gsm8k')
    assert sorted(law['probs']) == pytest.approx([.1, .5])
    forecast = write_jsonl(tmp_path / 'forecast.jsonl', [law])
    reference = write_jsonl(tmp_path / 'reference.jsonl', [{'id': 'a', 'answer': '1000'}])
    row, = score_frozen(forecast['path'], reference['path'], task='gsm8k')
    assert distribution_brier(row) == pytest.approx(.5**2 + .1**2 + .4**2)


def test_missing_and_explicit_failed_mass_are_one_wrong_category():
    from embedded_programs.evaluation.paper_study.answer_marginal import answer_law, distribution_brier

    law = answer_law({'id': 'a', 'pred': 'a', 'answer_support': ['a', None],
                      'probs': [.2, .3]}, task='clutrr')
    assert law['failure_p'] == pytest.approx(.8)
    assert law['probs'] == [.2]
    empty = answer_law({'id': 'b', 'pred': None, 'probs': []}, task='clutrr', support=[])
    assert distribution_brier(empty | {'observed_probability': 0.}) == 2.


def test_sat_commit_scores_the_hard_verdict_not_formula_confidence():
    from embedded_programs.evaluation.paper_study.answer_marginal import answer_law

    row = {'id': 'a', 'pred': False, 'readout': 'commit', 'conf': .03, 'p_sat': .8}
    law = answer_law(row, task='sat')
    assert law['answer_support'] == [False]
    assert law['probs'] == [1.]
    assert law['failure_p'] == 0.
    soft = answer_law(row | {'pred': True, 'readout': 'soft'}, task='sat')
    assert soft['probs'] == pytest.approx([.2, .8])
    failed = answer_law(row | {'pred': None, 'readout': 'soft'}, task='sat')
    assert failed['failure_p'] == 1.


def test_paired_report_aligns_ids_and_treats_roundoff_as_a_tie():
    from scripts.eval.calibration.brier_matrix import comparison

    def arm(name, rows):
        return {'task': 'sat', 'backbone': 'qwen', 'arm': name,
                'status': 'complete', 'question_scores': rows}

    a = {'id': 'a', 'group': 'g1', 'brier': 2.}
    b = {'id': 'b', 'group': 'g2', 'brier': 0.}
    rows = [arm('Soft', [a | {'brier': 2. - 2e-16}, b]), arm('Commit', [b, a])]
    delta, = comparison(rows, {'bootstrap_replicates': 100, 'seed': 0})
    assert delta['mean'] == delta['low'] == delta['high'] == 0.
    assert not delta['excludes_zero']
    rows[1]['question_scores'][0] = b | {'group': 'wrong_group'}
    with pytest.raises(ValueError, match='groups'):
        comparison(rows, {'bootstrap_replicates': 100, 'seed': 0})

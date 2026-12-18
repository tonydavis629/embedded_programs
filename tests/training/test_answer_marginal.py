"""Sampled calls retain their actual probability mass, including failed calls."""
import math

import pytest

from embedded_programs.evaluation.paper_study.data import write_jsonl
from embedded_programs.evaluation.paper_study.supervision import score_frozen


def test_deduplicate_sequences_and_sum_answers_without_renormalizing():
    from embedded_programs.evaluation.paper_study.answer_marginal import discovered_law

    calls = [{'tokens': [1, 9], 'log_probability': math.log(.2), 'pred': 'a'},
             {'tokens': [1, 9], 'log_probability': math.log(.2), 'pred': 'a'},
             {'tokens': [2, 9], 'log_probability': math.log(.1), 'pred': 'a'},
             {'tokens': [3, 9], 'log_probability': math.log(.4), 'pred': None}]
    law = discovered_law(calls)
    assert dict(zip(law['answer_support'], law['probs'])) == pytest.approx({'a': .3})
    assert law['failure_p'] == pytest.approx(.4)
    assert law['unexplored_probability'] == pytest.approx(.3)
    assert law['unique_sequences'] == 3


def test_overlapping_prefixes_cannot_be_added_as_disjoint_events():
    from embedded_programs.evaluation.paper_study.answer_marginal import discovered_law

    with pytest.raises(ValueError, match='prefix'):
        discovered_law([{'tokens': [1], 'log_probability': -1., 'pred': 'a'},
                        {'tokens': [1, 2], 'log_probability': -2., 'pred': 'b'}])


def test_total_discovered_mass_cannot_exceed_one():
    from embedded_programs.evaluation.paper_study.answer_marginal import discovered_law

    with pytest.raises(ValueError, match='mass'):
        discovered_law([{'tokens': [1], 'log_probability': math.log(.8), 'pred': 'a'},
                        {'tokens': [2], 'log_probability': math.log(.8), 'pred': 'b'}])


def test_sealed_scorer_accepts_public_per_example_support(tmp_path):
    pred = write_jsonl(tmp_path / 'predictions.jsonl', [
        {'id': 'a', 'pred': 12, 'answer_support': [10, 12, 10], 'probs': [.1, .4, .2]},
        {'id': 'b', 'pred': None, 'answer_support': [], 'probs': []}])
    ref = write_jsonl(tmp_path / 'answers.jsonl', [{'id': 'a', 'answer': 10}, {'id': 'b', 'answer': 99}])
    rows = score_frozen(pred['path'], ref['path'], task='cub')
    assert [r['observed_probability'] for r in rows] == pytest.approx([.3, 0.])
    assert all('answer' not in r for r in rows)


def test_nll_bounds_include_unexplored_mass_but_not_failure_mass():
    from embedded_programs.evaluation.paper_study.answer_marginal import nll_bounds

    result = nll_bounds([{'observed_probability': .2, 'unexplored_probability': .3},
                         {'observed_probability': 0., 'unexplored_probability': .1}])
    assert result['lower'] == pytest.approx((-math.log(.5) - math.log(.1)) / 2)
    assert math.isinf(result['upper'])
    assert result['zero_discovered_correct'] == 1


def test_generated_sequence_probability_includes_stop_excludes_padding(monkeypatch):
    import contextlib
    from types import SimpleNamespace
    import torch
    from embedded_programs.training import grpo_text

    class Tokenizer:
        pad_token_id = 0
        eos_token_id = 3
        def decode(self, tokens):
            return ''.join('CLOSE' if t == 2 else 'x' for t in tokens)

    class Model:
        generation_config = SimpleNamespace(eos_token_id=3)
        def generate(self, **kwargs):
            assert kwargs['output_scores'] and kwargs['return_dict_in_generate']
            # Both rows end after two actions; row 0 has custom stop, row 1 EOS.
            return SimpleNamespace(sequences=torch.tensor([[8, 1, 2, 0], [8, 1, 3, 0]]),
                                   scores=tuple(torch.zeros(2, 4) for _ in range(3)))

    monkeypatch.setattr(grpo_text, 'fast_generation', lambda _: contextlib.nullcontext())
    completions, logps = grpo_text.generate(Model(), Tokenizer(), [[8], [8]], max_new=3,
        batch=2, device='cpu', sample=True, include_eos=True, stop_strings=['CLOSE'],
        return_logprobs=True)
    assert completions == [[1, 2], [1, 3]]
    assert logps == pytest.approx([-2 * math.log(4)] * 2)


def test_arithmetic_export_keeps_failure_in_normalization():
    from types import SimpleNamespace
    import torch
    from embedded_programs.gsm8k.space import answer_distribution

    result = SimpleNamespace(ans_m=torch.tensor([[10, 12]]), ans_e=torch.tensor([[0, 0]]),
                             ans_p=torch.tensor([[.2, .4]]), failure_p=torch.tensor([.4]))
    law = answer_distribution(result, 0)
    assert law['answer_support'] == ['10', '12']
    assert law['probs'] == pytest.approx([.2, .4])
    assert law['failure_p'] == pytest.approx(.4)


def test_numeric_nll_uses_exact_classes_while_accuracy_keeps_task_tolerance(tmp_path):
    pred = write_jsonl(tmp_path / 'predictions.jsonl', [
        {'id': 'a', 'pred': '10000.1', 'answer_support': ['10000.1', '10000'], 'probs': [.8, .2]}])
    ref = write_jsonl(tmp_path / 'answers.jsonl', [{'id': 'a', 'answer': '10000'}])
    row, = score_frozen(pred['path'], ref['path'], task='gsm8k')
    assert row['correct']  # Existing accuracy uses a relative/absolute tolerance.
    assert row['observed_probability'] == pytest.approx(.2)


def test_minimum_recorded_probability_sensitivity_leaves_extra_mass_unexplored():
    from embedded_programs.evaluation.paper_study.answer_marginal import discovered_law

    calls = [{'tokens': [1], 'log_probability': math.log(.3), 'pred': 'a'},
             {'tokens': [1], 'log_probability': math.log(.2), 'pred': 'a'}]
    law = discovered_law(calls, minimum_probability=True)
    assert law['probs'] == pytest.approx([.2])
    assert law['unexplored_probability'] == pytest.approx(.8)


def test_conditional_bounds_cover_every_allocation_of_unexplored_mass():
    from embedded_programs.evaluation.paper_study.answer_marginal import conditional_bounds

    bounds = conditional_bounds([{'observed_probability': .2, 'failure_p': .4,
                                  'unexplored_probability': .3}])
    for valid_unexplored in (0., .1, .2, .3):
        for correct_fraction in (0., .25, .5, .75, 1.):
            actual = -math.log((.2 + correct_fraction * valid_unexplored) / (.3 + valid_unexplored))
            assert bounds['lower'] - 1e-10 <= actual <= bounds['upper'] + 1e-10

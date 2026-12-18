"""Fair answer-distribution comparisons retain failure and finite-sampling uncertainty."""
import itertools
import math
from types import SimpleNamespace

import pytest
import torch

from embedded_programs.evaluation.paper_study.data import write_jsonl
from embedded_programs.evaluation.paper_study.supervision import score_frozen


def test_sample_brier_is_unbiased_for_a_full_law_including_failure():
    from embedded_programs.evaluation.paper_study.answer_marginal import sample_counts, sample_brier

    probabilities = {'a': .3, 'b': .2, None: .5}
    expected = 1 - 2 * .3 + sum(p * p for p in probabilities.values())
    estimate = 0.
    for draws in itertools.product(probabilities, repeat=3):
        row = sample_counts(list(draws))
        row['observed_count'] = draws.count('a')
        estimate += math.prod(probabilities[x] for x in draws) * sample_brier(row)
    assert estimate == pytest.approx(expected)
    failed = sample_counts([None] * 3) | {'observed_count': 0}
    assert sample_brier(failed) == 2.


def test_conditional_sample_brier_requires_two_valid_draws_and_counts_repeats():
    from embedded_programs.evaluation.paper_study.answer_marginal import sample_counts, sample_brier

    row = sample_counts(['a', 'a', 'b', None]) | {'observed_count': 2}
    assert row['answer_counts'] == [2, 1]
    assert row['failure_count'] == 1
    assert sample_brier(row, conditional=True) == pytest.approx(0.)
    assert sample_brier(sample_counts(['a', None]) | {'observed_count': 1}, conditional=True) is None


def test_count_scoring_exports_only_sufficient_statistics(tmp_path):
    forecast = write_jsonl(tmp_path / 'prediction.jsonl', [{'id': 'a', 'pred': 'b',
        'answer_support': ['a', 'b'], 'answer_counts': [2, 3], 'sample_count': 8, 'failure_count': 3}])
    labels = write_jsonl(tmp_path / 'reference.jsonl', [{'id': 'a', 'answer': 'a'}])
    row, = score_frozen(forecast['path'], labels['path'], task='clutrr')
    assert row['observed_count'] == 2
    assert 'answer' not in row and 'target' not in row


def test_shared_pool_deduplicates_tokens_not_answers():
    from embedded_programs.evaluation.paper_study.answer_marginal import shared_calls

    rows = shared_calls([[{'tokens': [1, 3], 'pred': 'a'}],
                         [{'tokens': [1, 3], 'pred': 'a'}, {'tokens': [2, 3], 'pred': 'a'}]])
    assert len(rows) == 2


def test_teacher_forced_tree_scores_match_an_autoregressive_toy_law():
    from embedded_programs.evaluation.paper_study.sequence_probability import score_call_tree

    class LM(torch.nn.Module):
        def forward(self, input_ids, attention_mask, logits_to_keep):
            # P(next token | last token), normalized over the entire vocabulary.
            table = torch.tensor([[.1, .2, .3, .4], [.4, .3, .2, .1],
                                  [.2, .4, .3, .1], [.25, .25, .25, .25]])
            logits = table[input_ids].log()[:, -logits_to_keep:]
            return SimpleNamespace(logits=logits)

    candidates = [{'tokens': [1, 3], 'pred': 'a'}, {'tokens': [2, 3], 'pred': 'b'}]
    scored, diagnostics = score_call_tree(LM(), [[0]], [candidates], pad_id=0, device='cpu', batch=2)
    assert [math.exp(c['log_probability']) for c in scored[0]] == pytest.approx([.02, .03])
    assert diagnostics['unique_prefixes'] == 3


def test_shared_prefix_uses_one_normalized_vector_despite_batch_variation():
    from embedded_programs.evaluation.paper_study.sequence_probability import score_call_tree

    class LM(torch.nn.Module):
        def forward(self, input_ids, attention_mask, logits_to_keep):
            # Simulate inconsistent numerical forwards at an identical prefix.
            p = torch.tensor([[.01, .9, .09], [.01, .09, .9]])
            return SimpleNamespace(logits=p.log()[:, None, :].expand(-1, input_ids.shape[1], -1))

    calls = [{'tokens': [1], 'pred': 'a'}, {'tokens': [2], 'pred': 'b'}]
    scored, _ = score_call_tree(LM(), [[0]], [calls], pad_id=0, device='cpu', batch=2)
    assert [math.exp(c['log_probability']) for c in scored[0]] == pytest.approx([.9, .09])
    assert sum(math.exp(c['log_probability']) for c in scored[0]) < 1.

"""Paragraph uncertainty preserves token weighting and independent padded contexts."""
import math
from types import SimpleNamespace

import pytest
import torch

from embedded_programs.evaluation.language_retention import paragraph_losses, paragraph_perplexity


def test_paragraph_losses_ignore_padding_and_are_batch_invariant():
    class UniformLM:
        def __call__(self, *, input_ids, attention_mask, use_cache):
            return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 5))
    examples = [[1, 2, 3], [1, 2, 3, 4]]
    rows = paragraph_losses(UniformLM(), examples, pad_id=0, batch_size=2, device='cpu')
    singles = paragraph_losses(UniformLM(), examples, pad_id=0, batch_size=1, device='cpu')
    assert rows == singles
    assert [r['scored_tokens'] for r in rows] == [2, 3]
    assert paragraph_perplexity(rows, n_boot=100, seed=3)['perplexity'] == pytest.approx(5.)


def test_paragraph_bootstrap_resamples_paragraphs_and_weights_tokens():
    rows = [{'total_nll': 2., 'scored_tokens': 1}, {'total_nll': 9., 'scored_tokens': 9}]
    result = paragraph_perplexity(rows, n_boot=1000, seed=4)
    assert result['perplexity'] == pytest.approx(math.exp(1.1))
    assert result['ci95'] == pytest.approx([math.e, math.exp(2)])
    assert result['n_paragraphs'] == 2

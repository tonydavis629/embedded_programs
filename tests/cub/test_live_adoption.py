"""Adoption must use fixed exposure and the exact public image order."""
import pytest
import torch
from scripts.eval.cub_reader_lora.exports import fixed_checkpoint, check_cache


def test_fixed_checkpoint_ignores_better_development_epoch():
    checkpoints = [{'epoch': 18, 'presentations': 97110}, {'epoch': 40, 'presentations': 215800}]
    run = {'checkpoints': checkpoints, 'best_checkpoint': checkpoints[0]}
    assert fixed_checkpoint(run) == checkpoints[1]
    with pytest.raises(ValueError):
        fixed_checkpoint({'checkpoints': checkpoints[:1]})


def test_cache_order_and_label_exclusion():
    rows = [{'input': {'image_id': 4}}, {'input': {'image_id': 7}}]
    cache = {'hidden': torch.zeros(2, 1, 2), 'mask': torch.ones(2, 1),
             'image_ids': torch.tensor([4, 7])}
    check_cache(cache, rows)
    with pytest.raises(ValueError):
        check_cache(cache, rows[::-1])
    with pytest.raises(ValueError):
        check_cache(cache | {'labels': torch.zeros(2)}, rows)

"""Sampled argument candidates: every covered skeleton is executed with its argmax arguments and with
arguments drawn from the head's own slot laws, so a correct value that the argmax misses can enter the
mixture and receive answer credit. Candidates are never counted twice."""
import torch

from embedded_programs.superclevr.program.program_inventory import Inventory, N_SLOTS, V_MAX, slot_value_mask
from embedded_programs.superclevr.reader.reader import ProgramBelief, program_candidates

INVENTORY = Inventory(["scene count", "scene exist", "scene unique query_color"], [1, 1, 1])


def _belief(B=2, flat=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    skel = torch.zeros(B, 3).log_softmax(-1)
    if flat:
        logits = torch.zeros(B, N_SLOTS, V_MAX)
    else:                                            # one value per slot far ahead of the rest
        logits = torch.full((B, N_SLOTS, V_MAX), -100.0)
        pick = (torch.rand(B, N_SLOTS, generator=g) * slot_value_mask().sum(-1)).long()
        logits.scatter_(2, pick[..., None], 0.0)
    logits = logits.masked_fill(~slot_value_mask(), float("-inf"))
    return ProgramBelief(skel, logits.log_softmax(-1))


def _keys(skel, slots, valid):
    used = INVENTORY.used
    return [{(int(s), tuple((sl * used[s]).tolist())) for s, sl, v in zip(skel[b], slots[b], valid[b]) if v}
            for b in range(skel.shape[0])]


def test_sampled_arguments_enlarge_the_support_without_duplicates():
    belief = _belief(flat=True)
    base = program_candidates(belief, INVENTORY.used, k=2, cover=3, cover_min=0.0)
    with_samples = program_candidates(belief, INVENTORY.used, k=2, cover=3, cover_min=0.0, sample=4,
                                      generator=torch.Generator().manual_seed(1))
    for b in range(2):
        assert _keys(*base[:2], base[3])[b] <= _keys(*with_samples[:2], with_samples[3])[b]
        assert len(_keys(*with_samples[:2], with_samples[3])[b]) > len(_keys(*base[:2], base[3])[b])
    skel, slots, logp, valid = with_samples
    keys = [(int(s), tuple((sl * INVENTORY.used[s]).tolist())) for s, sl, v in zip(skel[0], slots[0], valid[0]) if v]
    assert len(keys) == len(set(keys))                                  # no candidate counted twice
    assert torch.isfinite(logp[valid]).all()


def test_peaked_slot_laws_sample_their_argmax_and_add_nothing():
    belief = _belief(flat=False)
    base = program_candidates(belief, INVENTORY.used, k=1, cover=3, cover_min=0.0)
    with_samples = program_candidates(belief, INVENTORY.used, k=1, cover=3, cover_min=0.0, sample=3,
                                      generator=torch.Generator().manual_seed(2))
    assert _keys(*base[:2], base[3]) == _keys(*with_samples[:2], with_samples[3])


def test_sampled_candidates_carry_differentiable_weights():
    belief = _belief(flat=True)
    skel_logits = torch.zeros(2, 3, requires_grad=True)
    slot_logits = torch.zeros(2, N_SLOTS, V_MAX).masked_fill(~slot_value_mask(), float("-inf")).requires_grad_(True)
    live = ProgramBelief(skel_logits.log_softmax(-1), slot_logits.log_softmax(-1))
    skel, slots, logp, valid = program_candidates(live, INVENTORY.used, k=1, cover=0, cover_min=0.0, sample=2,
                                                  generator=torch.Generator().manual_seed(3))
    logp[valid].sum().backward()
    assert slot_logits.grad is not None and slot_logits.grad.abs().sum() > 0

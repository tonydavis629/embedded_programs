from __future__ import annotations

import itertools

import torch
import torch.nn.functional as F

from embedded_programs.clutrr.algebra import EDGE_RELATIONS, INVALID, KinshipAlgebra
from embedded_programs.clutrr.program import KinshipExecutor
from tests.resources import needs_clutrr_rules


def _brute_force(beliefs: torch.Tensor, algebra: KinshipAlgebra, reduce: str = "sum") -> torch.Tensor:
    """Reference enumeration over labelings and legal bracketings for two or three leaves;
    ``reduce="max"`` keeps each answer's single best legal reading instead of the sum."""
    out = beliefs.new_zeros(algebra.num_relations)
    for labels in itertools.product(range(len(EDGE_RELATIONS)), repeat=len(beliefs)):
        mass = torch.stack([beliefs[i, label] for i, label in enumerate(labels)]).prod()
        named = [EDGE_RELATIONS[label] for label in labels]
        if len(named) == 2:
            answers = [algebra.compose(*named)]
        else:
            answers = [
                algebra.compose(algebra.compose(named[0], named[1]), named[2]),
                algebra.compose(named[0], algebra.compose(named[1], named[2])),
            ]
        for answer in answers:
            if answer != INVALID:          # only legal bracketings carry mass
                k = algebra.index[answer]
                out[k] = out[k] + mass if reduce == "sum" else torch.maximum(out[k], mass)
    return out / out.sum()


@needs_clutrr_rules
def test_cky_matches_labeling_and_bracketing_enumeration():
    torch.manual_seed(4)
    algebra = KinshipAlgebra()
    executor = KinshipExecutor(algebra)
    for length in (2, 3):
        beliefs = torch.rand(length, len(EDGE_RELATIONS), dtype=torch.float64)
        beliefs /= beliefs.sum(-1, keepdim=True)
        got = executor(beliefs[None], torch.tensor([length]))[0]
        assert torch.allclose(got, _brute_force(beliefs, algebra), atol=1e-10)


@needs_clutrr_rules
def test_max_semiring_scores_each_answer_by_its_best_legal_reading():
    torch.manual_seed(6)
    algebra = KinshipAlgebra()
    executor = KinshipExecutor(algebra)
    for length in (2, 3):
        beliefs = torch.rand(length, len(EDGE_RELATIONS), dtype=torch.float64)
        beliefs /= beliefs.sum(-1, keepdim=True)
        got = executor(beliefs[None], torch.tensor([length]), reduce="max")[0]
        assert torch.allclose(got, _brute_force(beliefs, algebra, reduce="max"), atol=1e-10)


@needs_clutrr_rules
def test_answer_gradient_reaches_every_edge():
    torch.manual_seed(5)
    algebra = KinshipAlgebra()
    executor = KinshipExecutor(algebra)
    logits = torch.randn(1, 3, len(EDGE_RELATIONS), requires_grad=True)
    beliefs = logits.softmax(-1)
    answer = executor(beliefs, torch.tensor([3]))
    loss = -torch.log(answer[0, algebra.index["aunt"]] + 1e-12)
    loss.backward()

    assert torch.all(logits.grad.abs().sum(-1) > 0)


@needs_clutrr_rules
def test_legal_mass_counts_uniform_bracketings_and_retains_failure():
    algebra = KinshipAlgebra()
    executor = KinshipExecutor(algebra)
    found = None
    for labels in itertools.product(EDGE_RELATIONS, repeat=3):
        left = algebra.compose(algebra.compose(labels[0], labels[1]), labels[2])
        right = algebra.compose(labels[0], algebra.compose(labels[1], labels[2]))
        if (left == INVALID) != (right == INVALID):
            found = labels
            break
    assert found is not None
    ids = torch.tensor([algebra.edge_index[label] for label in found])
    beliefs = F.one_hot(ids, len(EDGE_RELATIONS)).float()[None]
    conditional, legal_mass = executor.forward_with_legal_mass(beliefs, torch.tensor([3]))
    assert torch.allclose(legal_mass, torch.tensor([0.5]))
    assert torch.allclose(conditional.sum(-1), torch.ones(1))
    assert torch.allclose((conditional * legal_mass[:, None]).sum(-1) + (1 - legal_mass),
                          torch.ones(1))


def test_one_hot_oracle_has_gold_mass_on_every_training_row(clutrr):
    algebra = KinshipAlgebra()
    executor = KinshipExecutor(algebra)
    unique = 0
    for row in clutrr["train"]:
        ids = torch.tensor([algebra.edge_index[x] for x in row.edge_relations])
        beliefs = F.one_hot(ids, len(EDGE_RELATIONS)).float()[None]
        answer = executor(beliefs, torch.tensor([row.length]))[0]
        support = {algebra.relations[i] for i in torch.nonzero(answer > 0, as_tuple=False).flatten().tolist()
                   if algebra.relations[i] != "INVALID"}
        assert row.target in support
        unique += len(support) == 1
    assert unique / len(clutrr["train"]) >= 0.98

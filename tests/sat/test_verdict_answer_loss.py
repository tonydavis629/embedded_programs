"""Answer-only SAT supervision: one verdict bit, no reference formula anywhere."""
from types import SimpleNamespace

import pytest
import torch

from embedded_programs.sat.program import DPLL
from embedded_programs.sat.reader.verdict_marginal import (
    top_k_cnfs, verdict_marginal, verdict_nll,
)


def solver():
    return DPLL(n_max=3, m_max=4, k_max=2, d_max=3, max_steps=15)


def margins(sign_logits):
    """Two conditions over one variable. The first asserts x1; the second's sign is free.

    A positive second sign gives ``(x1) & (x1)`` -- SAT. A negated second sign gives
    ``(x1) & (~x1)`` -- UNSAT. So the two beam hypotheses carry opposite verdicts.
    """
    return {"active": torch.ones(2, 1),
            "sign": torch.stack((torch.tensor([[1., 0.]]), sign_logits.softmax(-1)[None])),
            **{key: torch.ones(2, 1, 1) for key in ("c0", "c1", "c2")}}


@pytest.mark.parametrize("label", [True, False])
def test_gradient_raises_the_mass_of_the_formula_whose_verdict_matches_the_label(label):
    logits = torch.zeros(2, requires_grad=True)
    loss, stats = verdict_nll(margins(logits), label, solver(), 8)
    loss.backward()
    assert stats["hypotheses"] == 2 and not stats["degenerate"]
    # index 0 = positive literal (SAT branch), index 1 = negated literal (UNSAT branch).
    matching = 0 if label else 1
    assert logits.grad[matching] < 0 < logits.grad[1 - matching]


def test_a_belief_whose_hypotheses_all_agree_carries_no_gradient():
    # Two positive literals: every coordinate reading is satisfiable, so the whole beam agrees.
    coordinates = torch.full((2, 1, 3), 1 / 3, requires_grad=True)
    belief = {"active": torch.ones(2, 1), "sign": torch.tensor([[[1., 0.]], [[1., 0.]]]),
              "c0": coordinates, "c1": torch.ones(2, 1, 1), "c2": torch.ones(2, 1, 1)}
    _, stats = verdict_nll(belief, True, solver(), 8)
    assert stats["hypotheses"] > 1 and stats["degenerate"]
    cnfs, logps = top_k_cnfs(belief, 8, include_commit=False)
    p_sat, _, _, _ = verdict_marginal(cnfs, logps, solver())
    p_sat.backward()
    assert coordinates.grad.abs().max() == 0


def _answer_only_backend(monkeypatch):
    """A SatSpace whose reader is stubbed down to one trainable sign parameter."""
    from embedded_programs.sat import readout as sat_readout, space as sat_space
    from embedded_programs.sat.reader import verdict_marginal as module

    monkeypatch.setattr(sat_readout, "prompt_ids", lambda tokenizer, row: [1, 2, 3])
    monkeypatch.setattr(module, "forward_read_layer", lambda model, ids, mask, layer: ids.float()[..., None])

    head = torch.nn.Linear(1, 2, bias=False)
    torch.nn.init.zeros_(head.weight)

    def logits(hidden, head, starts, ends):
        free = head.weight.sum(-1)[None]
        sign = torch.stack((torch.tensor([[10., -10.]]), free))[None]
        return ({"active": torch.full((1, 2, 1), 10.), "sign": sign,
                 **{key: torch.zeros(1, 2, 1, 1) for key in ("c0", "c1", "c2")}},
                torch.ones(1, 2, dtype=torch.bool), None, None, None)

    monkeypatch.setattr(module, "head_logits", logits)
    backend = object.__new__(sat_space.SatSpace)
    backend.cfg = {"supervision": {"answers": True, "program": "none"}, "max_seq_len": 64,
                   "max_grad_norm": 1.}
    backend.device = "cpu"
    backend.tokenizer = SimpleNamespace(pad_token_id=0)
    backend.model = torch.nn.ModuleDict({"head": head})
    backend.reader = module.PairedSatReader(torch.nn.Identity(), head, lambda ids: (None, None),
                                            solver(), read_layer=1, k=8)
    backend.optimizer = torch.optim.SGD(head.parameters(), lr=.1)
    return backend, head


def test_answer_only_supervision_ignores_every_label_field_but_the_verdict(monkeypatch):
    rows = [{"id": "a"}, {"id": "b"}]
    verdicts = {"a": True, "b": False}
    reference = [{"id": r["id"], "answer": verdicts[r["id"]]} for r in rows]
    polluted = [{**r, "tool_target": "CLAUSE 1\nCLAUSE -1", "clauses": [[1], [-2]],
                 "edge_relations": ["x"]} for r in reference]
    results = []
    for labels in ({r["id"]: r for r in reference}, {r["id"]: r for r in polluted}):
        backend, head = _answer_only_backend(monkeypatch)
        stats = backend.step(rows, labels)
        results.append((stats["loss"], stats["grad_norm"], head.weight.detach().clone()))
    assert results[0][0] == results[1][0]
    assert results[0][1] == results[1][1]
    assert torch.equal(results[0][2], results[1][2])


def test_answer_only_supervision_never_opens_the_reference_formula_file(monkeypatch):
    from embedded_programs.sat.space import SatSpace

    def refuse(self):
        raise AssertionError("answer-only training must not read reference formulas")

    monkeypatch.setattr(SatSpace, "training_items", refuse)
    backend, _ = _answer_only_backend(monkeypatch)
    rows = [{"id": "a"}]
    stats = backend.step(rows, {"a": {"answer": True}})
    assert stats["loss"] > 0 and stats["examples_with_gradient"] == 1

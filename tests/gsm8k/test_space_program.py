"""GSM8K SPACE with the reference operation order: clamped as input (Arm A) or as a CE term (Arm B)."""
from types import SimpleNamespace

import pytest
import torch

import embedded_programs.gsm8k.space as module
from embedded_programs.gsm8k.space import (
    ArithmeticSpace, answer_loss, clamp_order, order_loss)
from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver

# One text number (3) then the constants 1, 2, 100: leaf slots 0-3, results from slot 4.
# Reference program: r0 = 3 * 2 (slot 4), r1 = r0 + 1 (slot 5); answer 7.
PROGRAM = [["mul", 0, 2], ["add", 4, 1]]
T, S = 3, 7


def laws(rows=2):
    torch.manual_seed(0)
    logits = {k: torch.randn(rows, T, 6 if k == "p_op" else S, requires_grad=True)
              for k in ("p_op", "p_left", "p_right", "p_tgt")}
    nop = torch.full((rows,), 4)
    slot, last = torch.arange(S).view(1, 1, S), nop.view(-1, 1, 1) + torch.arange(T).view(1, T, 1)
    read, write = slot < last, (slot >= nop.view(-1, 1, 1)) & (slot <= last)    # the adapters' masks
    probs = {k: (v.masked_fill(~(read if k in ("p_left", "p_right") else write), -torch.inf)
                 if k != "p_op" else v).softmax(-1) for k, v in logits.items()}
    leaves = torch.tensor([[3, 1, 2, 100, 0, 0, 0]] * rows)
    return logits, probs | {"leaf_m": leaves, "leaf_e": torch.zeros_like(leaves), "num_operands": nop}


def test_clamp_fixes_order_and_wiring_but_number_pointers_still_learn_from_the_answer():
    logits, out = laws()
    clamped = clamp_order(out, [PROGRAM, None])
    assert clamped["p_op"][0].argmax(-1).tolist() == [2, 0, 5]          # mul, add, NOOP
    assert ((clamped["p_op"][0] == 0) | (clamped["p_op"][0] == 1)).all()
    assert clamped["p_tgt"][0, :2].argmax(-1).tolist() == [4, 5]
    assert clamped["p_left"][0, 1].tolist() == [0, 0, 0, 0, 1, 0, 0]    # reads r0
    for name, step in (("p_left", 0), ("p_right", 0), ("p_right", 1)):  # text/constant operands stay learned
        p = clamped[name][0, step]
        assert torch.allclose(p.sum(), torch.tensor(1.)) and (p[4:] == 0).all() and p.max() < 1
    for name in ("p_op", "p_left", "p_right", "p_tgt"):                  # no program: untouched
        assert torch.equal(clamped[name][1], out[name][1])
    solver = ArithmeticSolver(S, T, top_k=64, k_in=16, n_ops=6)
    result = solver(*(clamped[k] for k in ("leaf_m", "leaf_e", "num_operands", "p_op", "p_left", "p_right", "p_tgt")))
    loss, coverage = answer_loss(SimpleNamespace(**{k: getattr(result, k)[:1] for k in ("ans_m", "ans_e", "ans_p")},
                                                 failure_p=result.failure_p[:1]), ["7"])
    assert coverage == 1.
    loss.backward()
    assert logits["p_left"].grad[0, 0, :4].abs().sum() > 0               # number pointer gets answer signal
    assert logits["p_right"].grad[0, 1, :4].abs().sum() > 0              # constant pointer too
    assert logits["p_op"].grad[0].abs().sum() == 0                       # operation is input, not learned
    assert logits["p_left"].grad[0, 1].abs().sum() == 0                  # result wiring is input


def test_order_loss_scores_ops_and_result_wiring_only_and_vanishes_without_a_program():
    logits, out = laws()
    loss = order_loss(out, [PROGRAM, None])
    op = -out["p_op"][0, [0, 1, 2], [2, 0, 5]].log().mean()
    wiring = -torch.stack([out["p_tgt"][0, 0, 4], out["p_tgt"][0, 1, 5], out["p_left"][0, 1, 4]]).log().mean()
    assert torch.allclose(loss, op + wiring)
    loss.backward()
    assert logits["p_left"].grad[0, 0].abs().sum() == 0                  # text-number pointer: answer only
    assert logits["p_right"].grad[0].abs().sum() == 0                    # constant pointers: answer only
    assert all(logits[k].grad[1].abs().sum() == 0 for k in logits)       # row without a program
    assert order_loss(out, [None, None]) == 0


@pytest.mark.parametrize("supervision,extra", [
    ({"answers": True, "program": "none"}, {"order_supervision": "ce"}),
    ({"answers": True, "program": "direct"}, {}),
    ({"answers": True, "program": "direct"}, {"order_supervision": "ce", "eval_oracle_programs": ["x"]}),
    ({"answers": True, "program": "direct"}, {"order_supervision": "clamp"}),
])
def test_undeclared_or_leaking_order_configs_are_refused(supervision, extra):
    with pytest.raises(ValueError):
        ArithmeticSpace({"supervision": supervision, **extra})


def test_only_the_oracle_arm_feeds_a_program_at_prediction(monkeypatch):
    class Solver:
        def __call__(self, m, e, n, p_op, *laws):
            return SimpleNamespace(answer_m=p_op.argmax(-1)[:, 0], answer_e=torch.zeros(1, dtype=torch.long),
                                   answer_valid=torch.tensor([True]), confidence=p_op.max(-1).values[:, 0])

    class Head(torch.nn.Module):
        n_latent, solver = T, Solver()

        def read(self, hidden, attention, m, e, n, **kw):
            return laws(1)[1]

    monkeypatch.setattr(module, "run_llm", lambda trunk, head, inputs: (torch.zeros(1, 2, 3), inputs["attention_mask"], torch.zeros(1, T, 3)))
    rows = [{"id": "q", "input": {"question": "public only"}, "metadata": {"group": "q"}}]
    outputs = {}
    for order in (None, "ce", "clamp"):
        backend = object.__new__(ArithmeticSpace)
        backend.device, backend.cfg, backend.oracle = "cpu", {"order_supervision": order}, {"q": PROGRAM}
        backend.model = module.ArithmeticSpaceModel(torch.nn.Identity(), Head(), lambda ids: (ids, ids, ids, torch.tensor([4])))
        backend.tokens = lambda rows: {"input_ids": torch.tensor([[3, 2]]), "attention_mask": torch.ones(1, 2)}
        outputs[order] = backend.predict(rows, readout="soft")[0]
    assert outputs["ce"] == outputs[None]
    assert outputs["clamp"]["pred"] == "2" and outputs["clamp"]["conf"] == 1. and outputs["clamp"]["oracle_order"]
    assert "oracle_order" not in outputs["ce"]

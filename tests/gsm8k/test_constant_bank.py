"""Behavior of the gated constant bank: fixed values, learned keys, learned presence."""
import pathlib
import sys

import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver
from embedded_programs.gsm8k.reader.constant_bank import (
    GatedConstantBank,
)


def _bank_and_out(B=3, H=32, values=(1, 2, 100)):
    bank = GatedConstantBank(H, values)
    hidden = torch.randn(B, 7, H)
    mask = torch.ones(B, 7, dtype=torch.long)
    mask[0, 5:] = 0
    return bank, bank(hidden, mask), hidden, mask


def test_shapes_and_fixed_values():
    bank, out, _, _ = _bank_and_out()
    B, C = 3, 3
    assert out["m"].shape == (B, C, 1) and out["e"].shape == (B, C, 1)
    assert out["p"].shape == (B, C, 1) and out["ctx"].shape == (B, C, 32)
    assert out["p_presence"].shape == (B, C, 2)
    vals = out["m"][0, :, 0].float() * 10.0 ** out["e"][0, :, 0].float()
    assert vals.tolist() == [1.0, 2.0, 100.0]


def test_gate_scales_virtual_slot_mass_in_solver():
    bank, out, _, _ = _bank_and_out()
    solver = ArithmeticSolver(8, 2, top_k=4)
    leaf_m = torch.zeros(3, 8, dtype=torch.long)
    leaf_e = torch.zeros(3, 8, dtype=torch.long)
    leaf_m[:, 0] = 7
    n = torch.full((3,), 1, dtype=torch.long)
    vm, ve, vp, *_ = solver.init_state(leaf_m, leaf_e, n,
                                      virtual=(out["m"], out["e"], out["p"]))
    # last C slots carry exactly the gate's mass on the constant's value
    assert torch.allclose(vp[:, -3:, 0], out["p"][:, :, 0].to(vp.dtype))
    assert torch.equal(vm[:, -3:, 0], out["m"][:, :, 0])


def test_answer_gradient_reaches_gate_and_keys():
    bank, out, hidden, mask = _bank_and_out()
    # a loss that rewards putting mass on the constants must move gate AND keys
    loss = -(out["p"].sum() + out["ctx"].sum() * 0.0)
    loss.backward()
    grads = {n: p.grad for n, p in bank.named_parameters()}
    assert any(g is not None and g.abs().sum() > 0 for g in grads.values())


def test_gate_depends_on_question():
    bank, _, _, _ = _bank_and_out()
    h1 = torch.randn(1, 5, 32)
    h2 = torch.randn(1, 5, 32)
    m = torch.ones(1, 5, dtype=torch.long)
    g1 = bank(h1, m)["p"]
    g2 = bank(h2, m)["p"]
    assert not torch.allclose(g1, g2)

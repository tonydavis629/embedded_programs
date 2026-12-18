"""Behavioural tests for the coordinate-grammar interpreter.

The contract under test: the LM emits atom *coordinates* and the interpreter
assigns canonical first-appearance numbering in-graph, so identical coordinates
become the same variable (coreference) and the DPLL verdict is correct — without
the LM ever maintaining a global symbol table. We assert on observable behaviour
(variable count, DPLL verdict), not internal tensor layout.
"""
from __future__ import annotations

import pytest
import torch

from embedded_programs.sat.program import DPLL
from embedded_programs.sat.program.coord_interpreter import SatCoordInterpreter
from tests.resources import needs_gemma

pytestmark = needs_gemma

_BYTE_CACHE = "data/raw/tokenized/qwen_sat_cot_interp/byte_table.pt"


@pytest.fixture(scope="module")
def tok_interp_solver():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        "models/gemma4_e4b_it", trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cache = _BYTE_CACHE.replace(".pt", f"_v{int(tok.vocab_size)}.pt")
    interp = SatCoordInterpreter(tok, n_max=90, m_max=50, k_max=9, cache_path=cache)
    solver = DPLL(n_max=90, m_max=50, k_max=9, d_max=5, max_steps=31)
    return tok, interp, solver


def _abi(tok, interp, program: str):
    ids = tok(program, return_tensors="pt", add_special_tokens=False).input_ids
    return interp.forward(ids)


def _verdict(tok, interp, solver, program: str):
    out = _abi(tok, interp, program)
    d = solver({k: out[k] for k in ("clauses", "n_vars", "n_clauses")})
    if bool(d["overflow_flag"][0]):
        return None
    return bool(d["sat_flag"][0])


def test_coreference_collapses_repeated_atoms(tok_interp_solver):
    tok, interp, solver = tok_interp_solver
    # three clauses but only TWO distinct atoms (0.0.0 and 1.1.1 reused)
    prog = "<SAT_PROGRAM>\nCLAUSE 0.0.0 1.1.1\nCLAUSE -0.0.0 1.1.1\nCLAUSE 0.0.0 -1.1.1\n</SAT_PROGRAM>"
    out = _abi(tok, interp, prog)
    assert bool(out["valid"][0])
    assert int(out["n_clauses"][0]) == 3
    assert int(out["n_vars"][0]) == 2  # reuse, not 6 fresh variables


def test_distinct_atoms_get_distinct_numbers(tok_interp_solver):
    tok, interp, solver = tok_interp_solver
    prog = "<SAT_PROGRAM>\nCLAUSE 0.0.0 0.0.1\nCLAUSE 0.1.0 1.0.0\n</SAT_PROGRAM>"
    out = _abi(tok, interp, prog)
    assert int(out["n_vars"][0]) == 4  # four distinct coordinate tuples


def test_unsat_chain_is_unsat(tok_interp_solver):
    tok, interp, solver = tok_interp_solver
    # x -> y -> z, z forced false, x forced true  =>  UNSAT
    # (x), (-x|y), (-y|z), (-z)   with x=0.0.0 y=0.0.1 z=0.0.2
    prog = ("<SAT_PROGRAM>\nCLAUSE 0.0.0\nCLAUSE -0.0.0 0.0.1\n"
            "CLAUSE -0.0.1 0.0.2\nCLAUSE -0.0.2\n</SAT_PROGRAM>")
    assert _verdict(tok, interp, solver, prog) is False


def test_satisfiable_program_is_sat(tok_interp_solver):
    tok, interp, solver = tok_interp_solver
    prog = "<SAT_PROGRAM>\nCLAUSE 0.0.0 0.0.1\nCLAUSE -0.0.0 0.0.1\n</SAT_PROGRAM>"  # y true satisfies both
    assert _verdict(tok, interp, solver, prog) is True


def test_negation_shares_variable(tok_interp_solver):
    tok, interp, solver = tok_interp_solver
    # (a) and (-a) over the SAME atom => UNSAT only if they share the variable
    prog = "<SAT_PROGRAM>\nCLAUSE 2.3.1\nCLAUSE -2.3.1\n</SAT_PROGRAM>"
    out = _abi(tok, interp, prog)
    assert int(out["n_vars"][0]) == 1
    assert _verdict(tok, interp, solver, prog) is False

"""DPLL compiler artifacts for fixed tensor registers.

This module describes the fixed DPLL register layout and loop lowering. The
torch ``nn.Module`` runtime is defined in ``compiled_models.dpll``.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class DPLLSpec:
    """Readable compiler spec for bounded DPLL over static CNF registers."""

    n_max: int = 90
    m_max: int = 50
    k_max: int = 9
    d_max: int = 5
    max_steps: int | None = 31


@dataclass(frozen=True)
class DPLLCompilerManifest:
    """Summary of the DPLL residual/register layout and loop lowering."""

    register_bands: tuple[str, ...]
    loop_blocks: tuple[str, ...]
    output_bands: tuple[str, ...]


def compile_dpll(spec: DPLLSpec | None = None) -> DPLLCompilerManifest:
    """Compile a DPLL spec into a manifest consumed by solver modules."""
    spec = spec or DPLLSpec()
    return DPLLCompilerManifest(
        register_bands=(
            f"clauses[B,{spec.m_max},{spec.k_max}]",
            "n_vars[B]",
            "n_clauses[B]",
            f"assignment[B,{spec.n_max}]",
            f"stack[B,{spec.d_max},{spec.n_max}]",
            "stack_size[B]",
        ),
        loop_blocks=(
            "clause_state_reduction",
            "unit_propagation_fixpoint",
            "pure_literal_pass",
            "branch_selection",
            "stack_pop_push",
            "output_bank_packing",
        ),
        output_bands=(
            "decision_logits[3]",
            "decision_flags[3]",
            f"assignment[{spec.n_max}]",
            "summary[10]",
        ),
    )


def compile_satbench(schema):
    """Emit the canonical DPLL register tensors from a readable bounded-search schema."""
    from embedded_programs.compilers.registers import build_static_register_layout

    if schema['algorithm'] != 'bounded_dpll':
        raise ValueError('unsupported SAT search algorithm')
    steps = schema['d_max'] if schema['max_steps'] is None else schema['max_steps']
    if steps < 0:
        raise ValueError('DPLL search steps must be nonnegative')
    return build_static_register_layout(**{k: schema[k] for k in ('n_max', 'm_max', 'k_max', 'd_max')})


__all__ = ["DPLLCompilerManifest", "DPLLSpec", "compile_dpll", "compile_satbench"]

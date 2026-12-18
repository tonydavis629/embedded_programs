"""Compiler-backed DPLL SAT solver with static tensor register I/O."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compilers.dpll import (
    DPLLCompilerManifest,
    DPLLSpec,
    compile_dpll,
)


class DPLL(nn.Module):
    """Reusable fixed-register compiled SAT solver.

    The solver accepts signed CNF literal registers shaped ``[B, M_MAX, K_MAX]``
    with zero padding. Compiler functions supply the readable register/loop
    manifest; this module owns the torch runtime, registered buffers, and
    public solver API.
    """

    def __init__(
        self,
        *,
        n_max: int = 90,
        m_max: int = 50,
        k_max: int = 9,
        d_max: int = 5,
        max_steps: int | None = 31,
        manifest: DPLLCompilerManifest | None = None,
    ) -> None:
        super().__init__()
        from embedded_programs.compilers.dpll import compile_satbench
        from embedded_programs.compilers.solver_schemas import satbench_schema

        schema = satbench_schema(n_max=n_max, m_max=m_max, k_max=k_max, d_max=d_max, max_steps=max_steps)
        self._install(schema, compile_satbench(schema), manifest)

    def _install(self, schema, tensors, manifest=None):
        self.n_max = int(schema['n_max'])
        self.m_max = int(schema['m_max'])
        self.k_max = int(schema['k_max'])
        self.d_max = int(schema['d_max'])
        self.max_steps = int(self.d_max if schema['max_steps'] is None else schema['max_steps'])
        self.manifest = manifest or compile_dpll(
            DPLLSpec(
                n_max=self.n_max,
                m_max=self.m_max,
                k_max=self.k_max,
                d_max=self.d_max,
                max_steps=self.max_steps,
            )
        )

        for name, value in tensors.items():
            self.register_buffer(name, value.detach().clone())

    @classmethod
    def from_compiled(cls, schema, tensors):
        """Attach the saved register tensors to the same bounded DPLL transitions."""
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model._install(schema, tensors)
        return model

    def pack_cnf_batch(
        self,
        batch_clauses: list[list[list[int]]],
        *,
        n_vars: list[int] | torch.Tensor | None = None,
        device: torch.device | str | None = None,
    ) -> dict[str, torch.Tensor]:
        """Pack Python CNF records into the fixed static register interface."""
        batch_size = len(batch_clauses)
        clauses = torch.zeros(
            (batch_size, self.m_max, self.k_max),
            dtype=torch.long,
            device=device,
        )
        n_clauses = torch.zeros(batch_size, dtype=torch.long, device=device)
        inferred_vars = torch.zeros(batch_size, dtype=torch.long, device=device)

        for batch_idx, cnf in enumerate(batch_clauses):
            if len(cnf) > self.m_max:
                raise ValueError(f"CNF has {len(cnf)} clauses, exceeds M_MAX={self.m_max}")
            n_clauses[batch_idx] = len(cnf)
            max_var = 0
            for clause_idx, clause in enumerate(cnf):
                if len(clause) > self.k_max:
                    raise ValueError(
                        f"Clause has {len(clause)} literals, exceeds K_MAX={self.k_max}",
                    )
                for lit_idx, lit in enumerate(clause):
                    lit = int(lit)
                    if lit == 0:
                        raise ValueError("Literal id 0 is reserved for padding")
                    max_var = max(max_var, abs(lit))
                    if abs(lit) > self.n_max:
                        raise ValueError(f"Literal {lit} exceeds N_MAX={self.n_max}")
                    clauses[batch_idx, clause_idx, lit_idx] = lit
            inferred_vars[batch_idx] = max_var

        if n_vars is None:
            n_vars_tensor = inferred_vars
        else:
            n_vars_tensor = torch.as_tensor(n_vars, dtype=torch.long, device=device)
            if n_vars_tensor.ndim == 0:
                n_vars_tensor = n_vars_tensor.reshape(1).expand(batch_size)
            if n_vars_tensor.shape != (batch_size,):
                raise ValueError(f"n_vars must have shape {(batch_size,)}, got {tuple(n_vars_tensor.shape)}")
            if bool((n_vars_tensor > self.n_max).any()):
                raise ValueError(f"n_vars exceeds N_MAX={self.n_max}")

        return {
            "clauses": clauses,
            "n_vars": n_vars_tensor.clamp(min=0, max=self.n_max),
            "n_clauses": n_clauses,
        }

    def solve_hard(self, clauses: list[list[int]], *, n_vars: int | None = None) -> dict[str, Any]:
        """Solve one Python CNF by packing it and invoking ``forward``."""
        if n_vars is None:
            n_vars = max((abs(lit) for clause in clauses for lit in clause), default=0)
        with torch.no_grad():
            registers = self.pack_cnf_batch([clauses], n_vars=[n_vars], device=self.variable_ids.device)
            output = self.forward(registers)
        return {
            "sat": bool(output["sat_flag"][0].item()),
            "unsat": bool(output["unsat_flag"][0].item()),
            "overflow": bool(output["overflow_flag"][0].item()),
            "assignment": output["assignment"][0].cpu().tolist(),
            "decision_logits": output["decision_logits"][0].cpu().tolist(),
            "summary": output["summary"][0].cpu().tolist(),
            "nodes": int(output["summary"][0, 0].item()),
            "max_stack": int(output["summary"][0, 1].item()),
        }

    def forward(self, registers: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Run bounded DPLL over static CNF registers.

        Each step of the main loop, applied in parallel across the batch:
          1. For rows still open and with a non-empty stack, pop the top
             partial assignment.
          2. ``_simplify``: run unit propagation to fixpoint, then one
             pure-literal pass. May flag a conflict.
          3. Inspect clause states. Conflict -> drop this branch (next
             iteration will pop the sibling). All clauses satisfied ->
             freeze the assignment and mark SAT.
          4. Otherwise pick the next unassigned variable and push both
             phases onto the stack (negative pushed first so the
             positive sibling is popped/tried first). If the stack
             cannot fit two more entries, mark overflow.

        After ``max_steps``, rows still open are classified: empty stack
        -> UNSAT, non-empty stack -> overflow.
        """
        clauses = registers["clauses"].to(dtype=torch.long)
        if clauses.ndim != 3:
            raise ValueError("clauses must have shape [B, M_MAX, K_MAX]")
        if clauses.shape[1:] != (self.m_max, self.k_max):
            raise ValueError(
                f"Expected clauses shape [B, {self.m_max}, {self.k_max}], got {tuple(clauses.shape)}",
            )

        batch_size = clauses.shape[0]
        device = clauses.device
        n_vars = registers.get("n_vars")
        if n_vars is None:
            n_vars = clauses.abs().amax(dim=(1, 2)).to(device=device, dtype=torch.long)
        else:
            n_vars = n_vars.to(device=device, dtype=torch.long)
        n_vars = n_vars.reshape(batch_size).clamp(min=0, max=self.n_max)

        n_clauses = registers.get("n_clauses")
        if n_clauses is None:
            n_clauses = (clauses.abs().sum(dim=-1) > 0).sum(dim=-1)
        else:
            n_clauses = n_clauses.to(device=device, dtype=torch.long)
        n_clauses = n_clauses.reshape(batch_size).clamp(min=0, max=self.m_max)

        stack = torch.zeros(
            (batch_size, self.d_max, self.n_max),
            dtype=torch.int32,  # assignment values are -1/0/+1; int32 (not int8) so ONNX Where is runnable
            device=device,
        )
        stack_size = torch.ones(batch_size, dtype=torch.long, device=device)
        sat_flag = torch.zeros(batch_size, dtype=torch.bool, device=device)
        unsat_flag = torch.zeros(batch_size, dtype=torch.bool, device=device)
        overflow_flag = torch.zeros(batch_size, dtype=torch.bool, device=device)
        final_assignment = torch.zeros(batch_size, self.n_max, dtype=torch.int32, device=device)
        nodes = torch.zeros(batch_size, dtype=torch.long, device=device)
        max_stack = stack_size.clone()

        for _ in range(self.max_steps):
            open_rows = ~(sat_flag | unsat_flag | overflow_flag)
            unsat_flag = unsat_flag | (open_rows & (stack_size <= 0))
            pending = open_rows & (stack_size > 0)

            pop_idx = (stack_size - 1).clamp(min=0, max=self.d_max - 1)
            gather_idx = pop_idx.view(batch_size, 1, 1).expand(batch_size, 1, self.n_max)
            current = stack.gather(dim=1, index=gather_idx).squeeze(1)
            stack_size = torch.where(pending, stack_size - 1, stack_size)
            nodes = nodes + pending.to(dtype=torch.long)

            current, conflict = self._simplify(clauses, current, n_vars, n_clauses)
            state = self._clause_state(clauses, current, n_vars, n_clauses)
            conflict = conflict | state["any_conflict"]
            all_satisfied = state["all_satisfied"]

            newly_sat = pending & ~conflict & all_satisfied
            final_assignment = torch.where(newly_sat.view(batch_size, 1), current, final_assignment)
            sat_flag = sat_flag | newly_sat

            branch_rows = pending & ~newly_sat & ~conflict
            branch_var, has_branch = self._choose_branch_var(clauses, current, n_vars, n_clauses)
            can_push = (stack_size + 2) <= self.d_max
            push_rows = branch_rows & has_branch & can_push
            overflow_flag = overflow_flag | (branch_rows & has_branch & ~can_push)

            false_assignment = self._assign_variable(current, branch_var, -1)
            true_assignment = self._assign_variable(current, branch_var, 1)
            stack = self._write_stack(stack, stack_size, false_assignment, push_rows)
            stack = self._write_stack(stack, stack_size + 1, true_assignment, push_rows)
            stack_size = torch.where(push_rows, stack_size + 2, stack_size)
            max_stack = torch.maximum(max_stack, stack_size)

        open_rows = ~(sat_flag | unsat_flag | overflow_flag)
        unsat_flag = unsat_flag | (open_rows & (stack_size <= 0))
        overflow_flag = overflow_flag | (open_rows & (stack_size > 0))

        final_state = self._clause_state(clauses, final_assignment, n_vars, n_clauses)
        unassigned = ((final_assignment == 0) & self._active_var_mask(n_vars)).sum(dim=-1)
        summary = torch.stack(
            [
                nodes,
                max_stack,
                n_vars,
                n_clauses,
                unassigned.to(dtype=torch.long),
                final_state["clause_satisfied"].sum(dim=-1),
                final_state["clause_conflict"].sum(dim=-1),
                stack_size,
                torch.full_like(nodes, self.max_steps),
                torch.full_like(nodes, self.d_max),
            ],
            dim=-1,
        )

        decision_logits = torch.stack(
            [
                torch.where(sat_flag, torch.full_like(nodes, 10), torch.full_like(nodes, -10)),
                torch.where(unsat_flag, torch.full_like(nodes, 10), torch.full_like(nodes, -10)),
                torch.where(overflow_flag, torch.full_like(nodes, 10), torch.full_like(nodes, -10)),
            ],
            dim=-1,
        ).to(dtype=torch.float32)
        decision_flags = torch.stack([sat_flag, unsat_flag, overflow_flag], dim=-1).to(dtype=torch.float32)
        output_bank = torch.cat(
            [
                decision_logits,
                decision_flags,
                final_assignment.to(dtype=torch.float32),
                summary.to(dtype=torch.float32),
            ],
            dim=-1,
        )
        return {
            "decision_logits": decision_logits,
            "sat_flag": sat_flag,
            "unsat_flag": unsat_flag,
            "overflow_flag": overflow_flag,
            "assignment": final_assignment,
            "summary": summary,
            "output_bank": output_bank,
        }

    def _active_var_mask(self, n_vars: torch.Tensor) -> torch.Tensor:
        """Boolean ``[B, N_MAX]`` mask: variable slots within ``n_vars``."""
        return self.variable_ids.to(device=n_vars.device).view(1, self.n_max) <= n_vars.view(-1, 1)

    def _clause_active_mask(self, n_clauses: torch.Tensor) -> torch.Tensor:
        """Boolean ``[B, M_MAX]`` mask: clause slots within ``n_clauses``."""
        return self.clause_ids.to(device=n_clauses.device).view(1, self.m_max) < n_clauses.view(-1, 1)

    def _aggregate_by_variable(
        self,
        clauses: torch.Tensor,
        mask: torch.Tensor,
        n_vars: torch.Tensor,
    ) -> torch.Tensor:
        """OR-reduce a ``[B, M_MAX, K_MAX]`` boolean mask onto variable slots.

        Returns ``[B, N_MAX]`` true where any literal position selected by
        ``mask`` references that variable (and the variable is active).
        Used to project per-literal facts (e.g. "this literal is the unit
        of its clause") onto per-variable assignments.
        """
        batch_size = clauses.shape[0]
        lit_abs = clauses.abs()
        var_idx = (lit_abs - 1).clamp(min=0, max=self.n_max - 1).reshape(batch_size, -1)
        values = mask.reshape(batch_size, -1).to(dtype=torch.float32)
        totals = torch.zeros(batch_size, self.n_max, dtype=torch.float32, device=clauses.device)
        totals = totals.scatter_add(dim=1, index=var_idx, src=values)
        return (totals > 0) & self._active_var_mask(n_vars)

    def _clause_state(
        self,
        clauses: torch.Tensor,
        assignment: torch.Tensor,
        n_vars: torch.Tensor,
        n_clauses: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Per-clause + per-literal status under the current assignment.

        Returns:
            lit_valid          [B, M, K]  literal slot is in an active
                                          clause and references an
                                          active variable
            lit_satisfied      [B, M, K]  literal evaluates true
            lit_unassigned     [B, M, K]  literal's variable is unset
            clause_active      [B, M]     clause slot is in use
            clause_satisfied   [B, M]     at least one literal is true
            clause_conflict    [B, M]     active, unsatisfied, no
                                          unassigned literal left
            any_conflict       [B]        any active clause is in conflict
            all_satisfied      [B]        every active clause is satisfied
        """
        batch_size = clauses.shape[0]
        clause_active = self._clause_active_mask(n_clauses)
        lit_abs = clauses.abs()
        var_idx = (lit_abs - 1).clamp(min=0, max=self.n_max - 1)
        assigned = assignment.gather(dim=1, index=var_idx.reshape(batch_size, -1)).reshape_as(clauses)
        lit_sign = torch.sign(clauses).to(dtype=assignment.dtype)
        lit_valid = (
            clause_active.unsqueeze(-1)
            & (lit_abs > 0)
            & (lit_abs <= n_vars.view(batch_size, 1, 1))
        )
        lit_satisfied = lit_valid & (assigned == lit_sign)
        lit_unassigned = lit_valid & (assigned == 0)
        clause_satisfied = clause_active & lit_satisfied.any(dim=-1)
        clause_conflict = clause_active & ~clause_satisfied & ~lit_unassigned.any(dim=-1)
        all_satisfied = (~clause_active | clause_satisfied).all(dim=-1)
        return {
            "lit_valid": lit_valid,
            "lit_satisfied": lit_satisfied,
            "lit_unassigned": lit_unassigned,
            "clause_active": clause_active,
            "clause_satisfied": clause_satisfied,
            "clause_conflict": clause_conflict,
            "any_conflict": clause_conflict.any(dim=-1),
            "all_satisfied": all_satisfied,
        }

    def _simplify(
        self,
        clauses: torch.Tensor,
        assignment: torch.Tensor,
        n_vars: torch.Tensor,
        n_clauses: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run BCP to fixpoint, then one pure-literal sweep.

        Unit propagation is iterated ``n_max`` times, which is enough for
        a full propagation chain since each round can only assign at
        least one new variable per row before quiescing. Returns the
        propagated assignment and a per-row conflict flag; rows already
        in conflict are frozen via the ``active`` mask.
        """
        batch_size = clauses.shape[0]
        conflict = torch.zeros(batch_size, dtype=torch.bool, device=clauses.device)
        current = assignment
        for _ in range(self.n_max):
            current, step_conflict = self._unit_propagation_step(
                clauses,
                current,
                n_vars,
                n_clauses,
                active=~conflict,
            )
            conflict = conflict | step_conflict

        current = self._pure_literal_step(
            clauses,
            current,
            n_vars,
            n_clauses,
            active=~conflict,
        )
        return current, conflict

    def _unit_propagation_step(
        self,
        clauses: torch.Tensor,
        assignment: torch.Tensor,
        n_vars: torch.Tensor,
        n_clauses: torch.Tensor,
        *,
        active: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One BCP pass.

        For every active, unresolved clause with exactly one unassigned
        literal, force that variable to the polarity that satisfies the
        clause. A row is flagged as a conflict if two unit clauses
        require opposite phases of the same variable, or if a unit
        clause requires a phase incompatible with an existing
        assignment.
        """
        state = self._clause_state(clauses, assignment, n_vars, n_clauses)
        unresolved = state["clause_active"] & ~state["clause_satisfied"] & ~state["clause_conflict"]
        unit_clause = unresolved & (state["lit_unassigned"].sum(dim=-1) == 1) & active.view(-1, 1)
        unit_lit = unit_clause.unsqueeze(-1) & state["lit_unassigned"]
        pos_req = self._aggregate_by_variable(clauses, unit_lit & (clauses > 0), n_vars)
        neg_req = self._aggregate_by_variable(clauses, unit_lit & (clauses < 0), n_vars)

        assigned_pos = assignment == 1
        assigned_neg = assignment == -1
        variable_conflict = (
            (pos_req & neg_req)
            | (pos_req & assigned_neg)
            | (neg_req & assigned_pos)
        )
        conflict = (variable_conflict.any(dim=-1) | state["any_conflict"]) & active

        desired = torch.zeros_like(assignment)
        desired = torch.where(pos_req, torch.ones_like(desired), desired)
        desired = torch.where(neg_req, -torch.ones_like(desired), desired)
        write = (assignment == 0) & (desired != 0) & active.view(-1, 1)
        updated = torch.where(write, desired, assignment)
        return updated, conflict

    def _pure_literal_step(
        self,
        clauses: torch.Tensor,
        assignment: torch.Tensor,
        n_vars: torch.Tensor,
        n_clauses: torch.Tensor,
        *,
        active: torch.Tensor,
    ) -> torch.Tensor:
        """Assign every unassigned variable that appears in only one polarity
        across the unresolved clauses. Pure-literal assignments preserve
        satisfiability so they can be applied without a branch."""
        state = self._clause_state(clauses, assignment, n_vars, n_clauses)
        unresolved = state["clause_active"] & ~state["clause_satisfied"] & ~state["clause_conflict"]
        live_lits = unresolved.unsqueeze(-1) & state["lit_unassigned"] & active.view(-1, 1, 1)
        pos_seen = self._aggregate_by_variable(clauses, live_lits & (clauses > 0), n_vars)
        neg_seen = self._aggregate_by_variable(clauses, live_lits & (clauses < 0), n_vars)
        pure_pos = pos_seen & ~neg_seen & (assignment == 0)
        pure_neg = neg_seen & ~pos_seen & (assignment == 0)
        desired = torch.zeros_like(assignment)
        desired = torch.where(pure_pos, torch.ones_like(desired), desired)
        desired = torch.where(pure_neg, -torch.ones_like(desired), desired)
        return torch.where(desired != 0, desired, assignment)

    def _choose_branch_var(
        self,
        clauses: torch.Tensor,
        assignment: torch.Tensor,
        n_vars: torch.Tensor,
        n_clauses: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pick the next variable to branch on.

        Heuristic: scan ``clauses`` in (clause, literal) row-major order
        and pick the first unassigned literal in the first unresolved
        clause. Deterministic and cheap; no VSIDS or activity scoring.
        Returns the variable index and a per-row flag indicating that a
        candidate was found.
        """
        batch_size = clauses.shape[0]
        state = self._clause_state(clauses, assignment, n_vars, n_clauses)
        unresolved = state["clause_active"] & ~state["clause_satisfied"] & ~state["clause_conflict"]
        candidates = unresolved.unsqueeze(-1) & state["lit_unassigned"]
        flat_candidates = candidates.reshape(batch_size, -1)
        flat_positions = torch.arange(
            self.m_max * self.k_max,
            dtype=torch.long,
            device=clauses.device,
        ).view(1, -1)
        sentinel = torch.full_like(flat_positions, self.m_max * self.k_max)
        chosen_pos = torch.where(flat_candidates, flat_positions, sentinel).min(dim=-1).values
        has_branch = chosen_pos < (self.m_max * self.k_max)
        lit_abs = clauses.abs()
        flat_var = (lit_abs - 1).clamp(min=0, max=self.n_max - 1).reshape(batch_size, -1)
        safe_pos = chosen_pos.clamp(min=0, max=self.m_max * self.k_max - 1)
        branch_var = flat_var.gather(dim=1, index=safe_pos.view(batch_size, 1)).squeeze(1)
        return branch_var, has_branch

    def _assign_variable(self, assignment: torch.Tensor, var_idx: torch.Tensor, value: int) -> torch.Tensor:
        """Set ``assignment[batch, var_idx] = value`` per row, leaving the
        rest of the assignment untouched. Implemented with a one-hot
        selector so it composes inside vectorised control flow."""
        selector = F.one_hot(var_idx.clamp(min=0, max=self.n_max - 1), self.n_max).to(dtype=torch.bool)
        fill = torch.full_like(assignment, int(value))
        return torch.where(selector, fill, assignment)

    def _write_stack(
        self,
        stack: torch.Tensor,
        stack_pos: torch.Tensor,
        value: torch.Tensor,
        write_rows: torch.Tensor,
    ) -> torch.Tensor:
        """Write ``value`` into ``stack[batch, stack_pos]`` for rows where
        ``write_rows`` is true; other rows and other stack slots are
        left unchanged."""
        pos_selector = F.one_hot(stack_pos.clamp(min=0, max=self.d_max - 1), self.d_max).to(dtype=torch.bool)
        write_mask = write_rows.view(-1, 1, 1) & pos_selector.unsqueeze(-1)
        return torch.where(write_mask, value.unsqueeze(1), stack)


__all__ = ["DPLL", "DPLLSpec", "compile_dpll"]

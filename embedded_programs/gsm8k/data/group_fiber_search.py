"""Executor-native search for one arithmetic program shared by sibling rows.

Unlike the answer-derived raw-fiber search, this module never models values with Python
rationals. Every candidate operation is evaluated by the same fixed-scale tensor kernel as
the compiled solver. States retain the executor's exact stored ``(mantissa, exponent)``
representation; canonicalization is reserved for the final answer comparison.
"""
from __future__ import annotations

import hashlib
import heapq
import time
from dataclasses import dataclass
from typing import Iterator

import torch

from embedded_programs.gsm8k.program.arith_kernels import apply_binop, canonicalize
from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver
from embedded_programs.compilers._ops import OP_ADD, OP_DIV, OP_MUL, OP_SUB
from embedded_programs.gsm8k.data.fiber_search import verify_programs

_COMMUTATIVE = (OP_ADD, OP_MUL)
_OPS = (OP_ADD, OP_SUB, OP_MUL, OP_DIV)
Signature = tuple
StateKey = tuple[tuple[int, ...], tuple[int, ...]]


@dataclass(frozen=True)
class GroupSearchLimits:
    """Hard bounds for a single sibling-vector search call."""

    max_depth: int = 8
    candidate_budget: int = 500_000
    state_cap: int = 512
    program_cap: int = 48
    allow_reuse: bool = False
    batch_size: int = 4096
    deadline_s: float = 90.0


@dataclass(eq=True)
class GroupSearchResult:
    programs: list[list[list[int]]]
    first_hit_depth: int | None
    stats: dict[str, object]


class _Reservoir:
    """Order-independent min-hash sample with one canonical signature per state."""

    def __init__(self, cap: int) -> None:
        self.cap = max(0, int(cap))
        self.items: dict[StateKey, Signature] = {}
        self.scores: dict[StateKey, int] = {}
        self.heap: list[tuple[int, StateKey]] = []
        self.dropped = 0

    @staticmethod
    def score(key: StateKey) -> int:
        raw = repr(key).encode("ascii")
        return int.from_bytes(hashlib.blake2b(raw, digest_size=16).digest(), "big")

    def add(self, key: StateKey, signature: Signature) -> None:
        if key in self.items:
            if signature < self.items[key]:
                self.items[key] = signature
            return
        if self.cap == 0:
            self.dropped += 1
            return
        score = self.score(key)
        if len(self.items) < self.cap:
            self._insert(key, signature, score)
            return
        worst_score = -self.heap[0][0]
        worst_key = self.heap[0][1]
        if (score, key) >= (worst_score, worst_key):
            self.dropped += 1
            return
        heapq.heappop(self.heap)
        del self.items[worst_key]
        del self.scores[worst_key]
        self.dropped += 1
        self._insert(key, signature, score)

    def _insert(self, key: StateKey, signature: Signature, score: int) -> None:
        self.items[key] = signature
        self.scores[key] = score
        heapq.heappush(self.heap, (-score, key))


@dataclass(frozen=True)
class _Candidate:
    op: int
    left: StateKey
    right: StateKey
    signature: Signature
    mask: int


def _compile_signature(signature: Signature, width: int) -> list[list[int]]:
    """Lower a canonical tree signature to executable slot-DAG rows."""
    rows: list[list[int]] = []

    def emit(node: Signature) -> int:
        if node[0] == -1:
            return int(node[1])
        left = emit(node[1])
        right = emit(node[2])
        target = width + len(rows)
        rows.append([int(node[0]), left, right, target])
        return target

    emit(signature)
    return rows


def _candidates(levels, depth: int, allow_reuse: bool) -> Iterator[_Candidate]:
    """Yield each canonical expression construction in stable order."""
    for left_depth in range(depth):
        right_depth = depth - 1 - left_depth
        for left_mask in sorted(levels[left_depth]):
            for right_mask in sorted(levels[right_depth]):
                if not allow_reuse and left_mask & right_mask:
                    continue
                left_items = sorted(levels[left_depth][left_mask].items(),
                                    key=lambda item: (item[1], item[0]))
                right_items = sorted(levels[right_depth][right_mask].items(),
                                     key=lambda item: (item[1], item[0]))
                for left, left_sig in left_items:
                    for right, right_sig in right_items:
                        for op in _OPS:
                            if op in _COMMUTATIVE and right_sig < left_sig:
                                continue
                            yield _Candidate(op, left, right,
                                             (op, left_sig, right_sig),
                                             left_mask | right_mask)


def _chunks(iterator: Iterator[_Candidate], size: int):
    while True:
        chunk = []
        try:
            for _ in range(size):
                chunk.append(next(iterator))
        except StopIteration:
            pass
        if chunk:
            yield chunk
        if len(chunk) < size:
            return


def _verified_hits(signatures, width, rows_m, rows_e, target_m, target_e, max_depth):
    programs = [_compile_signature(signature, width) for signature in sorted(signatures)]
    if not programs:
        return [], 0
    solver = ArithmeticSolver.from_operands(width, max(1, max_depth))
    keep = [True] * len(programs)
    for ms, es, tm, te in zip(rows_m, rows_e, target_m, target_e):
        verdicts = verify_programs(
            solver,
            torch.tensor([ms], dtype=torch.long),
            torch.tensor([es], dtype=torch.long),
            width,
            programs,
            torch.tensor(int(tm)),
            torch.tensor(int(te)),
        )
        keep = [old and bool(new) for old, new in zip(keep, verdicts)]
    return [program for program, ok in zip(programs, keep) if ok], len(programs)


def _empty_result(*, deadline: bool = False) -> GroupSearchResult:
    return GroupSearchResult([], None, {
        "candidates_evaluated": 0,
        "states_retained": 0,
        "states_dropped": 0,
        "unnormalized_states_retained": 0,
        "completed_depths": [],
        "budget_exhausted": False,
        "deadline_exhausted": deadline,
        "apparent_hits": 0,
        "verification_failures": 0,
        "returned_programs": 0,
    })


@torch.no_grad()
def search_group_fiber(
    mantissa_rows: list[list[int]] | tuple[tuple[int, ...], ...],
    exponent_rows: list[list[int]] | tuple[tuple[int, ...], ...],
    target_mantissas: list[int] | tuple[int, ...],
    target_exponents: list[int] | tuple[int, ...],
    limits: GroupSearchLimits,
) -> GroupSearchResult:
    """Find programs whose compiled execution reproduces every supplied sibling.

    The candidate budget is cumulative over all depths. A truncated depth is discarded,
    so no deeper expression is ever built from an incomplete semantic table. All apparent
    final hits are compiled and re-run through :class:`ArithmeticSolver` before return.
    """
    rows_m = [list(map(int, row)) for row in mantissa_rows]
    rows_e = [list(map(int, row)) for row in exponent_rows]
    target_m = list(map(int, target_mantissas))
    target_e = list(map(int, target_exponents))
    if not rows_m or len(rows_m) != len(rows_e) or len(rows_m) != len(target_m) \
            or len(rows_m) != len(target_e):
        return _empty_result()
    width = len(rows_m[0])
    if width == 0 or any(len(row) != width for row in rows_m + rows_e):
        return _empty_result()
    if limits.deadline_s <= 0:
        return _empty_result(deadline=True)

    started = time.monotonic()
    target_cm, target_ce = canonicalize(torch.tensor(target_m), torch.tensor(target_e))
    levels: list[dict[int, dict[StateKey, Signature]]] = [
        {} for _ in range(max(0, limits.max_depth) + 1)
    ]
    for slot in range(width):
        key = (tuple(row[slot] for row in rows_m), tuple(row[slot] for row in rows_e))
        levels[0].setdefault(1 << slot, {})[key] = (-1, slot)

    candidates_evaluated = 0
    states_dropped = 0
    completed_depths: list[int] = []
    budget_exhausted = False
    deadline_exhausted = False
    hit_signatures: set[Signature] = set()
    first_hit_depth = None

    for depth in range(1, limits.max_depth + 1):
        reservoirs: dict[int, _Reservoir] = {}
        iterator = _candidates(levels, depth, limits.allow_reuse)
        depth_complete = True
        for chunk in _chunks(iterator, max(1, limits.batch_size)):
            if time.monotonic() - started >= limits.deadline_s:
                deadline_exhausted = True
                depth_complete = False
                break
            remaining = limits.candidate_budget - candidates_evaluated
            if remaining <= 0:
                budget_exhausted = True
                depth_complete = False
                break
            if len(chunk) > remaining:
                chunk = chunk[:remaining]
                budget_exhausted = True
                depth_complete = False

            op = torch.tensor([c.op for c in chunk], dtype=torch.long).unsqueeze(1)
            lm = torch.tensor([c.left[0] for c in chunk], dtype=torch.long)
            le = torch.tensor([c.left[1] for c in chunk], dtype=torch.long)
            rm = torch.tensor([c.right[0] for c in chunk], dtype=torch.long)
            re = torch.tensor([c.right[1] for c in chunk], dtype=torch.long)
            out_m, out_e, divzero = apply_binop(op, lm, le, rm, re)
            candidates_evaluated += len(chunk)
            cm, ce = canonicalize(out_m, out_e)
            goals = ((cm == target_cm.unsqueeze(0)) &
                     (ce == target_ce.unsqueeze(0))).all(dim=1)

            for i, candidate in enumerate(chunk):
                if bool(divzero[i].any()):
                    continue
                key = (tuple(map(int, out_m[i].tolist())),
                       tuple(map(int, out_e[i].tolist())))
                # Neutrality is representation-level: equal values with distinct stored
                # encodings remain separate states.
                if key == candidate.left or key == candidate.right:
                    continue
                if bool(goals[i]):
                    hit_signatures.add(candidate.signature)
                    if first_hit_depth is None:
                        first_hit_depth = depth
                reservoirs.setdefault(candidate.mask, _Reservoir(limits.state_cap)).add(
                    key, candidate.signature)

            if not depth_complete:
                break

        if not depth_complete:
            states_dropped += sum(r.dropped + len(r.items) for r in reservoirs.values())
            break
        levels[depth] = {mask: reservoir.items
                         for mask, reservoir in reservoirs.items() if reservoir.items}
        states_dropped += sum(r.dropped for r in reservoirs.values())
        completed_depths.append(depth)
        if hit_signatures:
            break

    verified, apparent = _verified_hits(
        hit_signatures, width, rows_m, rows_e, target_m, target_e, limits.max_depth)
    verification_failures = apparent - len(verified)
    verified.sort(key=lambda program: (len(program), tuple(map(tuple, program))))
    verified = verified[:max(0, limits.program_cap)]
    retained = sum(len(bucket) for depth in levels for bucket in depth.values())
    unnormalized = 0
    for depth in levels[1:]:
        for bucket in depth.values():
            for ms, es in bucket:
                cm, ce = canonicalize(torch.tensor(ms), torch.tensor(es))
                if tuple(cm.tolist()) != ms or tuple(ce.tolist()) != es:
                    unnormalized += 1
    stats = {
        "candidates_evaluated": candidates_evaluated,
        "states_retained": retained,
        "states_dropped": states_dropped,
        "unnormalized_states_retained": unnormalized,
        "completed_depths": completed_depths,
        "budget_exhausted": budget_exhausted,
        "deadline_exhausted": deadline_exhausted,
        "apparent_hits": apparent,
        "verification_failures": verification_failures,
        "returned_programs": len(verified),
    }
    return GroupSearchResult(verified, first_hit_depth, stats)


__all__ = ["GroupSearchLimits", "GroupSearchResult", "search_group_fiber"]

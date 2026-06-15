from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from embedded_programs.data.reasoning import ReasoningProblem


@dataclass
class FOLExpr:
    pass


@dataclass
class Pred(FOLExpr):
    name: str
    args: tuple[str, ...]


@dataclass
class Not(FOLExpr):
    child: FOLExpr


@dataclass
class And(FOLExpr):
    children: tuple[FOLExpr, ...]


@dataclass
class Or(FOLExpr):
    children: tuple[FOLExpr, ...]


@dataclass
class Implies(FOLExpr):
    left: FOLExpr
    right: FOLExpr


@dataclass
class Xor(FOLExpr):
    left: FOLExpr
    right: FOLExpr


@dataclass
class ForAll(FOLExpr):
    var: str
    body: FOLExpr


@dataclass
class Exists(FOLExpr):
    var: str
    body: FOLExpr


_TOKEN_RE = re.compile(
    r"∀|∃|→|∧|∨|⊕|¬|[()]|,|[A-Za-z_][A-Za-z0-9_]*"
)


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


class _Parser:
    def __init__(self, tokens: list[str]):
        self.tokens = tokens
        self.pos = 0

    def peek(self) -> str | None:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def consume(self) -> str:
        tok = self.tokens[self.pos]
        self.pos += 1
        return tok

    def expect(self, tok: str) -> None:
        got = self.consume()
        if got != tok:
            raise ValueError(f"Expected {tok!r}, got {got!r}")

    def parse(self) -> FOLExpr:
        result = self.parse_implies()
        return result

    def parse_implies(self) -> FOLExpr:
        left = self.parse_xor()
        while self.peek() == "→":
            self.consume()
            right = self.parse_xor()
            left = Implies(left, right)
        return left

    def parse_xor(self) -> FOLExpr:
        left = self.parse_or()
        while self.peek() == "⊕":
            self.consume()
            right = self.parse_or()
            left = Xor(left, right)
        return left

    def parse_or(self) -> FOLExpr:
        left = self.parse_and()
        parts = [left]
        while self.peek() == "∨":
            self.consume()
            parts.append(self.parse_and())
        if len(parts) == 1:
            return parts[0]
        return Or(tuple(parts))

    def parse_and(self) -> FOLExpr:
        left = self.parse_unary()
        parts = [left]
        while self.peek() == "∧":
            self.consume()
            parts.append(self.parse_unary())
        if len(parts) == 1:
            return parts[0]
        return And(tuple(parts))

    def parse_unary(self) -> FOLExpr:
        if self.peek() == "¬":
            self.consume()
            return Not(self.parse_unary())
        if self.peek() == "∀":
            self.consume()
            var = self.consume()
            return ForAll(var, self.parse_unary())
        if self.peek() == "∃":
            self.consume()
            var = self.consume()
            return Exists(var, self.parse_unary())
        return self.parse_atom()

    def parse_atom(self) -> FOLExpr:
        if self.peek() == "(":
            self.consume()
            result = self.parse_implies()
            self.expect(")")
            return result
        name = self.consume()
        if self.peek() == "(":
            self.consume()
            args = [self.consume()]
            while self.peek() == ",":
                self.consume()
                args.append(self.consume())
            self.expect(")")
            return Pred(name, tuple(args))
        return Pred(name, ())


def parse_fol(text: str) -> FOLExpr:
    tokens = _tokenize(text.strip())
    if not tokens:
        raise ValueError("Empty FOL expression")
    parser = _Parser(tokens)
    result = parser.parse()
    if parser.pos < len(parser.tokens):
        raise ValueError(f"Unexpected tokens after parsing: {parser.tokens[parser.pos:]}")
    return result


def _collect_constants(expr: FOLExpr, bound_vars: set[str]) -> set[str]:
    if isinstance(expr, Pred):
        return {a for a in expr.args if a not in bound_vars and a[0].islower()}
    if isinstance(expr, Not):
        return _collect_constants(expr.child, bound_vars)
    if isinstance(expr, (And, Or)):
        result: set[str] = set()
        for c in expr.children:
            result |= _collect_constants(c, bound_vars)
        return result
    if isinstance(expr, (Implies, Xor)):
        return _collect_constants(expr.left, bound_vars) | _collect_constants(expr.right, bound_vars)
    if isinstance(expr, ForAll):
        return _collect_constants(expr.body, bound_vars | {expr.var})
    if isinstance(expr, Exists):
        return _collect_constants(expr.body, bound_vars | {expr.var})
    return set()


def _collect_predicates(expr: FOLExpr) -> set[tuple[str, int]]:
    if isinstance(expr, Pred):
        return {(expr.name, len(expr.args))}
    if isinstance(expr, Not):
        return _collect_predicates(expr.child)
    if isinstance(expr, (And, Or)):
        result: set[tuple[str, int]] = set()
        for c in expr.children:
            result |= _collect_predicates(c)
        return result
    if isinstance(expr, (Implies, Xor)):
        return _collect_predicates(expr.left) | _collect_predicates(expr.right)
    if isinstance(expr, (ForAll, Exists)):
        return _collect_predicates(expr.body)
    return set()


class _CNFBuilder:
    def __init__(self, constants: list[str]):
        self.constants = constants
        self.variables: dict[tuple[str, tuple[str, ...]], int] = {}
        self.var_counter = 0
        self.clauses: list[tuple[tuple[int, bool], ...]] = []
        self.initial_true: set[int] = set()

    def get_var(self, pred: str, args: tuple[str, ...]) -> int:
        key = (pred, args)
        if key not in self.variables:
            self.variables[key] = self.var_counter
            self.var_counter += 1
        return self.variables[key]

    def add_clause(self, literals: list[tuple[int, bool]]) -> None:
        if literals:
            self.clauses.append(tuple(literals))

    def process_formula(self, expr: FOLExpr, binding: dict[str, str]) -> None:
        self._add_formula_clauses(expr, binding)

    def _add_formula_clauses(self, expr: FOLExpr, binding: dict[str, str]) -> None:
        if isinstance(expr, Pred):
            args = tuple(binding.get(a, a) for a in expr.args)
            vi = self.get_var(f"pos:{expr.name}", args)
            self.initial_true.add(vi)
            return

        if isinstance(expr, Not):
            if isinstance(expr.child, Pred):
                child = expr.child
                args = tuple(binding.get(a, a) for a in child.args)
                vi = self.get_var(f"neg:{child.name}", args)
                self.initial_true.add(vi)
                return

        if isinstance(expr, And):
            for c in expr.children:
                self._add_formula_clauses(c, binding)
            return

        if isinstance(expr, ForAll):
            for const in self.constants:
                new_binding = dict(binding)
                new_binding[expr.var] = const
                self._add_formula_clauses(expr.body, new_binding)
            return

        if isinstance(expr, Exists):
            for const in self.constants:
                new_binding = dict(binding)
                new_binding[expr.var] = const
                self._add_formula_clauses(expr.body, new_binding)
            return

        if isinstance(expr, Implies):
            self._add_implication_clauses(expr.left, expr.right, binding)
            return

        if isinstance(expr, Or):
            pass

        if isinstance(expr, Xor):
            self._add_xor_clauses(expr.left, expr.right, binding)
            return

    def _add_implication_clauses(self, antecedent: FOLExpr, consequent: FOLExpr, binding: dict[str, str]) -> None:
        ant_lits = self._to_negative_literals(antecedent, binding)
        cons_parts = self._to_positive_literals(consequent, binding)
        if ant_lits is None or cons_parts is None:
            return
        for cons_lit_set in cons_parts:
            clause = list(ant_lits) + list(cons_lit_set)
            self.add_clause(clause)

    def _add_xor_clauses(self, left: FOLExpr, right: FOLExpr, binding: dict[str, str]) -> None:
        left_pos = self._to_positive_literals(left, binding)
        left_neg = self._to_negative_literals(left, binding)
        right_pos = self._to_positive_literals(right, binding)
        right_neg = self._to_negative_literals(right, binding)
        if left_pos and right_pos:
            for lp in left_pos:
                for rp in right_pos:
                    self.add_clause(list(lp) + list(rp))
        if left_neg and right_neg:
            self.add_clause(list(left_neg) + list(right_neg))

    def _to_negative_literals(self, expr: FOLExpr, binding: dict[str, str]) -> list[tuple[int, bool]] | None:
        if isinstance(expr, Pred):
            args = tuple(binding.get(a, a) for a in expr.args)
            vi = self.get_var(f"pos:{expr.name}", args)
            return [(vi, False)]

        if isinstance(expr, Not):
            if isinstance(expr.child, Pred):
                child = expr.child
                args = tuple(binding.get(a, a) for a in child.args)
                vi = self.get_var(f"neg:{child.name}", args)
                return [(vi, False)]
            inner = self._to_positive_literals(expr.child, binding)
            if inner and len(inner) == 1:
                return list(inner[0])
            return None

        if isinstance(expr, And):
            result: list[tuple[int, bool]] = []
            for c in expr.children:
                lits = self._to_negative_literals(c, binding)
                if lits is None:
                    return None
                result.extend(lits)
            return result

        return None

    def _to_positive_literals(self, expr: FOLExpr, binding: dict[str, str]) -> list[list[tuple[int, bool]]] | None:
        if isinstance(expr, Pred):
            args = tuple(binding.get(a, a) for a in expr.args)
            vi = self.get_var(f"pos:{expr.name}", args)
            return [[(vi, True)]]

        if isinstance(expr, Not):
            if isinstance(expr.child, Pred):
                child = expr.child
                args = tuple(binding.get(a, a) for a in child.args)
                vi = self.get_var(f"neg:{child.name}", args)
                return [[(vi, True)]]
            return None

        if isinstance(expr, And):
            result: list[list[tuple[int, bool]]] = []
            for c in expr.children:
                parts = self._to_positive_literals(c, binding)
                if parts is None:
                    return None
                result.extend(parts)
            return result

        return None


def _resolve_query(builder: _CNFBuilder, expr: FOLExpr, binding: dict[str, str]) -> tuple[int, int] | None:
    if isinstance(expr, Pred):
        args = tuple(binding.get(a, a) for a in expr.args)
        qv = builder.get_var(f"pos:{expr.name}", args)
        qv_opp = builder.get_var(f"neg:{expr.name}", args)
        return qv, qv_opp

    if isinstance(expr, Not):
        if isinstance(expr.child, Pred):
            child = expr.child
            args = tuple(binding.get(a, a) for a in child.args)
            qv = builder.get_var(f"neg:{child.name}", args)
            qv_opp = builder.get_var(f"pos:{child.name}", args)
            return qv, qv_opp
        return None

    return None


def folio_to_reasoning(record: dict[str, Any]) -> ReasoningProblem | None:
    meta = record.get("metadata", {})
    premises_fol = meta.get("premises_fol")
    conclusion_fol = meta.get("conclusion_fol")
    if not premises_fol or not conclusion_fol:
        return None

    try:
        premise_exprs = []
        for line in premises_fol.strip().split("\n"):
            line = line.strip()
            if line:
                premise_exprs.append(parse_fol(line))

        conclusion_expr = parse_fol(conclusion_fol.strip().split("\n")[0].strip())
    except (ValueError, IndexError):
        return None

    all_constants: set[str] = set()
    for expr in premise_exprs:
        all_constants |= _collect_constants(expr, set())
    all_constants |= _collect_constants(conclusion_expr, set())

    constants = sorted(all_constants) if all_constants else ["_default"]

    builder = _CNFBuilder(constants)

    for expr in premise_exprs:
        try:
            builder.process_formula(expr, {})
        except (ValueError, IndexError, KeyError):
            return None

    try:
        query_result = _resolve_query(builder, conclusion_expr, {})
    except (ValueError, IndexError, KeyError):
        return None

    if query_result is None:
        return None
    query_var, query_var_opposite = query_result

    predicates: list[str] = []
    seen: set[str] = set()
    for (sk, _) in builder.variables:
        if sk not in seen:
            seen.add(sk)
            predicates.append(sk)
    predicates.sort()

    return ReasoningProblem(
        entities=tuple(constants),
        predicates=tuple(predicates),
        variables=builder.variables,
        clauses=tuple(builder.clauses),
        initial_true=frozenset(builder.initial_true),
        initial_false=frozenset(),
        query_var=query_var,
        query_var_opposite=query_var_opposite,
        query_negated=False,
        label=record.get("answer", "Unknown"),
    )

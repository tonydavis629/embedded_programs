"""
Unified parser dispatching between ProofWriter and FOLIO.

ProofWriter records delegate to existing parse_proofwriter_record().
FOLIO records parse FOL premises/conclusion, check Horn-compatibility,
and convert to PWProblem. Returns None if any formula is not Horn-compatible.
"""

from __future__ import annotations

from typing import Any

from embedded_programs.data.proofwriter import (
    PWAtom,
    PWProblem,
    PWRule,
    VAR_SYMBOL,
    parse_proofwriter_record,
)
from embedded_programs.data.folio_fol_parser import (
    FOLExpr,
    Pred,
    Not,
    And,
    Or,
    Implies,
    Xor,
    ForAll,
    Exists,
    parse_fol,
)


def _is_horn_compatible(expr: FOLExpr) -> bool:
    """Check if a FOL expression can be represented as Horn clauses."""
    # Ground fact: Pred(args)
    if isinstance(expr, Pred):
        return len(expr.args) <= 2

    # Negated ground fact: Not(Pred(args))
    if isinstance(expr, Not) and isinstance(expr.child, Pred):
        return len(expr.child.args) <= 2

    # Conjunction of compatible formulas
    if isinstance(expr, And):
        return all(_is_horn_compatible(c) for c in expr.children)

    # Universal rule: ForAll var (body)
    if isinstance(expr, ForAll):
        return _is_horn_body_compatible(expr.body)

    return False


def _is_horn_body_compatible(expr: FOLExpr) -> bool:
    """Check if the body of a ForAll is Horn-compatible."""
    # ForAll x (Implies(conjunction_of_atoms, atom))
    if isinstance(expr, Implies):
        return _is_horn_antecedent(expr.left) and _is_horn_consequent(expr.right)

    # Nested ForAll
    if isinstance(expr, ForAll):
        return _is_horn_body_compatible(expr.body)

    # Bare predicate or negated predicate inside ForAll (treated as fact pattern)
    if isinstance(expr, Pred) and len(expr.args) <= 2:
        return True
    if isinstance(expr, Not) and isinstance(expr.child, Pred) and len(expr.child.args) <= 2:
        return True

    # Conjunction inside ForAll
    if isinstance(expr, And):
        return all(_is_horn_body_compatible(c) for c in expr.children)

    return False


def _is_horn_antecedent(expr: FOLExpr) -> bool:
    """Check if an expression is a valid Horn antecedent (conjunction of atoms)."""
    if isinstance(expr, Pred):
        return len(expr.args) <= 2
    if isinstance(expr, Not) and isinstance(expr.child, Pred):
        return len(expr.child.args) <= 2
    if isinstance(expr, And):
        return all(_is_horn_antecedent(c) for c in expr.children)
    return False


def _is_horn_consequent(expr: FOLExpr) -> bool:
    """Check if an expression is a valid Horn consequent (single atom)."""
    if isinstance(expr, Pred):
        return len(expr.args) <= 2
    if isinstance(expr, Not) and isinstance(expr.child, Pred):
        return len(expr.child.args) <= 2
    return False


def _expr_to_atom(expr: FOLExpr, var_map: dict[str, str]) -> PWAtom | None:
    """Convert a FOL Pred or Not(Pred) to a PWAtom."""
    negated = False
    if isinstance(expr, Not):
        if not isinstance(expr.child, Pred):
            return None
        negated = True
        expr = expr.child

    if not isinstance(expr, Pred):
        return None
    if len(expr.args) > 2:
        return None

    name = expr.name.lower()
    args = [var_map.get(a, a.lower()) for a in expr.args]

    if len(args) == 0:
        return None
    elif len(args) == 1:
        subject = VAR_SYMBOL if _is_var(expr.args[0], var_map) else args[0]
        return PWAtom(relation=name, subject=subject, negated=negated)
    else:
        subject = VAR_SYMBOL if _is_var(expr.args[0], var_map) else args[0]
        obj = VAR_SYMBOL if _is_var(expr.args[1], var_map) else args[1]
        return PWAtom(relation=name, subject=subject, obj=obj, negated=negated)


def _is_var(arg: str, var_map: dict[str, str]) -> bool:
    """Check if an argument is a bound variable."""
    return arg in var_map


def _flatten_and(expr: FOLExpr) -> list[FOLExpr]:
    """Flatten nested And into a list of children."""
    if isinstance(expr, And):
        result: list[FOLExpr] = []
        for c in expr.children:
            result.extend(_flatten_and(c))
        return result
    return [expr]


def _formula_to_clauses(
    expr: FOLExpr,
    var_map: dict[str, str],
    facts: list[PWAtom],
    rules: list[PWRule],
) -> bool:
    """Convert a FOL formula to facts/rules. Returns False if not Horn-compatible."""
    # Ground fact
    if isinstance(expr, Pred):
        atom = _expr_to_atom(expr, var_map)
        if atom is None:
            return False
        facts.append(atom)
        return True

    # Negated ground fact
    if isinstance(expr, Not) and isinstance(expr.child, Pred):
        atom = _expr_to_atom(expr, var_map)
        if atom is None:
            return False
        facts.append(atom)
        return True

    # Conjunction
    if isinstance(expr, And):
        for c in expr.children:
            if not _formula_to_clauses(c, var_map, facts, rules):
                return False
        return True

    # Universal quantification
    if isinstance(expr, ForAll):
        new_map = dict(var_map)
        new_map[expr.var] = VAR_SYMBOL
        return _formula_to_clauses(expr.body, new_map, facts, rules)

    # Implication (rule)
    if isinstance(expr, Implies):
        ant_exprs = _flatten_and(expr.left)
        ants: list[PWAtom] = []
        for ae in ant_exprs:
            atom = _expr_to_atom(ae, var_map)
            if atom is None:
                return False
            ants.append(atom)

        cons = _expr_to_atom(expr.right, var_map)
        if cons is None:
            return False
        rules.append(PWRule(antecedents=tuple(ants), consequent=cons))
        return True

    return False


def _parse_folio_record(record: dict[str, Any]) -> PWProblem | None:
    """Parse a FOLIO record into a PWProblem, or None if not Horn-compatible."""
    meta = record.get("metadata", {})
    premises_fol = meta.get("premises_fol")
    conclusion_fol = meta.get("conclusion_fol")
    if not premises_fol or not conclusion_fol:
        return None

    try:
        premise_exprs: list[FOLExpr] = []
        for line in premises_fol.strip().split("\n"):
            line = line.strip()
            if line:
                expr = parse_fol(line)
                if not _is_horn_compatible(expr):
                    return None
                premise_exprs.append(expr)

        conclusion_line = conclusion_fol.strip().split("\n")[0].strip()
        conclusion_expr = parse_fol(conclusion_line)
    except (ValueError, IndexError):
        return None

    # Convert premises to facts and rules
    facts: list[PWAtom] = []
    rules: list[PWRule] = []
    for expr in premise_exprs:
        if not _formula_to_clauses(expr, {}, facts, rules):
            return None

    # Convert conclusion to query atom
    query = _expr_to_atom(conclusion_expr, {})
    if query is None:
        return None

    # Map answer
    answer_map = {"True": "Yes", "False": "No", "Unknown": "Unknown"}
    raw_answer = record.get("answer", "Unknown")
    answer = answer_map.get(raw_answer, raw_answer)

    return PWProblem(
        name=str(record.get("id", "folio_unknown")),
        facts=tuple(facts),
        rules=tuple(rules),
        query=query,
        label=answer,
        depth=None,
    )


def parse_logic_record(record: dict[str, Any]) -> PWProblem | None:
    """Unified parser: dispatches to ProofWriter or FOLIO parser based on dataset field."""
    dataset = record.get("dataset", "proofwriter")

    if dataset == "folio":
        return _parse_folio_record(record)

    # ProofWriter (or synthetic) path
    try:
        return parse_proofwriter_record(record)
    except (ValueError, KeyError):
        return None

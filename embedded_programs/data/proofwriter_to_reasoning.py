from __future__ import annotations

from embedded_programs.data.proofwriter import PWAtom, PWProblem, PWRule, VAR_SYMBOL
from embedded_programs.data.reasoning import ReasoningProblem


def _collect_entities(problem: PWProblem) -> list[str]:
    ents: set[str] = set()
    for atom in problem.facts:
        if atom.subject != VAR_SYMBOL:
            ents.add(atom.subject)
        if atom.obj is not None and atom.obj != VAR_SYMBOL:
            ents.add(atom.obj)
    for rule in problem.rules:
        for atom in (*rule.antecedents, rule.consequent):
            if atom.subject != VAR_SYMBOL:
                ents.add(atom.subject)
            if atom.obj is not None and atom.obj != VAR_SYMBOL:
                ents.add(atom.obj)
    q = problem.query
    if q.subject != VAR_SYMBOL:
        ents.add(q.subject)
    if q.obj is not None and q.obj != VAR_SYMBOL:
        ents.add(q.obj)
    return sorted(ents)


def _pred_key(atom: PWAtom) -> str:
    if atom.obj is not None:
        return f"bin:{atom.relation}"
    return atom.relation


def _signed_pred_key(atom: PWAtom) -> str:
    base = _pred_key(atom)
    if atom.negated:
        return f"neg:{base}"
    return f"pos:{base}"


def pw_to_reasoning(problem: PWProblem) -> ReasoningProblem:
    entities = _collect_entities(problem)

    variables: dict[tuple[str, tuple[str, ...]], int] = {}
    var_counter = 0

    def get_var(signed_key: str, args: tuple[str, ...]) -> int:
        nonlocal var_counter
        key = (signed_key, args)
        if key not in variables:
            variables[key] = var_counter
            var_counter += 1
        return variables[key]

    def atom_args(atom: PWAtom, entity: str | None = None) -> tuple[str, ...]:
        subj = entity if atom.subject == VAR_SYMBOL else atom.subject
        if atom.obj is not None:
            obj = entity if atom.obj == VAR_SYMBOL else atom.obj
            return (subj, obj)
        return (subj,)

    def atom_var(atom: PWAtom, entity: str | None = None) -> int:
        sk = _signed_pred_key(atom)
        return get_var(sk, atom_args(atom, entity))

    def atom_var_flipped(atom: PWAtom, entity: str | None = None) -> int:
        flipped = atom.flip()
        sk = _signed_pred_key(flipped)
        return get_var(sk, atom_args(flipped, entity))

    for atom in problem.facts:
        atom_var(atom)

    for rule in problem.rules:
        has_var = any(
            a.subject == VAR_SYMBOL or (a.obj is not None and a.obj == VAR_SYMBOL)
            for a in (*rule.antecedents, rule.consequent)
        )
        if has_var:
            for ent in entities:
                for a in rule.antecedents:
                    atom_var(a, ent)
                atom_var(rule.consequent, ent)
        else:
            for a in rule.antecedents:
                atom_var(a)
            atom_var(rule.consequent)

    q = problem.query
    query_var = atom_var(q)
    query_var_opposite = atom_var_flipped(q)

    predicates: list[str] = []
    seen: set[str] = set()
    for (sk, _) in variables:
        if sk not in seen:
            seen.add(sk)
            predicates.append(sk)
    predicates.sort()

    initial_true: set[int] = set()
    for atom in problem.facts:
        vi = atom_var(atom)
        initial_true.add(vi)

    clauses: list[tuple[tuple[int, bool], ...]] = []
    for rule in problem.rules:
        has_var = any(
            a.subject == VAR_SYMBOL or (a.obj is not None and a.obj == VAR_SYMBOL)
            for a in (*rule.antecedents, rule.consequent)
        )
        bindings = entities if has_var else [None]
        for binding in bindings:
            lits: list[tuple[int, bool]] = []
            for ant in rule.antecedents:
                vi = atom_var(ant, binding)
                lits.append((vi, False))
            cons = rule.consequent
            vi = atom_var(cons, binding)
            lits.append((vi, True))
            clauses.append(tuple(lits))

    return ReasoningProblem(
        entities=tuple(entities),
        predicates=tuple(predicates),
        variables=variables,
        clauses=tuple(clauses),
        initial_true=frozenset(initial_true),
        initial_false=frozenset(),
        query_var=query_var,
        query_var_opposite=query_var_opposite,
        query_negated=False,
        label=problem.label,
    )

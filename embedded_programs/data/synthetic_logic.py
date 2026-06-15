"""
Synthetic generator for generalized logic reasoning with diverse vocabulary.

Unlike synthetic_horn_clause.py which uses the fixed ProofWriter vocabulary
(14 predicates, 6 relations), this generator samples random subsets from
large pools (~100 unary, ~20 binary) per problem. Uses LogicEngine for
validation instead of HornClauseEngine.

Text rendering reuses _atom_to_text(), _rule_to_text(), _render_context_and_question()
from synthetic_horn_clause.py — these are already generic.
"""

from __future__ import annotations

import random
from typing import Any

from embedded_programs.compiled_models.reasoning.logic_engine import LogicEngine
from embedded_programs.data.proofwriter import PWAtom, PWProblem, PWRule, VAR_SYMBOL
from embedded_programs.data.synthetic_horn_clause import (
    PROPER_NAMES,
    ANIMAL_ENTITIES,
    _atom_to_text,
    _rule_to_text,
    _render_context_and_question,
)


# ---------------------------------------------------------------------------
# Extended vocabulary pools
# ---------------------------------------------------------------------------

UNARY_POOL: tuple[str, ...] = (
    # ProofWriter originals (14)
    "big", "blue", "cold", "furry", "green", "kind", "nice", "quiet",
    "red", "rough", "round", "smart", "white", "young",
    # Extended adjectives
    "tall", "small", "fast", "slow", "old", "hot", "warm", "dark",
    "bright", "clean", "dirty", "rich", "brave", "shy", "calm", "loud",
    "soft", "hard", "sweet", "bitter", "dry", "wet", "happy", "sad",
    "angry", "tired", "hungry", "strong", "weak", "busy", "lazy",
    "curious", "careful", "gentle", "fierce", "creative", "logical",
    "patient", "generous", "humble", "proud", "honest", "loyal",
    "friendly", "clever", "wild", "tame", "plain", "fancy", "thin",
    "thick", "light", "heavy", "smooth", "sharp", "dull", "pale",
    "vivid", "bold", "mild", "ripe", "fresh", "stale", "crisp",
    "fragile", "sturdy", "nimble", "clumsy", "witty", "solemn",
    "cheerful", "gloomy", "polite", "rude", "vast", "tiny",
)

BINARY_POOL: tuple[str, ...] = (
    # ProofWriter originals (6)
    "chase", "eat", "like", "need", "see", "visit",
    # Extended verbs
    "help", "follow", "teach", "know", "trust", "admire",
    "fear", "avoid", "watch", "join", "call", "serve",
)


# ---------------------------------------------------------------------------
# Problem generation with per-problem vocab sampling
# ---------------------------------------------------------------------------

def _generate_facts_and_rules(
    rng: random.Random,
    entities: list[str],
    predicates: list[str],
    relations: list[str],
    use_animals: bool,
    max_rules: int = 8,
) -> tuple[list[PWAtom], list[PWRule]]:
    """Generate random facts and rules using the given vocabulary."""
    n_entities = len(entities)

    # --- Generate facts ---
    n_facts = rng.randint(n_entities, n_entities * 3)
    facts: list[PWAtom] = []

    for _ in range(n_facts):
        ent = rng.choice(entities)
        if use_animals and relations and rng.random() < 0.35:
            rel = rng.choice(relations)
            obj = rng.choice([e for e in entities if e != ent] or entities)
            negated = rng.random() < 0.107
            atom = PWAtom(relation=rel, subject=ent, obj=obj, negated=negated)
        else:
            pred = rng.choice(predicates)
            negated = rng.random() < 0.107
            atom = PWAtom(relation=pred, subject=ent, negated=negated)
        if atom not in facts:
            facts.append(atom)

    # --- Generate rules ---
    n_rules = rng.randint(1, max(1, max_rules))
    rules: list[PWRule] = []

    for _ in range(n_rules):
        n_ants = 1 if rng.random() < 0.48 else 2
        entity_specific = rng.random() < 0.20
        rule_entity = rng.choice(entities) if entity_specific else None

        if use_animals and relations and not entity_specific and rng.random() < 0.35:
            rel = rng.choice(relations)
            obj = rng.choice(entities)
            ant = PWAtom(relation=rel, subject=VAR_SYMBOL, obj=obj,
                         negated=rng.random() < 0.107)
            ants = (ant,)
            cons_pred = rng.choice(predicates)
            cons_negated = rng.random() < 0.107
            cons = PWAtom(relation=cons_pred, subject=VAR_SYMBOL, negated=cons_negated)
            rules.append(PWRule(antecedents=ants, consequent=cons))
            continue

        ant_preds = rng.sample(predicates, min(n_ants, len(predicates)))
        subject = rule_entity if entity_specific else VAR_SYMBOL
        ants = tuple(
            PWAtom(relation=p, subject=subject, negated=rng.random() < 0.15)
            for p in ant_preds
        )
        cons_pred = rng.choice(predicates)
        cons_negated = rng.random() < 0.107
        cons_subject = rule_entity if entity_specific else VAR_SYMBOL
        cons = PWAtom(relation=cons_pred, subject=cons_subject, negated=cons_negated)
        rules.append(PWRule(antecedents=ants, consequent=cons))

    return facts, rules


def generate_problem_targeted(
    rng: random.Random,
    engine: LogicEngine,
    target_label: str,
    predicates: list[str],
    relations: list[str],
    max_depth: int = 0,
    max_entities: int = 6,
    max_rules: int = 8,
) -> PWProblem | None:
    """Generate a problem that reliably produces the target label."""
    use_animals = rng.random() < 0.5
    entity_pool = ANIMAL_ENTITIES if use_animals else PROPER_NAMES

    n_entities = rng.randint(2, max(2, max_entities))
    entities = rng.sample(entity_pool, min(n_entities, len(entity_pool)))

    facts, rules = _generate_facts_and_rules(
        rng, entities, predicates, relations if use_animals else [],
        use_animals, max_rules=max_rules,
    )

    if not entities or not facts:
        return None

    dummy_query = PWAtom(relation=predicates[0], subject=entities[0])
    temp_problem = PWProblem(
        name="temp", facts=tuple(facts), rules=tuple(rules),
        query=dummy_query, label="", depth=max_depth,
    )

    true_atoms: list[PWAtom] = []
    false_atoms: list[PWAtom] = []
    unknown_atoms: list[PWAtom] = []

    for ent in entities:
        for pred in predicates:
            pos_query = PWAtom(relation=pred, subject=ent)
            pos_problem = PWProblem(
                name="temp", facts=temp_problem.facts,
                rules=temp_problem.rules, query=pos_query,
                label="", depth=max_depth,
            )
            result = engine.solve(pos_problem)
            if result == "Yes":
                true_atoms.append(pos_query)
            elif result == "No":
                false_atoms.append(pos_query)
            else:
                unknown_atoms.append(pos_query)

        if use_animals and relations:
            for rel in relations:
                for obj in entities:
                    if obj == ent:
                        continue
                    pos_query = PWAtom(relation=rel, subject=ent, obj=obj)
                    pos_problem = PWProblem(
                        name="temp", facts=temp_problem.facts,
                        rules=temp_problem.rules, query=pos_query,
                        label="", depth=max_depth,
                    )
                    result = engine.solve(pos_problem)
                    if result == "Yes":
                        true_atoms.append(pos_query)
                    elif result == "No":
                        false_atoms.append(pos_query)
                    else:
                        unknown_atoms.append(pos_query)

    if target_label == "Yes":
        candidates: list[PWAtom] = list(true_atoms)
        for a in false_atoms:
            candidates.append(a.flip())
        if not candidates:
            return None
        query = rng.choice(candidates)
    elif target_label == "No":
        candidates = list(false_atoms)
        for a in true_atoms:
            candidates.append(a.flip())
        if not candidates:
            return None
        query = rng.choice(candidates)
    elif target_label == "Unknown":
        if not unknown_atoms:
            return None
        query = rng.choice(unknown_atoms)
        if rng.random() < 0.5:
            query = query.flip()
    else:
        return None

    problem = PWProblem(
        name=f"synth_logic_{rng.randint(0, 999999):06d}",
        facts=tuple(facts),
        rules=tuple(rules),
        query=query,
        label="",
        depth=max_depth,
    )

    answer = engine.solve(problem)
    if answer != target_label:
        return None

    return PWProblem(
        name=problem.name,
        facts=problem.facts,
        rules=problem.rules,
        query=problem.query,
        label=answer,
        depth=max_depth,
    )


def generate_validated_record(
    rng: random.Random,
    engine: LogicEngine,
    predicates: list[str],
    relations: list[str],
    max_depth: int = 0,
    max_entities: int = 6,
    max_rules: int = 8,
    max_attempts: int = 50,
    target_label: str | None = None,
    novel: bool = False,
) -> dict[str, Any] | None:
    """Generate a synthetic record validated by LogicEngine."""
    for attempt in range(max_attempts):
        if target_label is not None and attempt < max_attempts - 10:
            problem = generate_problem_targeted(
                rng, engine, target_label, predicates, relations,
                max_depth=max_depth,
                max_entities=max_entities,
                max_rules=max_rules,
            )
            if problem is None:
                continue
            answer = problem.label
        else:
            # Fallback: random generation
            use_animals = rng.random() < 0.5
            entity_pool = ANIMAL_ENTITIES if use_animals else PROPER_NAMES
            n_entities = rng.randint(2, max(2, max_entities))
            entities = rng.sample(entity_pool, min(n_entities, len(entity_pool)))
            facts, rules = _generate_facts_and_rules(
                rng, entities, predicates, relations if use_animals else [],
                use_animals, max_rules=max_rules,
            )
            if not entities or not facts:
                continue
            q_entity = rng.choice(entities)
            if use_animals and relations and rng.random() < 0.35:
                q_rel = rng.choice(relations)
                q_obj = rng.choice([e for e in entities if e != q_entity] or entities)
                q_negated = rng.random() < 0.5
                query = PWAtom(relation=q_rel, subject=q_entity, obj=q_obj, negated=q_negated)
            else:
                q_pred = rng.choice(predicates)
                q_negated = rng.random() < 0.5
                query = PWAtom(relation=q_pred, subject=q_entity, negated=q_negated)
            problem = PWProblem(
                name=f"synth_logic_{rng.randint(0, 999999):06d}",
                facts=tuple(facts), rules=tuple(rules),
                query=query, label="", depth=max_depth,
            )
            answer = engine.solve(problem)
            if target_label is not None and answer != target_label:
                continue
            problem = PWProblem(
                name=problem.name, facts=problem.facts, rules=problem.rules,
                query=problem.query, label=answer, depth=max_depth,
            )

        context, question = _render_context_and_question(problem, rng, novel=novel)

        return {
            "id": problem.name,
            "dataset": "synthetic_logic",
            "split": "train",
            "task_type": "nli",
            "answer_space": "ternary",
            "context": context,
            "question": question,
            "answer": answer,
            "depth": max_depth,
            "metadata": {
                "config": f"synth-logic-depth-{max_depth}",
                "max_depth": max_depth,
                "n_fact": len(problem.facts),
                "n_rule": len(problem.rules),
                "novel_templates": novel,
                "has_distractors": False,
            },
            "_problem": problem,
            "_text": f"{context} {question} {answer}",
        }
    return None


# ---------------------------------------------------------------------------
# Source class
# ---------------------------------------------------------------------------

class SyntheticLogicSource:
    """Iterable source of synthetic logic problems with diverse vocabulary.

    Each problem samples a random subset of predicates/relations from the
    extended pools. Uses LogicEngine for validation.
    """

    def __init__(
        self,
        seed: int = 42,
        max_depth: int = 0,
        max_entities: int = 6,
        max_rules: int = 8,
        novel: bool = False,
        distractor_prob: float = 0.0,
        n_predicates_per_problem: int = 8,
        n_relations_per_problem: int = 4,
    ):
        self.seed = seed
        self.max_depth = max_depth
        self.max_entities = max_entities
        self.max_rules = max_rules
        self.novel = novel
        self.distractor_prob = distractor_prob
        self.n_predicates_per_problem = n_predicates_per_problem
        self.n_relations_per_problem = n_relations_per_problem
        self._engine = LogicEngine()
        self._rng = random.Random(seed)
        self._label_weights = [0.27, 0.27, 0.46]
        self._label_options = ["Yes", "No", "Unknown"]

    def sample(self, rng: random.Random | None = None) -> dict[str, Any]:
        """Generate a single validated record with per-problem vocab sampling."""
        if rng is None:
            rng = self._rng

        # Sample per-problem vocabulary
        n_pred = min(self.n_predicates_per_problem, len(UNARY_POOL))
        predicates = list(rng.sample(UNARY_POOL, n_pred))
        n_rel = min(self.n_relations_per_problem, len(BINARY_POOL))
        relations = list(rng.sample(BINARY_POOL, n_rel))

        target = rng.choices(
            self._label_options, weights=self._label_weights, k=1,
        )[0]
        record = generate_validated_record(
            rng, self._engine, predicates, relations,
            max_depth=self.max_depth,
            max_entities=self.max_entities,
            max_rules=self.max_rules,
            target_label=target,
            novel=self.novel,
        )
        if record is None:
            record = generate_validated_record(
                rng, self._engine, predicates, relations,
                max_depth=self.max_depth,
                max_entities=self.max_entities,
                max_rules=self.max_rules,
                target_label=None,
                novel=self.novel,
            )
        if record is None:
            raise RuntimeError("Failed to generate any valid synthetic logic problem")
        return record

    def set_max_depth(self, depth: int) -> None:
        self.max_depth = depth

    def set_max_entities(self, n: int) -> None:
        self.max_entities = n

    def set_max_rules(self, n: int) -> None:
        self.max_rules = n

"""
Synthetic word problem generator for Horn clause training.

Generates random PWProblem instances with controllable complexity (depth,
entity count, rule count). Every generated problem is validated by
HornClauseEngine.solve() before emission. Output matches real ProofWriter
JSONL format so the downstream pipeline treats synthetic and real data
identically.

Text is rendered as plain natural language matching ProofWriter style.
The context field contains only facts and rules (no framing); the
downstream encode_pw_natural_language() adds its own framing templates.
Templates are split into TRAIN (seen during training) and NOVEL (held
out for eval generalization testing).
"""

from __future__ import annotations

import random
from typing import Any

from embedded_programs.compiled_models.reasoning.horn_clause_engine import (
    HornClauseEngine,
    PREDICATES,
    BINARY_RELATIONS,
)
from embedded_programs.data.proofwriter import PWAtom, PWProblem, PWRule, VAR_SYMBOL


# ---------------------------------------------------------------------------
# Entity pools (matching real ProofWriter exactly)
# ---------------------------------------------------------------------------

PROPER_NAMES: list[str] = [
    "anne", "bob", "charlie", "dave", "erin", "fiona", "gary", "harry",
]

ANIMAL_ENTITIES: list[str] = [
    "the cat", "the dog", "the tiger", "the bear", "the lion",
    "the mouse", "the cow", "the rabbit", "the squirrel", "the bald eagle",
]

# Backward compat alias
ENTITY_NAMES = PROPER_NAMES


# ---------------------------------------------------------------------------
# Verb helpers
# ---------------------------------------------------------------------------

def _conjugate_verb(verb: str) -> str:
    """Third-person singular present tense."""
    if verb.endswith("e"):
        return verb + "s"
    if verb.endswith(("h", "s", "x", "z")):
        return verb + "es"
    return verb + "s"


# ---------------------------------------------------------------------------
# Atom (fact) rendering — plain text matching ProofWriter
# ---------------------------------------------------------------------------

def _atom_to_text(atom: PWAtom, as_sentence: bool = True) -> str:
    """Render a PWAtom as natural language text (canonical form)."""
    subject = atom.subject.title()
    neg = "not " if atom.negated else ""
    if atom.obj is not None:
        obj = atom.obj.title()
        verb = atom.relation
        if atom.negated:
            return f"{subject} does not {verb} {obj}"
        return f"{subject} {_conjugate_verb(verb)} {obj}"
    return f"{subject} is {neg}{atom.relation}"


def _render_atom_plain(atom: PWAtom) -> str:
    """Render a single atom as a plain ProofWriter-style sentence."""
    return _atom_to_text(atom) + "."


# ---------------------------------------------------------------------------
# Rule rendering — TRAIN and NOVEL templates (plain ProofWriter style)
# ---------------------------------------------------------------------------

# --- Unary rules with "someone"/"something" ---

# Single positive antecedent
RULE_1P_TRAIN: tuple[str, ...] = (
    "If someone is {pred} then they are {cons}.",
    "If something is {pred} then it is {cons}.",
    "{pred_cap} things are {cons}.",
    "{pred_cap} people are {cons}.",
)

RULE_1P_NOVEL: tuple[str, ...] = (
    "Whenever something is {pred}, it is {cons}.",
    "All things that are {pred} are also {cons}.",
)

# Single negated antecedent
RULE_1N_TRAIN: tuple[str, ...] = (
    "If someone is not {pred} then they are {cons}.",
    "If something is not {pred} then it is {cons}.",
)

RULE_1N_NOVEL: tuple[str, ...] = (
    "Whenever something is not {pred}, it is {cons}.",
)

# Multiple antecedents (long form: "If someone is X and Y ...")
RULE_MULTI_TRAIN: tuple[str, ...] = (
    "If someone is {ants} then they are {cons}.",
    "If something is {ants} then it is {cons}.",
)

RULE_MULTI_NOVEL: tuple[str, ...] = (
    "Whenever something is {ants}, it is {cons}.",
)

# Short form: "Big, nice things are smart."
RULE_SHORT_TRAIN: tuple[str, ...] = (
    "{ants_cap} things are {cons}.",
    "{ants_cap} people are {cons}.",
)

RULE_SHORT_NOVEL: tuple[str, ...] = (
    "All {ants} things are {cons}.",
)

# --- Binary rules (animal problems) ---

RULE_BINARY_ANT_TRAIN: tuple[str, ...] = (
    "If something {verb}s {obj} then it is {cons}.",
    "If something {verb}s {obj} then {obj} is {cons}.",
)

RULE_BINARY_ANT_NOVEL: tuple[str, ...] = (
    "Whenever something {verb}s {obj}, it is {cons}.",
)

# Entity-specific rule templates
RULE_ENTITY_TRAIN: tuple[str, ...] = (
    "If {entity} is {pred} then {entity} is {cons}.",
)

RULE_ENTITY_NOVEL: tuple[str, ...] = (
    "Whenever {entity} is {pred}, {entity} is {cons}.",
)


def _english_list(items: list[str], conjunction: str = "and") -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} {conjunction} {items[1]}"
    return ", ".join(items[:-1]) + f", {conjunction} " + items[-1]


def _rule_to_text(rule: PWRule, rng: random.Random, novel: bool = False) -> str:
    """Render a PWRule as a natural language sentence."""
    cons_neg = "not " if rule.consequent.negated else ""
    cons_pred = f"{cons_neg}{rule.consequent.relation}"

    # Check if this is a binary-antecedent rule
    has_binary_ant = any(a.obj is not None for a in rule.antecedents)
    if has_binary_ant:
        # Binary antecedent rule: "If something chases the cat then it is big."
        ant = rule.antecedents[0]
        obj_text = ant.obj.title() if ant.obj else ""
        # Consequent may apply to subject or object
        if rule.consequent.subject == VAR_SYMBOL:
            pool = RULE_BINARY_ANT_NOVEL if novel else RULE_BINARY_ANT_TRAIN
            return rng.choice(pool).format(
                verb=ant.relation, obj=obj_text, cons=cons_pred,
            )
        # Entity-specific consequent in binary rule — fall through to if/then
        ant_texts = [_atom_to_text(a) for a in rule.antecedents]
        cons_text = _atom_to_text(rule.consequent)
        return f"If {' and '.join(ant_texts)} then {cons_text}."

    # Check if all atoms use VAR_SYMBOL (universal unary rule)
    all_var = all(
        a.subject == VAR_SYMBOL and a.obj is None
        for a in (*rule.antecedents, rule.consequent)
    )

    # Entity-specific rule: "If Gary is nice then Gary is smart."
    if not all_var:
        # Check for simple entity-specific pattern
        entity_subjects = {a.subject for a in rule.antecedents if a.subject != VAR_SYMBOL}
        if len(entity_subjects) == 1 and rule.consequent.subject != VAR_SYMBOL:
            entity = list(entity_subjects)[0]
            if len(rule.antecedents) == 1:
                ant = rule.antecedents[0]
                pool = RULE_ENTITY_NOVEL if novel else RULE_ENTITY_TRAIN
                return rng.choice(pool).format(
                    entity=entity.title(),
                    pred=("not " if ant.negated else "") + ant.relation,
                    cons=cons_pred,
                )
        # Generic fallback for mixed rules
        ant_texts = [_atom_to_text(a) for a in rule.antecedents]
        cons_text = _atom_to_text(rule.consequent)
        return f"If {' and '.join(ant_texts)} then {cons_text}."

    # Universal unary rules
    if len(rule.antecedents) == 1:
        ant = rule.antecedents[0]
        pred = ant.relation
        if ant.negated:
            pool = RULE_1N_NOVEL if novel else RULE_1N_TRAIN
            return rng.choice(pool).format(pred=pred, cons=cons_pred)
        pool = RULE_1P_NOVEL if novel else RULE_1P_TRAIN
        return rng.choice(pool).format(
            pred=pred,
            pred_cap=pred.capitalize(),
            cons=cons_pred,
        )

    # Multiple antecedents
    ant_parts = []
    for a in rule.antecedents:
        neg = "not " if a.negated else ""
        ant_parts.append(f"{neg}{a.relation}")
    ant_text = _english_list(ant_parts)

    all_pos = all(not a.negated for a in rule.antecedents)
    if all_pos and rng.random() < 0.4:
        # Short form: "Big, nice things are smart."
        ants_cap = ", ".join(
            a.relation.capitalize() for a in rule.antecedents[:-1]
        ) + f", {rule.antecedents[-1].relation}"
        ants_lower = ", ".join(
            a.relation for a in rule.antecedents[:-1]
        ) + f", {rule.antecedents[-1].relation}"
        pool = RULE_SHORT_NOVEL if novel else RULE_SHORT_TRAIN
        return rng.choice(pool).format(
            ants_cap=ants_cap, ants=ants_lower, cons=cons_pred,
        )

    pool = RULE_MULTI_NOVEL if novel else RULE_MULTI_TRAIN
    return rng.choice(pool).format(ants=ant_text, cons=cons_pred)


# ---------------------------------------------------------------------------
# Plain context rendering (no framing — encode_pw_natural_language adds it)
# ---------------------------------------------------------------------------

def _render_context_and_question(
    problem: PWProblem,
    rng: random.Random,
    novel: bool = False,
) -> tuple[str, str]:
    """Render context and question as plain text."""
    fact_sentences = [_render_atom_plain(a) for a in problem.facts]
    rule_sentences = [_rule_to_text(r, rng, novel=novel) for r in problem.rules]

    # Shuffle facts, keep rules after facts (matching ProofWriter convention)
    all_sentences = fact_sentences + rule_sentences
    context = " ".join(all_sentences)
    question = _atom_to_text(problem.query) + "."
    return context, question


# ---------------------------------------------------------------------------
# Problem generation — constructive approach for label balance
# ---------------------------------------------------------------------------

def _generate_facts_and_rules(
    rng: random.Random,
    entities: list[str],
    use_animals: bool,
    max_rules: int = 8,
) -> tuple[list[PWAtom], list[PWRule]]:
    """Generate random facts and rules for a problem."""
    n_entities = len(entities)

    # --- Generate facts ---
    n_facts = rng.randint(n_entities, n_entities * 3)
    facts: list[PWAtom] = []

    for _ in range(n_facts):
        ent = rng.choice(entities)
        # Binary fact (only for animal problems, ~35% of facts)
        if use_animals and rng.random() < 0.35:
            rel = rng.choice(BINARY_RELATIONS)
            obj = rng.choice([e for e in entities if e != ent] or entities)
            negated = rng.random() < 0.107
            atom = PWAtom(relation=rel, subject=ent, obj=obj, negated=negated)
        else:
            pred = rng.choice(PREDICATES)
            negated = rng.random() < 0.107
            atom = PWAtom(relation=pred, subject=ent, negated=negated)
        if atom not in facts:
            facts.append(atom)

    # --- Generate rules ---
    n_rules = rng.randint(1, max(1, max_rules))
    rules: list[PWRule] = []

    for _ in range(n_rules):
        # Antecedent count: 48% single, 52% double (no triple)
        n_ants = 1 if rng.random() < 0.48 else 2

        # Entity-specific rule (~20% chance)
        entity_specific = rng.random() < 0.20
        rule_entity = rng.choice(entities) if entity_specific else None

        # Binary antecedent rule (only for animal problems)
        if use_animals and not entity_specific and rng.random() < 0.35:
            # Binary rule: "If something chases the cat then it is big."
            rel = rng.choice(BINARY_RELATIONS)
            obj = rng.choice(entities)
            ant = PWAtom(relation=rel, subject=VAR_SYMBOL, obj=obj,
                         negated=rng.random() < 0.107)
            ants = (ant,)
            cons_pred = rng.choice(PREDICATES)
            cons_negated = rng.random() < 0.107
            cons = PWAtom(relation=cons_pred, subject=VAR_SYMBOL,
                          negated=cons_negated)
            rules.append(PWRule(antecedents=ants, consequent=cons))
            continue

        # Unary rule
        ant_preds = rng.sample(list(PREDICATES), min(n_ants, len(PREDICATES)))
        subject = rule_entity if entity_specific else VAR_SYMBOL
        ants = tuple(
            PWAtom(relation=p, subject=subject, negated=rng.random() < 0.15)
            for p in ant_preds
        )
        cons_pred = rng.choice(PREDICATES)
        cons_negated = rng.random() < 0.107
        cons_subject = rule_entity if entity_specific else VAR_SYMBOL
        cons = PWAtom(relation=cons_pred, subject=cons_subject,
                      negated=cons_negated)
        rules.append(PWRule(antecedents=ants, consequent=cons))

    return facts, rules


def generate_problem_targeted(
    rng: random.Random,
    engine: HornClauseEngine,
    target_label: str,
    max_depth: int = 0,
    max_entities: int = 6,
    max_rules: int = 8,
) -> PWProblem | None:
    """Generate a problem that reliably produces the target label.

    Uses a constructive approach: generate facts/rules, solve all possible
    queries, then pick a query from the pool matching the target label.
    """
    # Choose entity type: 50/50 proper names vs animals
    use_animals = rng.random() < 0.5
    entity_pool = ANIMAL_ENTITIES if use_animals else PROPER_NAMES

    n_entities = rng.randint(2, max(2, max_entities))
    entities = rng.sample(entity_pool, min(n_entities, len(entity_pool)))

    facts, rules = _generate_facts_and_rules(
        rng, entities, use_animals, max_rules=max_rules,
    )

    if not entities or not facts:
        return None

    # Build a temporary problem with dummy query to solve
    dummy_query = PWAtom(relation=PREDICATES[0], subject=entities[0])
    temp_problem = PWProblem(
        name="temp", facts=tuple(facts), rules=tuple(rules),
        query=dummy_query, label="", depth=max_depth,
    )

    # Enumerate all (entity, predicate) pairs and classify
    true_atoms: list[PWAtom] = []
    false_atoms: list[PWAtom] = []
    unknown_atoms: list[PWAtom] = []

    for ent in entities:
        for pred in PREDICATES:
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

        # Also check binary queries for animal problems
        if use_animals:
            for rel in BINARY_RELATIONS:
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

    # Select query based on target label
    # For 50% query negation: mix positive and negated query forms
    if target_label == "Yes":
        # Positive true atom → Yes; negated false atom → Yes
        candidates: list[PWAtom] = list(true_atoms)
        for a in false_atoms:
            candidates.append(a.flip())
        if not candidates:
            return None
        query = rng.choice(candidates)
    elif target_label == "No":
        # Negated true atom → No; positive false atom → No
        candidates: list[PWAtom] = list(false_atoms)
        for a in true_atoms:
            candidates.append(a.flip())
        if not candidates:
            return None
        query = rng.choice(candidates)
    elif target_label == "Unknown":
        if not unknown_atoms:
            return None
        query = rng.choice(unknown_atoms)
        # Negating an unknown atom is still unknown
        if rng.random() < 0.5:
            query = query.flip()
    else:
        return None

    problem = PWProblem(
        name=f"synth_{rng.randint(0, 999999):06d}",
        facts=tuple(facts),
        rules=tuple(rules),
        query=query,
        label="",
        depth=max_depth,
    )

    # Verify with engine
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


def generate_problem(
    rng: random.Random,
    max_depth: int = 0,
    max_entities: int = 6,
    max_rules: int = 8,
) -> PWProblem | None:
    """Generate a single random PWProblem (non-targeted, backward compat).

    Returns None if the generated problem is degenerate.
    """
    use_animals = rng.random() < 0.5
    entity_pool = ANIMAL_ENTITIES if use_animals else PROPER_NAMES

    n_entities = rng.randint(2, max(2, max_entities))
    entities = rng.sample(entity_pool, min(n_entities, len(entity_pool)))

    facts, rules = _generate_facts_and_rules(
        rng, entities, use_animals, max_rules=max_rules,
    )

    if not entities:
        return None

    # Pick a query
    q_entity = rng.choice(entities)
    if use_animals and rng.random() < 0.35:
        # Binary query
        q_rel = rng.choice(BINARY_RELATIONS)
        q_obj = rng.choice([e for e in entities if e != q_entity] or entities)
        q_negated = rng.random() < 0.5
        query = PWAtom(relation=q_rel, subject=q_entity, obj=q_obj,
                       negated=q_negated)
    else:
        q_pred = rng.choice(PREDICATES)
        q_negated = rng.random() < 0.5
        query = PWAtom(relation=q_pred, subject=q_entity, negated=q_negated)

    return PWProblem(
        name=f"synth_{rng.randint(0, 999999):06d}",
        facts=tuple(facts),
        rules=tuple(rules),
        query=query,
        label="",
        depth=max_depth,
    )


# ---------------------------------------------------------------------------
# Validated record generation
# ---------------------------------------------------------------------------

def generate_validated_record(
    rng: random.Random,
    engine: HornClauseEngine,
    max_depth: int = 0,
    max_entities: int = 6,
    max_rules: int = 8,
    max_attempts: int = 50,
    target_label: str | None = None,
    novel: bool = False,
    distractor_prob: float = 0.0,
) -> dict[str, Any] | None:
    """Generate a synthetic record validated by HornClauseEngine.

    If target_label is set, uses constructive generation to produce that label.
    Falls back to reject-sampling if constructive approach fails.
    Returns a dict matching real ProofWriter JSONL format, or None on failure.
    """
    for attempt in range(max_attempts):
        if target_label is not None and attempt < max_attempts - 10:
            # Constructive approach
            problem = generate_problem_targeted(
                rng, engine, target_label,
                max_depth=max_depth,
                max_entities=max_entities,
                max_rules=max_rules,
            )
            if problem is None:
                continue
            answer = problem.label
        else:
            # Fallback: random generation + reject sampling
            problem = generate_problem(rng, max_depth, max_entities, max_rules)
            if problem is None:
                continue
            answer = engine.solve(problem)
            if target_label is not None and answer != target_label:
                continue
            problem = PWProblem(
                name=problem.name,
                facts=problem.facts,
                rules=problem.rules,
                query=problem.query,
                label=answer,
                depth=problem.depth,
            )

        context, question = _render_context_and_question(
            problem, rng, novel=novel,
        )

        return {
            "id": problem.name,
            "dataset": "synthetic_horn_clause",
            "split": "train",
            "task_type": "nli",
            "answer_space": "ternary",
            "context": context,
            "question": question,
            "answer": answer,
            "depth": max_depth,
            "metadata": {
                "config": f"synth-depth-{max_depth}",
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
# Source class (used by CurriculumBatchGenerator)
# ---------------------------------------------------------------------------

class SyntheticHornClauseSource:
    """Iterable source of synthetic word problems for Horn clause training.

    Provides a .sample(rng) interface matching JsonlRandomAccess so it can
    be used interchangeably in batch generators.
    """

    def __init__(
        self,
        seed: int = 42,
        max_depth: int = 0,
        max_entities: int = 6,
        max_rules: int = 8,
        novel: bool = False,
        distractor_prob: float = 0.0,
    ):
        self.seed = seed
        self.max_depth = max_depth
        self.max_entities = max_entities
        self.max_rules = max_rules
        self.novel = novel
        self.distractor_prob = distractor_prob
        self._engine = HornClauseEngine()
        self._rng = random.Random(seed)
        # Weighted label sampling: 27% Yes, 27% No, 46% Unknown
        self._label_weights = [0.27, 0.27, 0.46]
        self._label_options = ["Yes", "No", "Unknown"]

    def sample(self, rng: random.Random | None = None) -> dict[str, Any]:
        """Generate a single validated record, balancing labels."""
        if rng is None:
            rng = self._rng
        # Weighted label selection matching real ProofWriter distribution
        target = rng.choices(
            self._label_options, weights=self._label_weights, k=1,
        )[0]
        record = generate_validated_record(
            rng, self._engine,
            max_depth=self.max_depth,
            max_entities=self.max_entities,
            max_rules=self.max_rules,
            target_label=target,
            novel=self.novel,
            distractor_prob=self.distractor_prob,
        )
        if record is None:
            # Fallback: accept any label
            record = generate_validated_record(
                rng, self._engine,
                max_depth=self.max_depth,
                max_entities=self.max_entities,
                max_rules=self.max_rules,
                target_label=None,
                novel=self.novel,
                distractor_prob=self.distractor_prob,
            )
        if record is None:
            raise RuntimeError("Failed to generate any valid synthetic problem")
        return record

    def set_max_depth(self, depth: int) -> None:
        self.max_depth = depth

    def set_max_entities(self, n: int) -> None:
        self.max_entities = n

    def set_max_rules(self, n: int) -> None:
        self.max_rules = n

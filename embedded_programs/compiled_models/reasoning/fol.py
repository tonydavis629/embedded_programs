"""
Universal Looped Transformer: First-Order Logic Engine
======================================================

Built using the ALTA compiler (embedded_programs.compilers.alta).
Defines the FOL program declaratively and compiles it to transformer weights.

Architecture:
    One shared block containing:
        1. MLP:  ALL unary rules + relation copy + conjunction
        2. Attn Head 1: Transitive closure of Oversees
        3. Attn Head 2: Existential quantification

    Loop: Apply block -> binarize -> check convergence -> repeat
    Terminates when residual stream stops changing (fixpoint).
"""

import numpy as np

from embedded_programs.compilers.alta import ALTAProgram

np.set_printoptions(precision=4, suppress=True, linewidth=140)

SEP = "=" * 80
SUB = "-" * 80

ENTITIES = {0: "Alice", 1: "Bob", 2: "Carlos", 3: "Diana", 4: "Ethan"}
ENT_IDX = {v: k for k, v in ENTITIES.items()}
N_ENTITIES = len(ENTITIES)

UNARY_PREDICATES = [
    "Engineer", "Manager", "Researcher", "Director",
    "Certified", "Employee", "Insured",
    "Analyst", "Expert",
    "Candidate",
    "KnowsExpert",
]
N_UNARY = len(UNARY_PREDICATES)
PRED_IDX = {name: i for i, name in enumerate(UNARY_PREDICATES)}

BINARY_RELATIONS = ["Mentors", "Oversees"]
N_BINARY = len(BINARY_RELATIONS)
REL_IDX = {name: i for i, name in enumerate(BINARY_RELATIONS)}

POS_START = 0
POS_END = N_ENTITIES
UNARY_START = POS_END
UNARY_END = UNARY_START + N_UNARY
BINARY_START = UNARY_END
D_MODEL = N_ENTITIES + N_UNARY + N_BINARY * N_ENTITIES


def unary_dim(pred):
    return UNARY_START + PRED_IDX[pred]


def binary_dim(rel, ent):
    return BINARY_START + REL_IDX[rel] * N_ENTITIES + ent


def dim_name(d):
    if d < POS_END:
        return f"pos:{ENTITIES[d][:4]}"
    elif d < UNARY_END:
        return UNARY_PREDICATES[d - UNARY_START]
    else:
        offset = d - BINARY_START
        return f"{BINARY_RELATIONS[offset // N_ENTITIES]}({ENTITIES[offset % N_ENTITIES][:4]})"


def _build_program():
    program = ALTAProgram(list(ENTITIES.values()))
    program.unary(*UNARY_PREDICATES)
    program.relation(*BINARY_RELATIONS)
    program.implication("Engineer", "Certified")
    program.implication("Manager", "Certified")
    program.implication("Certified", "Employee")
    program.implication("Employee", "Insured")
    program.implication("Researcher", "Analyst")
    program.implication("Analyst", "Expert")
    program.conjunction(["Employee", "Expert"], "Candidate")
    program.relation_copy("Mentors", "Oversees")
    program.transitive_closure("Oversees")
    program.existential("Oversees", "Expert", "KnowsExpert")
    return program


class UniversalFOLTransformer:
    def __init__(self, max_iterations=50):
        self._compiled = _build_program().compile(attn_beta=50.0)
        self._compiled.max_iterations = max_iterations

    def forward(self, X, verbose=False):
        return self._compiled.forward(X, verbose=verbose)

    def param_count(self):
        return self._compiled.param_count()


def encode_kb(facts_unary, facts_binary):
    X = np.zeros((N_ENTITIES, D_MODEL))
    for i in range(N_ENTITIES):
        X[i, POS_START + i] = 1.0
    for entity_name, preds in facts_unary.items():
        eidx = ENT_IDX[entity_name]
        for pred in preds:
            X[eidx, unary_dim(pred)] = 1.0
    for src, tgt in facts_binary:
        X[ENT_IDX[src], binary_dim("Mentors", ENT_IDX[tgt])] = 1.0
    return X


def standard_kb():
    unary = {
        "Alice": ["Engineer", "Researcher"], "Bob": ["Engineer", "Researcher"],
        "Carlos": ["Engineer", "Researcher"], "Diana": ["Manager", "Director"],
        "Ethan": ["Manager", "Director"],
    }
    binary = [("Alice", "Bob"), ("Bob", "Carlos"), ("Carlos", "Diana")]
    return encode_kb(unary, binary)


def extract_facts(X):
    unary = {}
    binary = {"Mentors": set(), "Oversees": set()}
    for i in range(N_ENTITIES):
        name = ENTITIES[i]
        preds = set()
        for p_idx, p_name in enumerate(UNARY_PREDICATES):
            if X[i, unary_dim(p_name)] > 0.5:
                preds.add(p_name)
        unary[name] = preds
        for rel in BINARY_RELATIONS:
            for j in range(N_ENTITIES):
                if X[i, binary_dim(rel, j)] > 0.5:
                    binary[rel].add((name, ENTITIES[j]))
    return unary, binary


def symbolic_forward_chain(facts_unary, facts_binary):
    unary = {e: set(preds) for e, preds in facts_unary.items()}
    for e in ENTITIES.values():
        if e not in unary:
            unary[e] = set()

    binary = {"Mentors": set(facts_binary), "Oversees": set()}

    changed = True
    rounds = 0
    while changed:
        changed = False
        rounds += 1

        for entity in unary:
            for ant, con in [("Engineer", "Certified"), ("Manager", "Certified"),
                             ("Certified", "Employee"), ("Employee", "Insured"),
                             ("Researcher", "Analyst"), ("Analyst", "Expert")]:
                if ant in unary[entity] and con not in unary[entity]:
                    unary[entity].add(con)
                    changed = True
            if "Employee" in unary[entity] and "Expert" in unary[entity] and "Candidate" not in unary[entity]:
                unary[entity].add("Candidate")
                changed = True

        for pair in binary["Mentors"]:
            if pair not in binary["Oversees"]:
                binary["Oversees"].add(pair)
                changed = True

        new_inf = set()
        for (x, y) in binary["Oversees"]:
            for (y2, z) in binary["Oversees"]:
                if y == y2 and x != z and (x, z) not in binary["Oversees"]:
                    new_inf.add((x, z))
        if new_inf:
            binary["Oversees"] |= new_inf
            changed = True

        for entity in unary:
            if "KnowsExpert" not in unary[entity]:
                for (x, y) in binary["Oversees"]:
                    if x == entity and "Expert" in unary.get(y, set()):
                        unary[entity].add("KnowsExpert")
                        changed = True
                        break

    return unary, binary, rounds

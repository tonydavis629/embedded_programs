"""
ALTA -> Universal Looped Transformer Compiler

Takes declarative ALTA-style program specifications (entities, boolean
variables, relations, implication rules, attention heads) and compiles
them into a universal transformer that loops to fixpoint.

Supports:
    - Boolean unary predicates per entity
    - Binary relations (per-entity boolean vectors)
    - Implication rules: P(x) => Q(x)
    - Conjunction rules: P(x) AND Q(x) => R(x)
    - Relation copy: R1(x,y) => R2(x,y)
    - Transitive closure via attention: R(x,y) AND R(y,z) => R(x,z)
    - Existential quantification via attention:
      EXISTS y. R(x,y) AND P(y) => Q(x)

Usage:
    program = ALTAProgram(["Alice", "Bob", "Carlos", "Diana", "Ethan"])
    program.unary("Engineer", "Certified", "Employee", "Insured")
    program.relation("Mentors", "Oversees")
    program.implication("Engineer", "Certified")
    program.conjunction(["Employee", "Expert"], "Candidate")
    program.relation_copy("Mentors", "Oversees")
    program.transitive_closure("Oversees")
    program.existential("Oversees", "Expert", "KnowsExpert")
    model = program.compile()
    state, history, logs = model.forward(initial_state)
"""

from __future__ import annotations

import numpy as np


class CompiledUniversalTransformer:
    """A compiled universal (looped) transformer that runs to fixpoint."""

    def __init__(self, mlp_W_lin, mlp_bias, attention_heads, layout, entities,
                 max_iterations=50):
        self.mlp_W_lin = mlp_W_lin
        self.mlp_bias = mlp_bias
        self.attention_heads = attention_heads
        self.layout = layout
        self.entities = entities
        self.n_entities = len(entities)
        self.d_model = mlp_W_lin.shape[0]
        self.max_iterations = max_iterations

    def apply_block(self, X):
        pos = X[:, :self.n_entities].copy()

        mlp_delta = X @ self.mlp_W_lin + self.mlp_bias

        attn_deltas = []
        attn_infos = []
        for head in self.attention_heads:
            delta, attn, mask = self._apply_attention(X, head)
            attn_deltas.append(delta)
            attn_infos.append({"attn": attn, "mask": mask, "name": head["name"]})

        X_new = X + mlp_delta
        for delta in attn_deltas:
            X_new = X_new + delta

        X_new[:, self.n_entities:] = np.where(
            X_new[:, self.n_entities:] > 0.01, 1.0, 0.0
        )
        X_new[:, :self.n_entities] = pos

        return X_new, attn_infos

    def _apply_attention(self, X, head):
        Q = X @ head["W_Q"]
        K = X @ head["W_K"]
        V = X @ head["W_V"]

        raw = Q @ K.T
        has_rel = (raw.max(axis=-1) > 0.1).astype(float)

        scores = head["beta"] * raw
        scores -= scores.max(axis=-1, keepdims=True)
        exp_s = np.exp(scores)
        attn = exp_s / exp_s.sum(axis=-1, keepdims=True)

        out = (attn @ V) @ head["W_O"] * has_rel[:, np.newaxis]
        return out, attn, has_rel

    def forward(self, X, verbose=False):
        history = [X.copy()]
        logs = []

        for iteration in range(1, self.max_iterations + 1):
            X_prev = X.copy()
            X, attn_infos = self.apply_block(X)

            diff = self._compute_diff(X_prev, X)
            history.append(X.copy())
            logs.append({
                "iteration": iteration,
                "new_facts": diff,
                "n_new": len(diff),
                "attn_infos": attn_infos,
            })

            if verbose and diff:
                print(f"    Iteration {iteration}: {', '.join(diff)}")
            elif verbose:
                print(f"    Iteration {iteration}: (no new facts)")

            if np.allclose(X, X_prev, atol=1e-6):
                if verbose:
                    print(f"    Fixpoint reached at iteration {iteration}")
                break

        return X, history, logs

    def _compute_diff(self, X_old, X_new):
        facts = []
        for i in range(self.n_entities):
            for d in range(self.n_entities, self.d_model):
                if X_old[i, d] < 0.5 and X_new[i, d] > 0.5:
                    dim_name = self.layout.get(d, f"dim{d}")
                    facts.append(f"{dim_name}({self.entities[i]})")
        return facts

    def encode_kb(self, unary_facts, binary_facts):
        X = np.zeros((self.n_entities, self.d_model))
        ent_idx = {name: i for i, name in enumerate(self.entities)}

        for i in range(self.n_entities):
            X[i, i] = 1.0

        for entity_name, predicates in unary_facts.items():
            ei = ent_idx[entity_name]
            for pred in predicates:
                dim = self.layout.get(f"unary:{pred}")
                if dim is not None:
                    X[ei, dim] = 1.0

        for src, tgt in binary_facts:
            for rel_name, base_dim in self.layout.get("_relation_bases", {}).items():
                if rel_name == binary_facts.relation_name if hasattr(binary_facts, 'relation_name') else True:
                    X[ent_idx[src], base_dim + ent_idx[tgt]] = 1.0
                    break

        return X

    def param_count(self):
        total = self.mlp_W_lin.size + self.mlp_bias.size
        nonzero = np.count_nonzero(self.mlp_W_lin) + np.count_nonzero(self.mlp_bias)
        for head in self.attention_heads:
            for key in ("W_Q", "W_K", "W_V", "W_O"):
                total += head[key].size
                nonzero += np.count_nonzero(head[key])
        return total, nonzero


class ALTAProgram:
    """
    Declarative ALTA-style program specification.

    Residual stream layout (compiled):
        [0, N)                          position one-hot (entity identity)
        [N, N + n_unary)                unary predicates
        [N + n_unary, N + n_unary + n_relations * N)  binary relations
    """

    def __init__(self, entities: list[str]):
        self.entities = list(entities)
        self.n_entities = len(entities)
        self._unary_predicates: list[str] = []
        self._relations: list[str] = []
        self._implications: list[tuple[str, str]] = []
        self._conjunctions: list[tuple[list[str], str]] = []
        self._relation_copies: list[tuple[str, str]] = []
        self._transitive_closures: list[str] = []
        self._existentials: list[tuple[str, str, str]] = []

    def unary(self, *names: str):
        for name in names:
            if name not in self._unary_predicates:
                self._unary_predicates.append(name)

    def relation(self, *names: str):
        for name in names:
            if name not in self._relations:
                self._relations.append(name)

    def implication(self, antecedent: str, consequent: str):
        self._implications.append((antecedent, consequent))

    def conjunction(self, antecedents: list[str], consequent: str):
        self._conjunctions.append((list(antecedents), consequent))

    def relation_copy(self, source: str, target: str):
        self._relation_copies.append((source, target))

    def transitive_closure(self, relation: str):
        self._transitive_closures.append(relation)

    def existential(self, relation: str, requires: str, implies: str):
        self._existentials.append((relation, requires, implies))

    def compile(self, attn_beta: float = 50.0) -> CompiledUniversalTransformer:
        N = self.n_entities
        n_unary = len(self._unary_predicates)
        n_rel = len(self._relations)
        d_model = N + n_unary + n_rel * N

        pred_idx = {name: i for i, name in enumerate(self._unary_predicates)}
        rel_idx = {name: i for i, name in enumerate(self._relations)}

        def unary_dim(pred):
            return N + pred_idx[pred]

        def binary_dim(rel, ent):
            return N + n_unary + rel_idx[rel] * N + ent

        layout = {}
        for i, name in enumerate(self.entities):
            layout[i] = f"pos:{name}"
        for i, name in enumerate(self._unary_predicates):
            layout[N + i] = name
            layout[f"unary:{name}"] = N + i
        relation_bases = {}
        for ri, rel in enumerate(self._relations):
            base = N + n_unary + ri * N
            relation_bases[rel] = base
            for ei, ent in enumerate(self.entities):
                layout[base + ei] = f"{rel}({ent})"
        layout["_relation_bases"] = relation_bases

        W_lin = np.zeros((d_model, d_model))
        bias = np.zeros(d_model)

        for antecedent, consequent in self._implications:
            W_lin[unary_dim(antecedent), unary_dim(consequent)] = 1.0

        for antecedents, consequent in self._conjunctions:
            for ant in antecedents:
                W_lin[unary_dim(ant), unary_dim(consequent)] = 1.0
            bias[unary_dim(consequent)] = -(len(antecedents) - 0.5)

        for source, target in self._relation_copies:
            for e in range(N):
                W_lin[binary_dim(source, e), binary_dim(target, e)] = 1.0

        attention_heads = []

        for rel in self._transitive_closures:
            d_head = N
            d_v = N
            W_Q = np.zeros((d_model, d_head))
            W_K = np.zeros((d_model, d_head))
            W_V = np.zeros((d_model, d_v))
            W_O = np.zeros((d_v, d_model))

            for e in range(N):
                W_Q[binary_dim(rel, e), e] = 1.0
                W_K[e, e] = 1.0
                W_V[binary_dim(rel, e), e] = 1.0
                W_O[e, binary_dim(rel, e)] = 1.0

            attention_heads.append({
                "name": f"transitive({rel})",
                "W_Q": W_Q, "W_K": W_K, "W_V": W_V, "W_O": W_O,
                "beta": attn_beta,
            })

        for relation, requires_pred, implies_pred in self._existentials:
            d_head = N
            d_v = 1
            W_Q = np.zeros((d_model, d_head))
            W_K = np.zeros((d_model, d_head))
            W_V = np.zeros((d_model, d_v))
            W_O = np.zeros((d_v, d_model))

            for e in range(N):
                W_Q[binary_dim(relation, e), e] = 1.0
                W_K[e, e] = 1.0
            W_V[unary_dim(requires_pred), 0] = 1.0
            W_O[0, unary_dim(implies_pred)] = 1.0

            attention_heads.append({
                "name": f"exists({relation},{requires_pred}->{implies_pred})",
                "W_Q": W_Q, "W_K": W_K, "W_V": W_V, "W_O": W_O,
                "beta": attn_beta,
            })

        return CompiledUniversalTransformer(
            W_lin, bias, attention_heads, layout, self.entities,
        )

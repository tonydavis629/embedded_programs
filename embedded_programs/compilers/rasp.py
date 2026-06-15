"""
RASP -> Transformer Weight Compiler

Takes declarative RASP programs (select/aggregate) and compiles them into
transformer weight matrices. Supports position-based selections, constant
queries, and multi-layer composition.

Usage:
    compiler = RASPCompiler(seq_len=6, vocab_size=10)
    indices = compiler.indices()
    tokens = compiler.tokens()
    reversed_idx = compiler.map(indices, lambda i, n: n - 1 - i)
    sel = compiler.select(keys=indices, queries=reversed_idx)
    result = compiler.aggregate(sel, tokens)
    model = compiler.compile()
    output = model.run(np.array([3, 1, 4, 1, 5, 9]))
"""

from __future__ import annotations

import numpy as np


class SOp:
    """A sequence operation (s-op) in RASP."""

    def __init__(self, name: str, kind: str, **meta):
        self.name = name
        self.kind = kind
        self.meta = meta


class Selector:
    """A selection matrix between two s-ops."""

    def __init__(self, keys: SOp, queries: SOp, predicate: str = "=="):
        self.keys = keys
        self.queries = queries
        self.predicate = predicate


class CompiledRASPModel:
    """A compiled fixed-depth transformer from a RASP program."""

    def __init__(self, layers: list[dict], d_model: int,
                 vocab_size: int, seq_len: int, has_bias: bool):
        self.layers = layers
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.has_bias = has_bias

    def encode(self, tokens: np.ndarray) -> np.ndarray:
        V, N = self.vocab_size, self.seq_len
        X = np.zeros((len(tokens), self.d_model))
        for i, t in enumerate(tokens):
            X[i, t] = 1.0
            X[i, V + i] = 1.0
        if self.has_bias:
            X[:, -1] = 1.0
        return X

    def decode(self, X: np.ndarray, layer_index: int = -1) -> np.ndarray:
        V, N = self.vocab_size, self.seq_len
        if layer_index < 0:
            layer_index = len(self.layers) + layer_index
        offset = V + N + layer_index * V
        return np.argmax(X[:, offset:offset + V], axis=-1)

    def forward(self, X: np.ndarray) -> tuple[np.ndarray, list[np.ndarray]]:
        attentions = []
        for layer in self.layers:
            Q = X @ layer["W_Q"]
            K = X @ layer["W_K"]
            V_mat = X @ layer["W_V"]
            scores = layer["beta"] * (Q @ K.T)
            scores -= scores.max(axis=-1, keepdims=True)
            exp_s = np.exp(scores)
            attn = exp_s / exp_s.sum(axis=-1, keepdims=True)
            X = X + (attn @ V_mat) @ layer["W_O"]
            attentions.append(attn)
        return X, attentions

    def run(self, tokens: np.ndarray) -> np.ndarray:
        X = self.encode(tokens)
        X, _ = self.forward(X)
        return self.decode(X)

    def param_summary(self) -> tuple[int, int]:
        total = nonzero = 0
        for layer in self.layers:
            for key in ("W_Q", "W_K", "W_V", "W_O"):
                total += layer[key].size
                nonzero += np.count_nonzero(layer[key])
        return total, nonzero


class RASPCompiler:
    """
    Compiler from RASP programs to transformer weight matrices.

    Residual stream layout:
        [0, V)              token one-hot
        [V, V+N)            position one-hot
        [V+N, V+N+V)        output subspace for layer 0
        [V+N+V, V+N+2V)     output subspace for layer 1
        ...
        [d_model-1]         bias dimension (if needed, always 1.0)
    """

    def __init__(self, seq_len: int, vocab_size: int):
        self.seq_len = seq_len
        self.vocab_size = vocab_size
        self._layers: list[tuple[Selector, SOp, SOp, int]] = []
        self._needs_bias = False

    def tokens(self) -> SOp:
        return SOp("tokens", "tokens")

    def indices(self) -> SOp:
        return SOp("indices", "indices")

    def map(self, sop: SOp, fn) -> SOp:
        """Derive a new s-op by applying fn(index, seq_len) -> int."""
        return SOp(f"map({sop.name})", "map", source=sop, fn=fn)

    def constant(self, value: int) -> SOp:
        """An s-op that is the same value at every position."""
        self._needs_bias = True
        return SOp(f"const({value})", "constant", value=value)

    def select(self, keys: SOp, queries: SOp, predicate: str = "==") -> Selector:
        return Selector(keys, queries, predicate)

    def aggregate(self, selector: Selector, values: SOp) -> SOp:
        layer_idx = len(self._layers)
        result = SOp(f"agg_{layer_idx}", "aggregate", layer_idx=layer_idx)
        self._layers.append((selector, values, result, layer_idx))
        return result

    def compile(self, beta: float = 100.0) -> CompiledRASPModel:
        V = self.vocab_size
        N = self.seq_len
        n_layers = len(self._layers)
        d_model = V + N + V * n_layers + (1 if self._needs_bias else 0)

        compiled_layers = []
        for selector, value_sop, output_sop, layer_idx in self._layers:
            output_offset = V + N + layer_idx * V
            d_head = N
            d_v = V

            W_Q = np.zeros((d_model, d_head))
            W_K = np.zeros((d_model, d_head))
            W_V = np.zeros((d_model, d_v))
            W_O = np.zeros((d_v, d_model))

            q_map = self._resolve_position_map(selector.queries)
            k_map = self._resolve_position_map(selector.keys)

            if q_map is not None:
                for i in range(N):
                    W_Q[V + i, q_map[i]] = 1.0
            elif selector.queries.kind == "constant":
                bias_dim = d_model - 1
                W_Q[bias_dim, selector.queries.meta["value"]] = 1.0

            if k_map is not None:
                for i in range(N):
                    W_K[V + i, k_map[i]] = 1.0

            v_offset = self._resolve_value_offset(value_sop, V, N)
            for j in range(V):
                W_V[v_offset + j, j] = 1.0

            for j in range(V):
                W_O[j, output_offset + j] = 1.0

            compiled_layers.append({
                "W_Q": W_Q, "W_K": W_K, "W_V": W_V, "W_O": W_O,
                "beta": beta,
            })

        return CompiledRASPModel(compiled_layers, d_model, V, N, self._needs_bias)

    def _resolve_position_map(self, sop: SOp) -> list[int] | None:
        N = self.seq_len
        if sop.kind == "indices":
            return list(range(N))
        if sop.kind == "map" and sop.meta["source"].kind == "indices":
            return [sop.meta["fn"](i, N) for i in range(N)]
        return None

    def _resolve_value_offset(self, sop: SOp, V: int, N: int) -> int:
        if sop.kind == "tokens":
            return 0
        if sop.kind == "aggregate":
            return V + N + sop.meta["layer_idx"] * V
        raise ValueError(f"Cannot resolve value source for s-op kind: {sop.kind}")

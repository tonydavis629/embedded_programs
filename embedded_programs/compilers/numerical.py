"""
Numerical Program -> Universal Looped Transformer Compiler

Compiles programs with continuous variables and algebraic equations into
a looped MLP that runs to fixpoint. Extends the ALTA framework with:
    - Continuous (numerical) variables
    - Quadratic hidden units for multiplication via polarization identity
    - ReLU hidden units for piecewise-linear approximations
    - Write-once semantics for computed values
    - Known-flag routing with conjunction gates

The polarization identity: a * b = ((a+b)^2 - (a-b)^2) / 4
Each product requires two quadratic hidden units.

Usage:
    p = NumericalProgram()
    p.input("v0", "a1", "t1")
    p.output("v1", "dx1", "v1_sq")
    p.known_flag("k_t1", "k_v1", "k_p1", "k_dx1", "k_v1_sq")
    p.scratch("s_a1t1", "s_v0t1", "s_t1sq", "s_v0sq", "s_a1t1sq")

    p.product("a1", "t1", to_scratch="s_a1t1", to_output=[("v1", 1.0)])
    p.square("t1", to_scratch="s_t1sq")
    p.product("a1", "s_t1sq", to_scratch="s_a1t1sq", to_output=[("dx1", 0.5)])
    p.square("v0", to_scratch="s_v0sq")
    p.square("v1", to_output=[("v1_sq", 1.0)])

    p.linear("v0", "v1", 1.0)
    p.linear("s_v0t1", "dx1", 1.0)

    p.flag_implication("k_t1", "k_v1")
    p.flag_conjunction(["k_v1", "k_t2"], "k_v2")

    model = p.compile()
"""

from __future__ import annotations

import numpy as np


class CompiledNumericalTransformer:
    """A compiled looped MLP transformer for numerical programs."""

    def __init__(self, W_quad, W_out, W_lin, bias,
                 W_relu, bias_relu, W_relu_out,
                 layout, max_iterations=10):
        self.W_quad = W_quad
        self.W_out = W_out
        self.W_lin = W_lin
        self.bias = bias
        self.W_relu = W_relu
        self.bias_relu = bias_relu
        self.W_relu_out = W_relu_out
        self.layout = layout
        self.d_model = W_lin.shape[0]
        self.d_hidden_quad = W_quad.shape[1]
        self.d_hidden_relu = W_relu.shape[1]
        self.max_iterations = max_iterations

    def compute_delta(self, x):
        pre_square = x @ self.W_quad
        post_square = pre_square ** 2
        nonlinear_out = post_square @ self.W_out

        pre_relu = x @ self.W_relu + self.bias_relu
        post_relu = np.maximum(pre_relu, 0)
        relu_out = post_relu @ self.W_relu_out

        linear_out = x @ self.W_lin + self.bias
        return nonlinear_out + relu_out + linear_out

    def forward(self, initial_state, verbose=False):
        x = initial_state.copy()
        input_dims = self.layout["input_dims"]
        output_dims = self.layout["output_dims"]
        known_dims = self.layout["known_dims"]
        scratch_dims = self.layout["scratch_dims"]
        output_flag_map = self.layout["output_flag_map"]
        dim_names = self.layout["dim_names"]

        iterations_used = 0
        for i in range(1, self.max_iterations + 1):
            x_prev = x.copy()
            prev_known = {kd: x[kd] for kd in known_dims}
            delta = self.compute_delta(x)
            x_new = x.copy()

            for kd in known_dims:
                x_new[kd] = 1.0 if (x[kd] + delta[kd]) > 0.01 else 0.0

            for sd in scratch_dims:
                if abs(x[sd]) < 1e-10 and abs(delta[sd]) > 1e-10:
                    x_new[sd] = delta[sd]

            for od, kd in output_flag_map.items():
                if x_new[kd] > 0.5 and prev_known[kd] < 0.5:
                    x_new[od] = delta[od]
                else:
                    x_new[od] = x[od]

            for d in input_dims:
                x_new[d] = x[d]

            x = x_new
            iterations_used = i

            if verbose:
                changed = []
                for d in range(self.d_model):
                    if abs(x[d] - x_prev[d]) > 1e-10:
                        changed.append(f"{dim_names.get(d, f'd{d}')}={x[d]:.4f}")
                if changed:
                    print(f"    Iter {i}: {', '.join(changed)}")
                else:
                    print(f"    Iter {i}: fixpoint")

            if np.allclose(x, x_prev, atol=1e-8):
                break

        return x, iterations_used

    def param_count(self):
        total = (self.W_quad.size + self.W_out.size + self.W_lin.size + self.bias.size +
                 self.W_relu.size + self.bias_relu.size + self.W_relu_out.size)
        nonzero = (np.count_nonzero(self.W_quad) + np.count_nonzero(self.W_out) +
                   np.count_nonzero(self.W_lin) + np.count_nonzero(self.bias) +
                   np.count_nonzero(self.W_relu) + np.count_nonzero(self.bias_relu) +
                   np.count_nonzero(self.W_relu_out))
        return total, nonzero


class NumericalProgram:
    """
    Declarative specification for a numerical looped transformer program.

    Residual stream layout (determined at compile time):
        [inputs | outputs | known_flags | scratch]
    """

    def __init__(self):
        self._inputs: list[str] = []
        self._outputs: list[str] = []
        self._known_flags: list[str] = []
        self._scratch: list[str] = []
        self._products: list[dict] = []
        self._squares: list[dict] = []
        self._linears: list[tuple[str, str, float]] = []
        self._flag_implications: list[tuple[str, str]] = []
        self._flag_conjunctions: list[tuple[list[str], str]] = []
        self._output_flag_map: dict[str, str] = {}
        self._pwl_ops: list[dict] = []

    def input(self, *names: str):
        self._inputs.extend(names)

    def output(self, *names: str):
        self._outputs.extend(names)

    def known_flag(self, *names: str):
        self._known_flags.extend(names)

    def scratch(self, *names: str):
        self._scratch.extend(names)

    def output_requires(self, output_name: str, flag_name: str):
        self._output_flag_map[output_name] = flag_name

    def product(self, var_a: str, var_b: str,
                to_scratch: str | None = None,
                to_output: list[tuple[str, float]] | None = None):
        self._products.append({
            "a": var_a, "b": var_b,
            "scratch": to_scratch,
            "outputs": to_output or [],
        })

    def square(self, var: str,
               to_scratch: str | None = None,
               to_output: list[tuple[str, float]] | None = None):
        self._squares.append({
            "var": var,
            "scratch": to_scratch,
            "outputs": to_output or [],
        })

    def linear(self, source: str, target: str, weight: float = 1.0):
        self._linears.append((source, target, weight))

    def flag_implication(self, antecedent: str, consequent: str):
        self._flag_implications.append((antecedent, consequent))

    def flag_conjunction(self, antecedents: list[str], consequent: str):
        self._flag_conjunctions.append((list(antecedents), consequent))

    def piecewise_linear(self, source: str, target: str,
                         breakpoints: list[float], values: list[float]):
        self._pwl_ops.append({
            "source": source,
            "target": target,
            "breakpoints": breakpoints,
            "values": values,
        })

    def reciprocal_seed(self, source: str, target: str,
                        lo: float, hi: float, n_segments: int = 16):
        ratio = (hi / lo) ** (1.0 / n_segments)
        breakpoints = [lo * ratio ** i for i in range(n_segments + 1)]
        values = [1.0 / bp for bp in breakpoints]
        self.piecewise_linear(source, target, breakpoints, values)

    def compile(self, max_iterations: int = 10) -> CompiledNumericalTransformer:
        all_vars = self._inputs + self._outputs + self._known_flags + self._scratch
        dim_map = {name: i for i, name in enumerate(all_vars)}
        d_model = len(all_vars)

        n_quad = sum(2 for _ in self._products) + len(self._squares)
        W_quad = np.zeros((d_model, n_quad))
        W_out = np.zeros((n_quad, d_model))
        W_lin = np.zeros((d_model, d_model))
        bias = np.zeros(d_model)

        n_relu = 0
        for pwl in self._pwl_ops:
            n_relu += len(pwl["breakpoints"]) - 2

        W_relu = np.zeros((d_model, max(n_relu, 1)))
        bias_relu = np.zeros(max(n_relu, 1))
        W_relu_out = np.zeros((max(n_relu, 1), d_model))

        h = 0
        for prod in self._products:
            da = dim_map[prod["a"]]
            db = dim_map[prod["b"]]

            W_quad[da, h] = 1.0
            W_quad[db, h] = 1.0
            W_quad[da, h + 1] = 1.0
            W_quad[db, h + 1] = -1.0

            if prod["scratch"]:
                ds = dim_map[prod["scratch"]]
                W_out[h, ds] = 0.25
                W_out[h + 1, ds] = -0.25

            for out_name, coeff in prod["outputs"]:
                do = dim_map[out_name]
                W_out[h, do] = 0.25 * coeff
                W_out[h + 1, do] = -0.25 * coeff

            h += 2

        for sq in self._squares:
            dv = dim_map[sq["var"]]
            W_quad[dv, h] = 1.0

            if sq["scratch"]:
                ds = dim_map[sq["scratch"]]
                W_out[h, ds] = 1.0

            for out_name, coeff in sq["outputs"]:
                do = dim_map[out_name]
                W_out[h, do] = coeff

            h += 1

        r = 0
        for pwl in self._pwl_ops:
            src_dim = dim_map[pwl["source"]]
            tgt_dim = dim_map[pwl["target"]]
            bps = pwl["breakpoints"]
            vals = pwl["values"]
            slopes = [(vals[i + 1] - vals[i]) / (bps[i + 1] - bps[i])
                      for i in range(len(bps) - 1)]
            W_lin[src_dim, tgt_dim] += slopes[0]
            bias[tgt_dim] += vals[0] - slopes[0] * bps[0]
            for i in range(1, len(bps) - 1):
                slope_diff = slopes[i] - slopes[i - 1]
                W_relu[src_dim, r] = 1.0
                bias_relu[r] = -bps[i]
                W_relu_out[r, tgt_dim] = slope_diff
                r += 1

        for source, target, weight in self._linears:
            W_lin[dim_map[source], dim_map[target]] += weight

        for ant, con in self._flag_implications:
            W_lin[dim_map[ant], dim_map[con]] = 1.0

        for ants, con in self._flag_conjunctions:
            for ant in ants:
                W_lin[dim_map[ant], dim_map[con]] = 1.0
            bias[dim_map[con]] += -(len(ants) - 0.5)

        output_flag_map_dims = {}
        for out_name, flag_name in self._output_flag_map.items():
            output_flag_map_dims[dim_map[out_name]] = dim_map[flag_name]

        layout = {
            "dim_map": dim_map,
            "dim_names": {v: k for k, v in dim_map.items()},
            "input_dims": [dim_map[n] for n in self._inputs],
            "output_dims": [dim_map[n] for n in self._outputs],
            "known_dims": [dim_map[n] for n in self._known_flags],
            "scratch_dims": [dim_map[n] for n in self._scratch],
            "output_flag_map": output_flag_map_dims,
        }

        return CompiledNumericalTransformer(
            W_quad, W_out, W_lin, bias,
            W_relu, bias_relu, W_relu_out,
            layout, max_iterations,
        )

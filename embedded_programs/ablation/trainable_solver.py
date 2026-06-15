"""
Trainable replacements for compiled solvers used in ablation experiments.

Each solver mirrors the interface of the analytical solver it replaces but uses
randomly-initialized trainable weights instead of analytically-computed ones.
The architecture (weight shapes, activation functions) is identical to
CompiledNumericalTransformer so the only variable is weight quality.

These solvers produce discrete outputs (integers/answer indices) with no
gradient flowing through them, matching the compiled solvers' behavior.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.physics.physics import (
    D_MODEL_PHYSICS,
    EQ_INPUT_MAP,
    _COMPILED,
)
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import (
    SoftBCPInputs,
    SoftBCPOutput,
    MAX_ENTITY_SLOTS,
    MAX_PRED_SLOTS,
    MAX_RULES,
    READOUT_DIM,
)


# ---------------------------------------------------------------------------
# Core trainable MLP mirroring CompiledNumericalTransformer
# ---------------------------------------------------------------------------

class TrainableNumericalSolver(nn.Module):
    """Same compute_delta() architecture as CompiledNumericalTransformer but with
    random trainable weights instead of analytically-compiled ones."""

    def __init__(self, d_model: int, d_hidden_quad: int, d_hidden_relu: int,
                 max_iterations: int = 10):
        super().__init__()
        self.d_model = d_model
        self.d_hidden_quad = d_hidden_quad
        self.d_hidden_relu = d_hidden_relu
        self.max_iterations = max_iterations

        self.W_quad = nn.Parameter(torch.empty(d_model, d_hidden_quad))
        self.W_out = nn.Parameter(torch.empty(d_hidden_quad, d_model))
        self.W_lin = nn.Parameter(torch.empty(d_model, d_model))
        self.bias = nn.Parameter(torch.zeros(d_model))
        self.W_relu = nn.Parameter(torch.empty(d_model, d_hidden_relu))
        self.bias_relu = nn.Parameter(torch.zeros(d_hidden_relu))
        self.W_relu_out = nn.Parameter(torch.empty(d_hidden_relu, d_model))

        # Xavier init to keep activations reasonable
        nn.init.xavier_normal_(self.W_quad)
        nn.init.xavier_normal_(self.W_out)
        nn.init.xavier_normal_(self.W_lin)
        nn.init.xavier_normal_(self.W_relu)
        nn.init.xavier_normal_(self.W_relu_out)

    def compute_delta(self, x: np.ndarray) -> np.ndarray:
        """NumPy forward matching CompiledNumericalTransformer.compute_delta()."""
        W_quad = self.W_quad.detach().cpu().numpy()
        W_out = self.W_out.detach().cpu().numpy()
        W_lin = self.W_lin.detach().cpu().numpy()
        bias = self.bias.detach().cpu().numpy()
        W_relu = self.W_relu.detach().cpu().numpy()
        bias_relu = self.bias_relu.detach().cpu().numpy()
        W_relu_out = self.W_relu_out.detach().cpu().numpy()

        pre_square = x @ W_quad
        post_square = pre_square ** 2
        nonlinear_out = post_square @ W_out

        pre_relu = x @ W_relu + bias_relu
        post_relu = np.maximum(pre_relu, 0)
        relu_out = post_relu @ W_relu_out

        linear_out = x @ W_lin + bias
        return nonlinear_out + relu_out + linear_out

    def forward_numpy(self, initial_state: np.ndarray, layout: dict) -> tuple[np.ndarray, int]:
        """Run iterative forward pass matching CompiledNumericalTransformer.forward()."""
        x = initial_state.copy()
        input_dims = layout["input_dims"]
        output_dims = layout["output_dims"]
        known_dims = layout["known_dims"]
        scratch_dims = layout["scratch_dims"]
        output_flag_map = layout["output_flag_map"]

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

            if np.allclose(x, x_prev, atol=1e-8):
                break

        return x, iterations_used

    def param_count(self) -> tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        nonzero = sum(int((p.detach() != 0).sum().item()) for p in self.parameters())
        return total, nonzero


# ---------------------------------------------------------------------------
# Arithmetic: fixed-size trainable solver
# ---------------------------------------------------------------------------

class TrainableArithmeticSolver(nn.Module):
    """Fixed-size trainable solver replacing compile_and_run(ast).

    Uses D_MODEL_PHYSICS dimensions (the largest compiled solver size) so a
    single network handles all expression sizes. Input values are mapped to
    fixed slots, output is read from a fixed slot.
    """

    # Use physics dimensions as upper bound
    D_MODEL = D_MODEL_PHYSICS
    D_HIDDEN_QUAD = _COMPILED.d_hidden_quad
    D_HIDDEN_RELU = _COMPILED.d_hidden_relu

    # Fixed slot assignments
    MAX_INPUTS = 10  # up to 10 operand values
    OP_SLOTS = 10    # up to 10 op codes
    RESULT_SLOT = MAX_INPUTS + OP_SLOTS

    def __init__(self):
        super().__init__()
        self.solver = TrainableNumericalSolver(
            d_model=self.D_MODEL,
            d_hidden_quad=self.D_HIDDEN_QUAD,
            d_hidden_relu=self.D_HIDDEN_RELU,
            max_iterations=10,
        )
        # Build a synthetic layout for the iterative forward pass
        self._layout = {
            "input_dims": list(range(self.MAX_INPUTS + self.OP_SLOTS)),
            "output_dims": [self.RESULT_SLOT],
            "known_dims": [],
            "scratch_dims": list(range(self.RESULT_SLOT + 1, self.D_MODEL)),
            "output_flag_map": {},
        }

    def solve(self, input_vals: list[int], ops: list[tuple], n_operands: int, n_ops: int) -> int:
        """Same API as compile_and_run: input values + ops -> integer result."""
        x = np.zeros(self.D_MODEL)
        # Pack input values into fixed slots
        for i, v in enumerate(input_vals[:self.MAX_INPUTS]):
            x[i] = float(v)
        # Pack op codes into fixed slots
        op_map = {0: 1.0, 1: 2.0, 2: 3.0, 3: 4.0}  # ADD/SUB/MUL/DIV
        for i in range(min(n_ops, self.OP_SLOTS)):
            if i < len(ops):
                op_code = ops[i][0] if isinstance(ops[i], tuple) else int(ops[i])
                x[self.MAX_INPUTS + i] = op_map.get(op_code, 0.0)

        state, _ = self.solver.forward_numpy(x, self._layout)
        return max(0, int(round(state[self.RESULT_SLOT])))


# ---------------------------------------------------------------------------
# Physics: trainable solver sized from _COMPILED dimensions
# ---------------------------------------------------------------------------

class TrainablePhysicsSolver(nn.Module):
    """Trainable replacement for PhysicsProgram.solve().

    Sized identically to the compiled physics transformer.
    """

    def __init__(self):
        super().__init__()
        self.solver = TrainableNumericalSolver(
            d_model=_COMPILED.d_model,
            d_hidden_quad=_COMPILED.d_hidden_quad,
            d_hidden_relu=_COMPILED.d_hidden_relu,
            max_iterations=10,
        )
        self._layout = _COMPILED.layout

    def solve(self, equation_type: int, input_values: list[float]) -> float:
        """Same API as PhysicsProgram.solve()."""
        if equation_type not in EQ_INPUT_MAP:
            return 0.0
        input_names, flag_names, output_name = EQ_INPUT_MAP[equation_type]
        dm = self._layout["dim_map"]

        x = np.zeros(self.solver.d_model)
        for name, val in zip(input_names, input_values):
            if name in dm:
                x[dm[name]] = val
        for flag in flag_names:
            if flag in dm:
                x[dm[flag]] = 1.0

        state, _ = self.solver.forward_numpy(x, self._layout)
        result = float(state[dm[output_name]])
        if not np.isfinite(result):
            return 0.0
        return np.clip(result, -1e9, 1e9)


# ---------------------------------------------------------------------------
# Reasoning: trainable MLP replacing forward-chaining engines
# ---------------------------------------------------------------------------

class TrainableReasoningSolver(nn.Module):
    """Trainable replacement for SoftBCPEngine forward-chaining + HardMatrixEngine.

    The FactClassifier (learned interface) stays unchanged. This module replaces
    the analytical forward-chaining loop with a trainable MLP that maps the same
    inputs to answer logits directly.
    """

    def __init__(self, n_pred_slots: int = MAX_PRED_SLOTS):
        super().__init__()
        self.n_pred_slots = n_pred_slots

        # Input: truth_table row (2*P) + query_pred (2*P) + scalar features
        # The soft engine's readout is 8*P + 6; we mirror that MLP capacity
        readout_dim = READOUT_DIM  # 262

        # Trainable forward-chaining replacement: maps (truth_table, rules, query)
        # to the same readout vector that SoftBCPEngine produces
        tt_flat_dim = MAX_ENTITY_SLOTS * 2 * n_pred_slots
        rule_flat_dim = 2 * n_pred_slots * MAX_RULES
        cons_flat_dim = MAX_RULES * 2 * n_pred_slots
        thresh_dim = MAX_RULES
        query_dim = MAX_ENTITY_SLOTS + 2 * n_pred_slots
        total_input = tt_flat_dim + rule_flat_dim + cons_flat_dim + thresh_dim + query_dim

        # Two-layer MLP to produce readout vector
        hidden_dim = 512
        self.readout_net = nn.Sequential(
            nn.Linear(total_input, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, readout_dim),
        )
        nn.init.xavier_normal_(self.readout_net[0].weight)
        nn.init.zeros_(self.readout_net[0].bias)
        nn.init.xavier_normal_(self.readout_net[2].weight)
        nn.init.zeros_(self.readout_net[2].bias)

        # Classification heads matching SoftBCPEngine
        self.known_head = nn.Sequential(
            nn.Linear(readout_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 2),
        )
        self.polarity_head = nn.Sequential(
            nn.Linear(readout_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, 2),
        )

    def _pack_inputs(self, inputs: SoftBCPInputs) -> torch.Tensor:
        """Pack SoftBCPInputs into a flat tensor for the MLP."""
        B = inputs.truth_table.shape[0]
        parts = [
            inputs.truth_table.reshape(B, -1),
            inputs.W_rule.reshape(B, -1),
            inputs.W_cons.reshape(B, -1),
            inputs.thresholds.reshape(B, -1),
            inputs.query_entity.reshape(B, -1),
            inputs.query_pred.reshape(B, -1),
        ]
        # Pad each part to expected size
        expected_sizes = [
            MAX_ENTITY_SLOTS * 2 * self.n_pred_slots,
            2 * self.n_pred_slots * MAX_RULES,
            MAX_RULES * 2 * self.n_pred_slots,
            MAX_RULES,
            MAX_ENTITY_SLOTS,
            2 * self.n_pred_slots,
        ]
        padded = []
        for part, expected in zip(parts, expected_sizes):
            actual = part.shape[1]
            if actual < expected:
                pad = torch.zeros(B, expected - actual, device=part.device, dtype=part.dtype)
                padded.append(torch.cat([part, pad], dim=1))
            else:
                padded.append(part[:, :expected])
        return torch.cat(padded, dim=1)

    def soft_forward(self, inputs: SoftBCPInputs, beta: float = 10.0) -> SoftBCPOutput:
        """Trainable replacement for SoftBCPEngine.forward()."""
        packed = self._pack_inputs(inputs)
        readout = self.readout_net(packed.float())

        known_logits = self.known_head(readout)
        polarity_logits = self.polarity_head(readout)

        known_log_probs = F.log_softmax(known_logits, dim=-1)
        polarity_log_probs = F.log_softmax(polarity_logits, dim=-1)
        answer_logits = torch.cat([
            known_log_probs[:, 0:1] + polarity_log_probs[:, 0:1],
            known_log_probs[:, 0:1] + polarity_log_probs[:, 1:2],
            known_log_probs[:, 1:2],
        ], dim=-1)

        return SoftBCPOutput(
            known_logits=known_logits,
            polarity_logits=polarity_logits,
            answer_logits=answer_logits,
        )

    def hard_solve(
        self,
        truth_table: np.ndarray,
        W_rule: np.ndarray,
        W_cons: np.ndarray,
        thresholds: np.ndarray,
        query_entity_idx: int,
        query_pred_idx: int,
        n_steps: int = 10,
    ) -> int:
        """Trainable replacement for HardMatrixEngine.solve().

        Runs the trainable MLP on discretized inputs, producing a discrete answer.
        """
        n_preds = truth_table.shape[1] // 2
        n_entities = truth_table.shape[0]

        # Build one-hot query vectors
        query_entity = np.zeros(MAX_ENTITY_SLOTS)
        if query_entity_idx < MAX_ENTITY_SLOTS:
            query_entity[query_entity_idx] = 1.0
        query_pred = np.zeros(2 * self.n_pred_slots)
        if query_pred_idx < 2 * self.n_pred_slots:
            query_pred[query_pred_idx] = 1.0

        # Pad to expected sizes
        tt_padded = np.zeros((MAX_ENTITY_SLOTS, 2 * self.n_pred_slots))
        tt_padded[:min(n_entities, MAX_ENTITY_SLOTS), :min(2 * n_preds, 2 * self.n_pred_slots)] = \
            truth_table[:min(n_entities, MAX_ENTITY_SLOTS), :min(2 * n_preds, 2 * self.n_pred_slots)]

        W_rule_padded = np.zeros((2 * self.n_pred_slots, MAX_RULES))
        r_rows, r_cols = min(W_rule.shape[0], 2 * self.n_pred_slots), min(W_rule.shape[1], MAX_RULES)
        W_rule_padded[:r_rows, :r_cols] = W_rule[:r_rows, :r_cols]

        W_cons_padded = np.zeros((MAX_RULES, 2 * self.n_pred_slots))
        c_rows, c_cols = min(W_cons.shape[0], MAX_RULES), min(W_cons.shape[1], 2 * self.n_pred_slots)
        W_cons_padded[:c_rows, :c_cols] = W_cons[:c_rows, :c_cols]

        thresh_padded = np.zeros(MAX_RULES)
        t_len = min(thresholds.shape[0], MAX_RULES)
        thresh_padded[:t_len] = thresholds[:t_len]

        # Pack and run through MLP
        device = next(self.parameters()).device
        flat = np.concatenate([
            tt_padded.flatten(),
            W_rule_padded.flatten(),
            W_cons_padded.flatten(),
            thresh_padded,
            query_entity,
            query_pred,
        ])
        x = torch.tensor(flat, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            readout = self.readout_net(x)
            known_logits = self.known_head(readout)
            polarity_logits = self.polarity_head(readout)

        # Decode: known_head[0]=Known, [1]=Unknown; polarity_head[0]=True, [1]=False
        if known_logits[0, 1] > known_logits[0, 0]:
            return 2  # Unknown
        if polarity_logits[0, 0] >= polarity_logits[0, 1]:
            return 0  # True
        return 1  # False

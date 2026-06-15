"""
Tests for the learned physics detectors: EquationRouter, InputRoleNet,
OutputRoleNet, and supporting functions (compute_abacus_from_role,
reconstruct_positions).

Also tests split role_labels construction in PhysicsDataEncoder.build_sample().
"""

import random

import pytest
import torch
import torch.nn as nn

from embedded_programs.compiled_models.physics.physics import ALL_EQ_TYPES, EQ_FMA
from embedded_programs.compiled_models.physics.gpt2_physics_program import (
    EquationRouter,
    InputRoleNet,
    OutputRoleNet,
    TokenRoleNet,
    FrozenPhysicsProgram,
    NUM_EQ_CLASSES,
    NUM_ROLES,
    NUM_INPUT_ROLES,
    NUM_OUTPUT_ROLES,
    EQ_INPUT_WIDTHS,
    compute_abacus_from_role,
    reconstruct_positions,
)
from embedded_programs.constants import GPT2_DIM, SEQ_LEN
from embedded_programs.data.physics import (
    PhysicsDataEncoder,
    OUT_WIDTH,
    MAX_INPUT_GROUPS,
    MAX_DIGITS_PER_GROUP,
    collate_examples,
)


# ---------------------------------------------------------------------------
# EquationRouter
# ---------------------------------------------------------------------------

class TestEquationRouter:
    def test_output_shape(self):
        router = EquationRouter()
        B, T = 4, 64
        hidden = torch.randn(B, T, GPT2_DIM)
        mask = torch.ones(B, T)
        logits = router(hidden, mask)
        assert logits.shape == (B, NUM_EQ_CLASSES)

    def test_output_shape_no_mask(self):
        router = EquationRouter()
        B, T = 2, 32
        hidden = torch.randn(B, T, GPT2_DIM)
        logits = router(hidden)
        assert logits.shape == (B, NUM_EQ_CLASSES)

    def test_gradients_flow(self):
        router = EquationRouter()
        # Init last layer with non-zero weights so gradients propagate
        nn.init.normal_(router.net[2].weight, std=0.02)
        hidden = torch.randn(2, 32, GPT2_DIM, requires_grad=True)
        logits = router(hidden)
        loss = logits.sum()
        loss.backward()
        assert hidden.grad is not None
        assert hidden.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# InputRoleNet
# ---------------------------------------------------------------------------

class TestInputRoleNet:
    def test_output_shape(self):
        net = InputRoleNet()
        B, T = 4, 64
        hidden = torch.randn(B, T, GPT2_DIM)
        eq_type = torch.tensor([1, 5, 10, 0])
        logits = net(hidden, eq_type)
        assert logits.shape == (B, T, NUM_INPUT_ROLES)

    def test_gradients_flow(self):
        net = InputRoleNet()
        hidden = torch.randn(2, 32, GPT2_DIM, requires_grad=True)
        eq_type = torch.tensor([3, 7])
        logits = net(hidden, eq_type)
        loss = logits.sum()
        loss.backward()
        assert hidden.grad is not None


# ---------------------------------------------------------------------------
# OutputRoleNet
# ---------------------------------------------------------------------------

class TestOutputRoleNet:
    def test_output_shape(self):
        net = OutputRoleNet()
        B, T = 4, 64
        hidden = torch.randn(B, T, GPT2_DIM)
        eq_type = torch.tensor([1, 5, 10, 0])
        logits = net(hidden, eq_type)
        assert logits.shape == (B, T, NUM_OUTPUT_ROLES)

    def test_gradients_flow(self):
        net = OutputRoleNet()
        hidden = torch.randn(2, 32, GPT2_DIM, requires_grad=True)
        eq_type = torch.tensor([3, 7])
        logits = net(hidden, eq_type)
        loss = logits.sum()
        loss.backward()
        assert hidden.grad is not None


# ---------------------------------------------------------------------------
# Legacy TokenRoleNet (backward compat)
# ---------------------------------------------------------------------------

class TestTokenRoleNet:
    def test_output_shape(self):
        net = TokenRoleNet()
        B, T = 4, 64
        hidden = torch.randn(B, T, GPT2_DIM)
        eq_type = torch.tensor([1, 5, 10, 0])
        logits = net(hidden, eq_type)
        assert logits.shape == (B, T, NUM_ROLES)

    def test_gradients_flow(self):
        net = TokenRoleNet()
        hidden = torch.randn(2, 32, GPT2_DIM, requires_grad=True)
        eq_type = torch.tensor([3, 7])
        logits = net(hidden, eq_type)
        loss = logits.sum()
        loss.backward()
        assert hidden.grad is not None


# ---------------------------------------------------------------------------
# compute_abacus_from_role
# ---------------------------------------------------------------------------

class TestComputeAbacusFromRole:
    def test_known_equation(self):
        # EQ_FMA (eq_type=2) has widths [2, 2]
        # For role predictions, we just need to verify output shape
        B, T = 1, 32
        role_pred = torch.zeros(B, T, dtype=torch.long)
        result = compute_abacus_from_role([2], role_pred)
        assert result.shape == (1, MAX_INPUT_GROUPS * MAX_DIGITS_PER_GROUP)

    def test_fma_abacus_values(self):
        # EQ_FMA: widths = [2, 2], so:
        # group 0, pos 0: abacus = 2-0 = 2
        # group 0, pos 1: abacus = 2-1 = 1
        # group 1, pos 0: abacus = 2-0 = 2
        # group 1, pos 1: abacus = 2-1 = 1
        role_pred = torch.zeros(1, 32, dtype=torch.long)
        result = compute_abacus_from_role([2], role_pred)
        assert result[0, 0].item() == 2  # group 0, digit 0
        assert result[0, 1].item() == 1  # group 0, digit 1
        assert result[0, 3].item() == 2  # group 1, digit 0
        assert result[0, 4].item() == 1  # group 1, digit 1

    def test_not_physics_returns_zeros(self):
        role_pred = torch.zeros(1, 32, dtype=torch.long)
        result = compute_abacus_from_role([0], role_pred)
        assert result.sum().item() == 0


# ---------------------------------------------------------------------------
# reconstruct_positions (split input/output roles)
# ---------------------------------------------------------------------------

class TestReconstructPositions:
    def test_basic_reconstruction(self):
        B, T = 1, 50
        input_role_pred = torch.zeros(B, T, dtype=torch.long)
        output_role_pred = torch.zeros(B, T, dtype=torch.long)
        # Set some input roles: group 0, digits at positions 5 and 6
        input_role_pred[0, 5] = 1   # role 1 = group 0, digit 0
        input_role_pred[0, 6] = 2   # role 2 = group 0, digit 1
        # Set some output roles at positions 20–25 (roles 1-6)
        for oi in range(OUT_WIDTH):
            output_role_pred[0, 20 + oi] = 1 + oi

        input_pos, pred_pos = reconstruct_positions(input_role_pred, output_role_pred, [2])
        # Input: slot 0 should be position 5, slot 1 should be position 6
        assert input_pos[0, 0].item() == 5
        assert input_pos[0, 1].item() == 6
        # Output: positions shifted left by 1
        assert pred_pos[0, 0].item() == 19  # 20 - 1
        assert pred_pos[0, 1].item() == 20  # 21 - 1

    def test_empty_returns_negative_ones(self):
        input_role_pred = torch.zeros(1, 32, dtype=torch.long)
        output_role_pred = torch.zeros(1, 32, dtype=torch.long)
        input_pos, pred_pos = reconstruct_positions(input_role_pred, output_role_pred, [2])
        assert (input_pos == -1).all()
        assert (pred_pos == -1).all()


# ---------------------------------------------------------------------------
# Role label construction in build_sample
# ---------------------------------------------------------------------------

class TestRoleLabels:
    @pytest.fixture
    def tokenizer(self):
        from transformers import GPT2TokenizerFast
        tok = GPT2TokenizerFast.from_pretrained("gpt2")
        tok.pad_token = tok.eos_token
        return tok

    def test_role_labels_present(self, tokenizer):
        enc = PhysicsDataEncoder(tokenizer)
        rng = random.Random(42)
        sample = enc.build_sample(rng, eq_type=EQ_FMA)
        assert "role_labels" in sample
        assert "input_role_labels" in sample
        assert "output_role_labels" in sample
        assert len(sample["role_labels"]) == SEQ_LEN
        assert len(sample["input_role_labels"]) == SEQ_LEN
        assert len(sample["output_role_labels"]) == SEQ_LEN

    def test_input_role_labels_digits(self, tokenizer):
        enc = PhysicsDataEncoder(tokenizer)
        rng = random.Random(42)
        sample = enc.build_sample(rng, eq_type=EQ_FMA)
        input_role_labels = sample["input_role_labels"]
        input_positions = sample["input_positions"]
        # Check that input digit positions have correct input roles
        for gi in range(2):  # FMA has 2 input groups
            for pi in range(2):  # width 2
                pos = input_positions[gi * MAX_DIGITS_PER_GROUP + pi]
                if pos >= 0:
                    expected_role = 1 + gi * MAX_DIGITS_PER_GROUP + pi
                    assert input_role_labels[pos] == expected_role, (
                        f"group {gi}, digit {pi}: pos={pos}, "
                        f"expected role {expected_role}, got {input_role_labels[pos]}"
                    )

    def test_output_role_labels_digits(self, tokenizer):
        enc = PhysicsDataEncoder(tokenizer)
        rng = random.Random(42)
        sample = enc.build_sample(rng, eq_type=EQ_FMA)
        output_role_labels = sample["output_role_labels"]
        result_positions = sample["result_positions"]
        # Output digit positions should have roles 1–6
        for oi in range(OUT_WIDTH):
            pos = result_positions[oi]
            if pos >= 0:
                assert output_role_labels[pos] == 1 + oi

    def test_legacy_role_labels_input_digits(self, tokenizer):
        """Legacy role_labels still works for backward compat."""
        enc = PhysicsDataEncoder(tokenizer)
        rng = random.Random(42)
        sample = enc.build_sample(rng, eq_type=EQ_FMA)
        role_labels = sample["role_labels"]
        input_positions = sample["input_positions"]
        for gi in range(2):
            for pi in range(2):
                pos = input_positions[gi * MAX_DIGITS_PER_GROUP + pi]
                if pos >= 0:
                    expected_role = 1 + gi * MAX_DIGITS_PER_GROUP + pi
                    assert role_labels[pos] == expected_role

    def test_legacy_role_labels_output_digits(self, tokenizer):
        """Legacy role_labels output roles 25-30 still works."""
        enc = PhysicsDataEncoder(tokenizer)
        rng = random.Random(42)
        sample = enc.build_sample(rng, eq_type=EQ_FMA)
        role_labels = sample["role_labels"]
        result_positions = sample["result_positions"]
        for oi in range(OUT_WIDTH):
            pos = result_positions[oi]
            if pos >= 0:
                assert role_labels[pos] == 25 + oi

    @pytest.mark.parametrize("eq_type", ALL_EQ_TYPES)
    def test_role_labels_all_equations(self, tokenizer, eq_type):
        """Verify split role labels are valid for all 15 equation types."""
        enc = PhysicsDataEncoder(tokenizer)
        rng = random.Random(100 + eq_type)
        sample = enc.build_sample(rng, eq_type=eq_type)
        input_role_labels = sample["input_role_labels"]
        output_role_labels = sample["output_role_labels"]
        assert len(input_role_labels) == SEQ_LEN
        assert len(output_role_labels) == SEQ_LEN
        for r in input_role_labels:
            assert 0 <= r < NUM_INPUT_ROLES, f"Invalid input role {r} for eq_type {eq_type}"
        for r in output_role_labels:
            assert 0 <= r < NUM_OUTPUT_ROLES, f"Invalid output role {r} for eq_type {eq_type}"

    def test_collate_includes_split_role_labels(self, tokenizer):
        enc = PhysicsDataEncoder(tokenizer)
        rng = random.Random(42)
        examples = [enc.build_sample(rng, eq_type=EQ_FMA) for _ in range(4)]
        batch = collate_examples(examples)
        assert "input_role_labels" in batch
        assert "output_role_labels" in batch
        assert batch["input_role_labels"].shape == (4, SEQ_LEN)
        assert batch["output_role_labels"].shape == (4, SEQ_LEN)
        # Legacy still present
        assert "role_labels" in batch
        assert batch["role_labels"].shape == (4, SEQ_LEN)


# ---------------------------------------------------------------------------
# FrozenPhysicsProgram integration
# ---------------------------------------------------------------------------

class TestFrozenPhysicsProgramDetectors:
    def test_input_and_output_role_nets_exist(self):
        prog = FrozenPhysicsProgram()
        assert hasattr(prog, "router")
        assert hasattr(prog, "input_role_net")
        assert hasattr(prog, "output_role_net")
        assert isinstance(prog.router, EquationRouter)
        assert isinstance(prog.input_role_net, InputRoleNet)
        assert isinstance(prog.output_role_net, OutputRoleNet)

    def test_router_loss_shape(self):
        prog = FrozenPhysicsProgram()
        B, T = 2, 32
        hidden = torch.randn(B, T, GPT2_DIM)
        # Simulate a forward pass to get router logits
        prog.last_router_logits = prog.router(hidden)
        batch = {
            "is_physics": torch.tensor([True, False]),
            "equation_type": torch.tensor([2, -1]),
        }
        loss = prog.router_loss(batch)
        assert loss.shape == ()
        assert loss.item() >= 0

    def test_input_role_loss_shape(self):
        prog = FrozenPhysicsProgram()
        B, T = 2, 32
        hidden = torch.randn(B, T, GPT2_DIM)
        eq_type = torch.tensor([3, 3])
        prog.last_input_role_logits = prog.input_role_net(hidden, eq_type)
        batch = {
            "is_physics": torch.tensor([True, True]),
            "input_role_labels": torch.zeros(B, T, dtype=torch.long),
        }
        loss = prog.input_role_loss(batch)
        assert loss.shape == ()
        assert loss.item() >= 0

    def test_output_role_loss_shape(self):
        prog = FrozenPhysicsProgram()
        B, T = 2, 32
        hidden = torch.randn(B, T, GPT2_DIM)
        eq_type = torch.tensor([3, 3])
        prog.last_output_role_logits = prog.output_role_net(hidden, eq_type)
        batch = {
            "is_physics": torch.tensor([True, True]),
            "output_role_labels": torch.zeros(B, T, dtype=torch.long),
        }
        loss = prog.output_role_loss(batch)
        assert loss.shape == ()
        assert loss.item() >= 0


# ---------------------------------------------------------------------------
# Malus theta width fix
# ---------------------------------------------------------------------------

class TestMalusTheta:
    def test_theta_width_always_3(self):
        from embedded_programs.data.physics import generate_params, EQ_MALUS
        rng = random.Random(42)
        for _ in range(100):
            params = generate_params(rng, EQ_MALUS)
            assert params["input_widths"][1] == 3, (
                f"Malus theta width should be 3, got {params['input_widths'][1]} "
                f"for theta_rad_100={params['input_vals'][1]}"
            )

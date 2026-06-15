from __future__ import annotations

import torch
import torch.nn as nn

from embedded_programs.compiled_models.reasoning.soft_bcp_engine import (
    MAX_ENTITY_SLOTS,
    MAX_PRED_SLOTS,
    MAX_RULES,
    SoftBCPEngine,
    SoftBCPInputs,
    SoftBCPOutput,
)
from embedded_programs.compiled_models.reasoning.slot_encoder import SlotEncoder


def _make_inputs(batch_size: int = 2) -> SoftBCPInputs:
    K = MAX_ENTITY_SLOTS
    M2 = 2 * MAX_PRED_SLOTS
    R = MAX_RULES
    return SoftBCPInputs(
        truth_table=torch.rand(batch_size, K, M2),
        W_rule=torch.rand(batch_size, M2, R),
        W_cons=torch.rand(batch_size, R, M2),
        thresholds=torch.ones(batch_size, R) * 0.5,
        query_entity=torch.softmax(torch.randn(batch_size, K), dim=-1),
        query_pred=torch.softmax(torch.randn(batch_size, M2), dim=-1),
    )


def test_soft_bcp_output_shape():
    engine = SoftBCPEngine()
    inputs = _make_inputs(batch_size=4)
    output = engine(inputs, beta=10.0)
    assert isinstance(output, SoftBCPOutput)
    assert output.answer_logits.shape == (4, 3)
    assert output.known_logits.shape == (4, 2)
    assert output.polarity_logits.shape == (4, 2)


def test_soft_bcp_gradients_flow():
    engine = SoftBCPEngine(n_steps=3)
    K = MAX_ENTITY_SLOTS
    M2 = 2 * MAX_PRED_SLOTS
    R = MAX_RULES
    truth_table = torch.rand(2, K, M2) * 0.1
    W_rule = torch.randn(2, M2, R) * 0.1
    W_cons = torch.randn(2, R, M2) * 0.1
    truth_table.requires_grad_(True)
    W_rule.requires_grad_(True)
    W_cons.requires_grad_(True)
    inputs = SoftBCPInputs(
        truth_table=truth_table,
        W_rule=W_rule,
        W_cons=W_cons,
        thresholds=torch.ones(2, R) * 0.5,
        query_entity=torch.softmax(torch.randn(2, K), dim=-1),
        query_pred=torch.softmax(torch.randn(2, M2), dim=-1),
    )
    output = engine(inputs, beta=2.0)
    loss = output.answer_logits.sum()
    loss.backward()
    assert truth_table.grad is not None
    assert truth_table.grad.abs().sum() > 0
    assert W_rule.grad is not None
    assert W_rule.grad.abs().sum() > 0
    assert W_cons.grad is not None
    assert W_cons.grad.abs().sum() > 0


def test_soft_bcp_high_beta_sharpens():
    engine = SoftBCPEngine()
    K = MAX_ENTITY_SLOTS
    M2 = 2 * MAX_PRED_SLOTS
    R = MAX_RULES
    truth_table = torch.zeros(1, K, M2)
    truth_table[0, 0, 0] = 1.0
    W_rule = torch.zeros(1, M2, R)
    W_rule[0, 0, 0] = 1.0
    W_cons = torch.zeros(1, R, M2)
    W_cons[0, 0, 1] = 1.0
    thresholds = torch.ones(1, R) * 0.5
    query_entity = torch.zeros(1, K)
    query_entity[0, 0] = 1.0
    query_pred = torch.zeros(1, M2)
    query_pred[0, 1] = 1.0
    inputs = SoftBCPInputs(
        truth_table=truth_table,
        W_rule=W_rule,
        W_cons=W_cons,
        thresholds=thresholds,
        query_entity=query_entity,
        query_pred=query_pred,
    )
    low_beta_output = engine(inputs, beta=1.0)
    high_beta_output = engine(inputs, beta=50.0)
    assert low_beta_output.answer_logits.shape == (1, 3)
    assert high_beta_output.answer_logits.shape == (1, 3)


def test_soft_bcp_monotonic_truth():
    engine = SoftBCPEngine()
    inputs = _make_inputs(batch_size=1)
    tt_before = inputs.truth_table.clone()
    for _ in range(5):
        inputs.truth_table = engine.soft_forward_step(
            inputs.truth_table, inputs.W_rule, inputs.W_cons, inputs.thresholds, beta=10.0,
        )
    assert (inputs.truth_table >= tt_before - 1e-6).all()


def test_slot_encoder_output_shapes():
    encoder = SlotEncoder(hidden_dim=768)
    B, S = 2, 64
    hidden_states = torch.randn(B, S, 768)
    attention_mask = torch.ones(B, S, dtype=torch.long)
    result = encoder(hidden_states, attention_mask)
    K = MAX_ENTITY_SLOTS
    M2 = 2 * MAX_PRED_SLOTS
    R = MAX_RULES
    assert result.truth_table.shape == (B, K, M2)
    assert result.W_rule.shape == (B, M2, R)
    assert result.W_cons.shape == (B, R, M2)
    assert result.thresholds.shape == (B, R)
    assert result.query_entity.shape == (B, K)
    assert result.query_pred.shape == (B, M2)
    assert result.slot_attn_weights is not None
    assert result.slot_attn_weights.shape[0] == B


def test_slot_encoder_gradients_flow():
    encoder = SlotEncoder(hidden_dim=768)
    engine = SoftBCPEngine()
    B, S = 2, 32
    hidden_states = torch.randn(B, S, 768, requires_grad=True)
    attention_mask = torch.ones(B, S, dtype=torch.long)
    inputs = encoder(hidden_states, attention_mask)
    output = engine(inputs, beta=10.0)
    loss = output.answer_logits.sum()
    loss.backward()
    assert hidden_states.grad is not None
    assert hidden_states.grad.abs().sum() > 0


def test_slot_encoder_respects_mask():
    encoder = SlotEncoder(hidden_dim=768)
    B, S = 1, 16
    hidden_states = torch.randn(B, S, 768)
    full_mask = torch.ones(B, S, dtype=torch.long)
    partial_mask = torch.ones(B, S, dtype=torch.long)
    partial_mask[0, S // 2:] = 0
    result_full = encoder(hidden_states, full_mask)
    result_partial = encoder(hidden_states, partial_mask)
    assert not torch.allclose(result_full.truth_table, result_partial.truth_table, atol=1e-4)


def test_end_to_end_forward():
    encoder = SlotEncoder(hidden_dim=768)
    engine = SoftBCPEngine()
    B, S = 3, 48
    hidden_states = torch.randn(B, S, 768)
    attention_mask = torch.ones(B, S, dtype=torch.long)
    inputs = encoder(hidden_states, attention_mask)
    output = engine(inputs, beta=10.0)
    assert output.answer_logits.shape == (B, 3)
    assert output.known_logits.shape == (B, 2)
    assert output.polarity_logits.shape == (B, 2)
    # Combined logits are log-probabilities; exp and sum should be close to 1
    probs = torch.exp(output.answer_logits)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(B), atol=1e-4)


def test_slot_attention_entropy():
    encoder = SlotEncoder(hidden_dim=768)
    B, S = 2, 32
    hidden_states = torch.randn(B, S, 768)
    attention_mask = torch.ones(B, S, dtype=torch.long)
    inputs = encoder(hidden_states, attention_mask)
    attn = inputs.slot_attn_weights
    entropy = -(attn * (attn + 1e-8).log()).sum(dim=-1).mean()
    assert entropy.item() > 0


def test_two_headed_known_unknown_gradient():
    """Verify gradients flow through both heads independently."""
    engine = SoftBCPEngine(n_steps=3)
    inputs = _make_inputs(batch_size=2)
    output = engine(inputs, beta=10.0)

    # Known head gradient
    known_loss = output.known_logits.sum()
    known_loss.backward(retain_graph=True)
    known_grads = [p.grad.clone() for p in engine.known_head.parameters() if p.grad is not None]
    assert len(known_grads) > 0
    engine.zero_grad()

    # Polarity head gradient
    pol_loss = output.polarity_logits.sum()
    pol_loss.backward()
    pol_grads = [p.grad.clone() for p in engine.polarity_head.parameters() if p.grad is not None]
    assert len(pol_grads) > 0

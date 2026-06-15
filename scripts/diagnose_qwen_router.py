"""Diagnose Qwen physics router failure.

The router has never converged (20-40% accuracy vs GPT-2's 100%).
This script probes hidden state statistics, attention patterns,
per-equation accuracy, layer sweep, and gradient checkpointing interaction.

Usage:
    uv run python scripts/diagnose_qwen_router.py
"""
import random
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.runtime import setup_environment, load_qwen_tokenizer
from embedded_programs.constants import QWEN_DIM
from embedded_programs.data.physics import (
    PhysicsDataEncoder,
    collate_examples,
    move_batch,
    ALL_EQ_TYPES,
    OUT_WIDTH,
)
from embedded_programs.compiled_models.physics.physics import EQ_NAMES
from embedded_programs.compiled_models.physics.qwen_physics_program import (
    NUM_EQ_CLASSES,
)
from embedded_programs.models.physics.physics_model_qwen import (
    PhysicsHybridQwenLM,
    ENCODER_LAYER,
)

CHECKPOINT = Path("/home/data/models/embedded_programs/qwen_physics/phase4_wp.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_PER_EQ = 10  # examples per equation type
BATCH_SIZE = 32

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _header(label: str) -> None:
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")


def load_model():
    setup_environment()
    tokenizer = load_qwen_tokenizer()
    model = PhysicsHybridQwenLM()
    model.load_checkpoint(CHECKPOINT)
    model.to(DEVICE)
    model.eval()
    return model, tokenizer


def generate_batch(tokenizer, eq_types: list[int] | None = None, n: int = BATCH_SIZE, seed: int = 42):
    """Generate a batch of physics examples, optionally restricted to specific eq types."""
    encoder = PhysicsDataEncoder(tokenizer)
    rng = random.Random(seed)
    samples = []
    if eq_types is not None:
        for eq in eq_types:
            for _ in range(n // len(eq_types)):
                samples.append(encoder.build_sample(rng, eq_type=eq, training=False))
    else:
        for _ in range(n):
            samples.append(encoder.build_sample(rng, training=False))
    batch = collate_examples(samples)
    return move_batch(batch, DEVICE)


# ---------------------------------------------------------------------------
# 1. Hidden state statistics at encoder layer
# ---------------------------------------------------------------------------

def probe_hidden_states(model, batch):
    """Extract hidden states at each layer and compute statistics."""
    _header("1. Hidden State Statistics")

    # Hook to capture hidden states at specific layers
    hidden_captures = {}

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                h = output[0]
            else:
                h = output
            hidden_captures[layer_idx] = h.detach().float()
        return hook_fn

    # Register hooks on the raw blocks
    hooks = []
    for i in [0, 1, 2, 4, 8, 14, 20, 27]:
        layer = model.model.model.layers[i]
        # The encoder layer is wrapped; hook the wrapper
        if hasattr(layer, 'block'):
            h = layer.block.register_forward_hook(make_hook(i))
        else:
            h = layer.register_forward_hook(make_hook(i))
        hooks.append(h)

    with torch.no_grad():
        model(batch)

    for h in hooks:
        h.remove()

    print(f"\n{'Layer':>6}  {'Mean Norm':>10}  {'Std Norm':>10}  {'Min Norm':>10}  {'Max Norm':>10}  {'Mean Val':>10}  {'Std Val':>10}")
    print("-" * 80)
    for layer_idx in sorted(hidden_captures.keys()):
        h = hidden_captures[layer_idx]  # (B, T, D)
        norms = h.norm(dim=-1)  # (B, T)
        print(f"{layer_idx:>6}  {norms.mean():>10.3f}  {norms.std():>10.3f}  "
              f"{norms.min():>10.3f}  {norms.max():>10.3f}  "
              f"{h.mean():>10.5f}  {h.std():>10.5f}")

    return hidden_captures


# ---------------------------------------------------------------------------
# 2. Router attention weight distribution
# ---------------------------------------------------------------------------

def probe_router_attention(model, batch, hidden_captures):
    """Analyze the router's cross-attention pooling weights."""
    _header("2. Router Attention Weight Distribution")

    # Get hidden states at encoder layer
    enc_h = hidden_captures.get(ENCODER_LAYER)
    if enc_h is None:
        print("ERROR: No hidden states captured at encoder layer")
        return

    router = model.encoder.router
    attention_mask = batch.get("attention_mask")

    with torch.no_grad():
        scores = torch.einsum("d,btd->bt", router.pool_query.float(), enc_h)
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask.bool(), float("-inf"))
        weights = torch.softmax(scores, dim=-1)  # (B, T)

    # Entropy of attention weights
    log_weights = torch.log(weights + 1e-10)
    entropy = -(weights * log_weights).sum(dim=-1)  # (B,)
    seq_len = (attention_mask.sum(dim=-1).float() if attention_mask is not None
               else torch.tensor([weights.shape[1]] * weights.shape[0], dtype=torch.float))
    max_entropy = torch.log(seq_len)

    print(f"\nAttention entropy:  mean={entropy.mean():.3f}  std={entropy.std():.3f}")
    print(f"Max possible entropy: mean={max_entropy.mean():.3f}")
    print(f"Normalized entropy (0=peaked, 1=uniform): {(entropy / max_entropy).mean():.3f}")

    # Top-k attended positions
    topk_vals, topk_idx = weights.topk(5, dim=-1)
    print(f"\nTop-5 attention weights (first 5 examples):")
    for bi in range(min(5, weights.shape[0])):
        vals = [f"{v:.3f}" for v in topk_vals[bi].tolist()]
        idxs = topk_idx[bi].tolist()
        print(f"  Example {bi}: positions={idxs}  weights={vals}")

    # Per equation type: does attention focus differ?
    eq_type = batch["equation_type"]
    is_phys = batch["is_physics"]
    print(f"\nPer-equation attention entropy:")
    for et in sorted(set(eq_type.tolist())):
        if et < 0:
            continue
        mask = (eq_type == et) & is_phys
        if mask.any():
            eq_entropy = entropy[mask]
            eq_norm_entropy = (entropy[mask] / max_entropy[mask])
            print(f"  eq={et:>2} ({EQ_NAMES.get(et, '?'):>15}): "
                  f"entropy={eq_entropy.mean():.3f}  norm={eq_norm_entropy.mean():.3f}")


# ---------------------------------------------------------------------------
# 3. Per-equation router accuracy (the core diagnostic)
# ---------------------------------------------------------------------------

def probe_per_equation_accuracy(model, tokenizer):
    """Generate examples for each equation type and check router predictions."""
    _header("3. Per-Equation Router Accuracy")

    encoder = PhysicsDataEncoder(tokenizer)
    rng = random.Random(123)

    confusion = defaultdict(lambda: defaultdict(int))
    per_eq_correct = defaultdict(int)
    per_eq_total = defaultdict(int)
    all_logits = []
    all_targets = []

    for eq_type in ALL_EQ_TYPES:
        samples = [encoder.build_sample(rng, eq_type=eq_type, training=False)
                   for _ in range(N_PER_EQ)]
        batch = collate_examples(samples)
        batch = move_batch(batch, DEVICE)

        with torch.no_grad():
            model(batch)

        router_logits = model.encoder.last_router_logits  # (B, 16)
        if router_logits is None:
            print(f"  eq={eq_type}: NO ROUTER LOGITS")
            continue

        target_class = eq_type + 1  # equation_type 0-14 -> class 1-15
        preds = router_logits.argmax(dim=-1)  # (B,)
        probs = F.softmax(router_logits.float(), dim=-1)

        correct = (preds == target_class).sum().item()
        total = len(samples)
        per_eq_correct[eq_type] = correct
        per_eq_total[eq_type] = total

        all_logits.append(router_logits)
        all_targets.extend([target_class] * total)

        # Confusion tracking
        for p in preds.tolist():
            confusion[target_class][p] += 1

        # Print per-equation details
        mean_prob_correct = probs[:, target_class].mean().item()
        max_prob, max_class = probs.max(dim=-1)
        print(f"  eq={eq_type:>2} ({EQ_NAMES.get(eq_type, '?'):>15}): "
              f"acc={correct}/{total}  "
              f"P(correct)={mean_prob_correct:.3f}  "
              f"P(argmax)={max_prob.mean():.3f}  "
              f"top_pred={max_class.float().mean():.1f}")

    # Overall
    total_correct = sum(per_eq_correct.values())
    total_n = sum(per_eq_total.values())
    print(f"\n  OVERALL: {total_correct}/{total_n} = {total_correct/max(total_n,1):.3f}")

    # Confusion matrix summary (top confusions)
    print(f"\n  Top confusions (true -> predicted: count):")
    confusions = []
    for true_cls, pred_dict in confusion.items():
        for pred_cls, count in pred_dict.items():
            if true_cls != pred_cls:
                confusions.append((count, true_cls, pred_cls))
    confusions.sort(reverse=True)
    for count, true_cls, pred_cls in confusions[:15]:
        true_name = EQ_NAMES.get(true_cls - 1, "none") if true_cls > 0 else "none"
        pred_name = EQ_NAMES.get(pred_cls - 1, "none") if pred_cls > 0 else "none"
        print(f"    {true_name:>15} -> {pred_name:>15}: {count}")

    # Logit statistics
    all_logits_t = torch.cat(all_logits, dim=0)
    print(f"\n  Logit statistics:")
    print(f"    mean={all_logits_t.mean():.4f}  std={all_logits_t.std():.4f}  "
          f"min={all_logits_t.min():.4f}  max={all_logits_t.max():.4f}")


# ---------------------------------------------------------------------------
# 4. Layer sweep: where does equation info become accessible?
# ---------------------------------------------------------------------------

def layer_sweep(model, tokenizer):
    """Test router accuracy using hidden states from different layers."""
    _header("4. Layer Sweep — Where Is Equation Info Accessible?")

    # Generate a batch with diverse equation types
    encoder = PhysicsDataEncoder(tokenizer)
    rng = random.Random(456)
    samples = []
    for eq_type in ALL_EQ_TYPES:
        for _ in range(4):  # 4 per eq = 60 total
            samples.append(encoder.build_sample(rng, eq_type=eq_type, training=False))
    batch = collate_examples(samples)
    batch = move_batch(batch, DEVICE)

    # Capture hidden states from all candidate layers
    test_layers = [0, 1, 2, 4, 6, 8, 12, 16, 20, 24, 27]
    hidden_captures = {}

    def make_hook(layer_idx):
        def hook_fn(module, input, output):
            if isinstance(output, tuple):
                h = output[0]
            else:
                h = output
            hidden_captures[layer_idx] = h.detach().float()
        return hook_fn

    hooks = []
    for i in test_layers:
        layer = model.model.model.layers[i]
        if hasattr(layer, 'block'):
            h = layer.block.register_forward_hook(make_hook(i))
        else:
            h = layer.register_forward_hook(make_hook(i))
        hooks.append(h)

    with torch.no_grad():
        model(batch)

    for h in hooks:
        h.remove()

    # Build targets
    eq_types = batch["equation_type"]  # (B,)
    is_phys = batch["is_physics"]
    targets = torch.where(is_phys, eq_types + 1, torch.zeros_like(eq_types)).clamp(0, NUM_EQ_CLASSES - 1)
    phys_mask = is_phys.bool()

    router = model.encoder.router
    attention_mask = batch.get("attention_mask")

    print(f"\n{'Layer':>6}  {'Router Acc':>11}  {'Loss':>8}  {'Mean Conf':>10}  {'Entropy':>9}")
    print("-" * 55)

    for layer_idx in sorted(hidden_captures.keys()):
        h = hidden_captures[layer_idx]

        with torch.no_grad():
            logits = router(h, attention_mask)  # (B, 16)
            loss = F.cross_entropy(logits, targets)
            preds = logits.argmax(dim=-1)
            probs = F.softmax(logits.float(), dim=-1)

            if phys_mask.any():
                acc = (preds[phys_mask] == targets[phys_mask]).float().mean().item()
                conf = probs[phys_mask].max(dim=-1).values.mean().item()
                log_probs = torch.log(probs[phys_mask] + 1e-10)
                ent = -(probs[phys_mask] * log_probs).sum(dim=-1).mean().item()
            else:
                acc = conf = ent = 0.0

        marker = " <-- current" if layer_idx == ENCODER_LAYER else ""
        print(f"{layer_idx:>6}  {acc:>11.3f}  {loss.item():>8.3f}  {conf:>10.3f}  {ent:>9.3f}{marker}")


# ---------------------------------------------------------------------------
# 5. Gradient checkpointing double-execution test
# ---------------------------------------------------------------------------

def test_gradient_checkpointing(model, tokenizer):
    """Check if gradient checkpointing causes double execution of the encoder.

    We instrument FrozenPhysicsProgram.forward to count how many times
    it's called per training step — should be 1 in forward, but gradient
    checkpointing causes a 2nd call during backward.
    """
    _header("5. Gradient Checkpointing Double-Execution Test")

    call_count = [0]
    original_forward = model.encoder.__class__.forward

    def counting_forward(self, hidden_states, context, solver_state=None):
        call_count[0] += 1
        return original_forward(self, hidden_states, context, solver_state)

    model.encoder.__class__.forward = counting_forward

    # Generate a small training batch
    batch = generate_batch(tokenizer, n=4, seed=789)
    batch["is_physics"] = torch.ones(batch["input_ids"].shape[0], dtype=torch.bool, device=DEVICE)

    # Forward + backward (training mode)
    model.train()
    call_count[0] = 0

    outputs = model(batch)
    print(f"  Forward-only call count: {call_count[0]}")

    # Now do backward
    call_count[0] = 0
    loss = outputs.loss
    rtr_loss = model.encoder.router_loss(batch)
    total_loss = loss + rtr_loss
    total_loss.backward()
    print(f"  Backward call count (recomputation): {call_count[0]}")

    # Check if last_router_logits still has grad_fn after backward
    logits = model.encoder.last_router_logits
    if logits is not None:
        print(f"  last_router_logits.requires_grad: {logits.requires_grad}")
        print(f"  last_router_logits.grad_fn: {logits.grad_fn}")
        print(f"  last_router_logits.shape: {logits.shape}")
    else:
        print("  WARNING: last_router_logits is None after backward!")

    # Restore
    model.encoder.__class__.forward = original_forward
    model.eval()
    model.zero_grad()

    # Now test WITHOUT gradient checkpointing
    print(f"\n  Testing WITHOUT gradient checkpointing:")
    model.model.model.gradient_checkpointing_disable()
    model.encoder.__class__.forward = counting_forward

    model.train()
    call_count[0] = 0
    outputs2 = model(batch)
    forward_count = call_count[0]
    print(f"  Forward-only call count: {forward_count}")

    call_count[0] = 0
    loss2 = outputs2.loss
    rtr_loss2 = model.encoder.router_loss(batch)
    total_loss2 = loss2 + rtr_loss2
    total_loss2.backward()
    print(f"  Backward call count (no recomputation): {call_count[0]}")

    logits2 = model.encoder.last_router_logits
    if logits2 is not None:
        print(f"  last_router_logits.requires_grad: {logits2.requires_grad}")
        print(f"  last_router_logits.grad_fn: {logits2.grad_fn}")
    else:
        print("  WARNING: last_router_logits is None!")

    # Restore gradient checkpointing
    model.encoder.__class__.forward = original_forward
    model.model.model.gradient_checkpointing_enable()
    model.eval()
    model.zero_grad()


# ---------------------------------------------------------------------------
# 6. Check if router gradients actually flow
# ---------------------------------------------------------------------------

def check_router_gradients(model, tokenizer):
    """Verify that router parameters receive nonzero gradients during training."""
    _header("6. Router Gradient Flow Check")

    batch = generate_batch(tokenizer, n=8, seed=999)
    batch["is_physics"] = torch.ones(batch["input_ids"].shape[0], dtype=torch.bool, device=DEVICE)

    model.train()
    model.zero_grad()

    outputs = model(batch)
    rtr_loss = model.encoder.router_loss(batch)
    print(f"  Router loss value: {rtr_loss.item():.4f}")
    print(f"  Router loss requires_grad: {rtr_loss.requires_grad}")
    print(f"  Router loss grad_fn: {rtr_loss.grad_fn}")

    if rtr_loss.requires_grad:
        rtr_loss.backward(retain_graph=True)

        # Check gradients on router parameters
        router = model.encoder.router
        print(f"\n  Router parameter gradients:")
        for name, param in router.named_parameters():
            if param.grad is not None:
                grad_norm = param.grad.norm().item()
                print(f"    {name:>20}: grad_norm={grad_norm:.6f}  param_norm={param.data.norm():.4f}")
            else:
                print(f"    {name:>20}: NO GRADIENT")
    else:
        print("  WARNING: Router loss has no gradient! This confirms the bug.")

    model.eval()
    model.zero_grad()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("Loading model from", CHECKPOINT)
    model, tokenizer = load_model()
    print(f"Model loaded. Device: {DEVICE}")
    print(f"Encoder layer: {ENCODER_LAYER}")
    print(f"Gradient checkpointing: {model.model.model.is_gradient_checkpointing if hasattr(model.model.model, 'is_gradient_checkpointing') else 'unknown'}")

    # 1. Hidden state statistics
    batch = generate_batch(tokenizer)
    hidden_captures = probe_hidden_states(model, batch)

    # 2. Router attention
    probe_router_attention(model, batch, hidden_captures)

    # 3. Per-equation accuracy
    probe_per_equation_accuracy(model, tokenizer)

    # 4. Layer sweep
    layer_sweep(model, tokenizer)

    # 5. Gradient checkpointing test (this modifies model state temporarily)
    test_gradient_checkpointing(model, tokenizer)

    # 6. Gradient flow check
    check_router_gradients(model, tokenizer)

    _header("DIAGNOSTIC COMPLETE")


if __name__ == "__main__":
    main()

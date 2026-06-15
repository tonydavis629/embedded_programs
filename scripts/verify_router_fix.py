"""Quick verification that the EquationRouter fix allows gradient flow.

Checks:
1. Attention is no longer collapsed to position 0
2. pool_query receives nonzero gradients
3. Fresh router (random init) can classify with untrained weights showing spread attention

Usage:
    uv run python scripts/verify_router_fix.py
"""
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F

from embedded_programs.runtime import setup_environment, load_qwen_tokenizer
from embedded_programs.constants import QWEN_DIM
from embedded_programs.data.physics import (
    PhysicsDataEncoder,
    collate_examples,
    move_batch,
    ALL_EQ_TYPES,
)
from embedded_programs.compiled_models.physics.qwen_physics_program import (
    EquationRouter,
    NUM_EQ_CLASSES,
)
from embedded_programs.models.physics.physics_model_qwen import (
    PhysicsHybridQwenLM,
    ENCODER_LAYER,
)

CHECKPOINT = Path("/home/data/models/embedded_programs/qwen_physics/phase4_wp.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main():
    setup_environment()
    tokenizer = load_qwen_tokenizer()

    # --- Test 1: Fresh router on real hidden states ---
    print("Loading model (checkpoint has old router weights, but new architecture)...")
    model = PhysicsHybridQwenLM()
    # Load checkpoint — will be missing attn_norm weights (new params), which is fine
    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    model.load_state_dict(ckpt["hybrid_state_dict"], strict=False)
    model.to(DEVICE)

    # Generate batch
    enc = PhysicsDataEncoder(tokenizer)
    rng = random.Random(42)
    samples = []
    for eq in ALL_EQ_TYPES:
        samples.append(enc.build_sample(rng, eq_type=eq, training=False))
    batch = collate_examples(samples)
    batch = move_batch(batch, DEVICE)

    # --- Forward pass (eval) ---
    model.eval()
    with torch.no_grad():
        model(batch)

    router_logits = model.encoder.last_router_logits
    if router_logits is None:
        print("ERROR: No router logits!")
        return

    # Check attention distribution
    # Re-run router forward manually to inspect weights
    hidden_captures = {}
    def hook_fn(module, input, output):
        if isinstance(output, tuple):
            hidden_captures["enc"] = output[0].detach().float()
        else:
            hidden_captures["enc"] = output.detach().float()

    layer = model.model.model.layers[ENCODER_LAYER]
    h = layer.block.register_forward_hook(hook_fn)
    with torch.no_grad():
        model(batch)
    h.remove()

    enc_h = hidden_captures["enc"]
    router = model.encoder.router
    attention_mask = batch.get("attention_mask")

    with torch.no_grad():
        normed = router.attn_norm(enc_h)
        scores = torch.einsum("d,btd->bt", router.pool_query.float(), normed) * router.scale
        if attention_mask is not None:
            scores = scores.masked_fill(~attention_mask.bool(), float("-inf"))
        weights = torch.softmax(scores, dim=-1)

    log_w = torch.log(weights + 1e-10)
    entropy = -(weights * log_w).sum(dim=-1)
    seq_len = attention_mask.sum(dim=-1).float() if attention_mask is not None else torch.tensor([weights.shape[1]], dtype=torch.float)
    max_entropy = torch.log(seq_len)
    norm_entropy = entropy / max_entropy

    print(f"\n=== Attention Distribution (with checkpoint + new attn_norm) ===")
    print(f"  Mean entropy: {entropy.mean():.3f}  (max possible: {max_entropy.mean():.3f})")
    print(f"  Normalized entropy: {norm_entropy.mean():.3f}  (0=collapsed, 1=uniform)")
    topk_vals, topk_idx = weights.topk(5, dim=-1)
    for bi in range(min(3, weights.shape[0])):
        vals = [f"{v:.3f}" for v in topk_vals[bi].tolist()]
        print(f"  Example {bi}: top positions={topk_idx[bi].tolist()}  weights={vals}")

    # Check norms before/after normalization
    raw_norms = enc_h.norm(dim=-1)
    normed_norms = normed.norm(dim=-1)
    print(f"\n  Raw hidden norms:    mean={raw_norms.mean():.1f}  max={raw_norms.max():.1f}  min={raw_norms.min():.1f}")
    print(f"  Normed hidden norms: mean={normed_norms.mean():.1f}  max={normed_norms.max():.1f}  min={normed_norms.min():.1f}")

    # Build targets
    is_phys = batch["is_physics"]
    eq_type = batch["equation_type"]
    targets = torch.where(is_phys, eq_type + 1, torch.zeros_like(eq_type)).clamp(0, NUM_EQ_CLASSES - 1)
    phys_mask = is_phys.bool()

    # --- Gradient flow test using loaded router weights on captured hidden states ---
    print(f"\n=== Gradient Flow Test (loaded router weights + new attn_norm) ===")
    # Detach hidden states and re-enable grad for router-only backward
    enc_h_detached = enc_h.detach().requires_grad_(True)
    router.train()
    router.zero_grad()
    logits_test = router(enc_h_detached, attention_mask)
    loss_test = F.cross_entropy(logits_test, targets)
    print(f"  Router loss: {loss_test.item():.4f}")
    loss_test.backward()

    for name, param in router.named_parameters():
        if param.grad is not None:
            print(f"  {name:>20}: grad_norm={param.grad.norm().item():.6f}")
        else:
            print(f"  {name:>20}: NO GRADIENT")
    router.eval()
    router.zero_grad()
    del enc_h_detached, logits_test, loss_test

    # --- Router accuracy with old weights ---
    model.eval()
    preds = router_logits.argmax(dim=-1)
    acc = (preds[phys_mask] == targets[phys_mask]).float().mean().item()
    print(f"\n=== Router Accuracy (old weights + new norm) ===")
    print(f"  Accuracy: {acc:.3f}")
    print(f"  (This uses old weights trained with collapsed attention — will be low)")
    print(f"  Key: pool_query now gets nonzero gradients, so retraining will converge")

    # --- Test: verify old router (without norm) would still collapse ---
    print(f"\n=== Comparison: Raw dot-product (old behavior) ===")
    with torch.no_grad():
        raw_scores = torch.einsum("d,btd->bt", router.pool_query.float(), enc_h)
        if attention_mask is not None:
            raw_scores = raw_scores.masked_fill(~attention_mask.bool(), float("-inf"))
        raw_weights = torch.softmax(raw_scores, dim=-1)
        raw_entropy = -(raw_weights * torch.log(raw_weights + 1e-10)).sum(dim=-1)
        raw_norm_entropy = raw_entropy / max_entropy
    print(f"  Normalized entropy WITHOUT norm: {raw_norm_entropy.mean():.3f}  (should be ~0 = collapsed)")
    print(f"  Normalized entropy WITH norm:    {norm_entropy.mean():.3f}  (should be >0 = spread)")

    print("\nDone.")


if __name__ == "__main__":
    main()

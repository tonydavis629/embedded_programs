"""Diagnostic: why is physics focus loss noisy and not dropping cleanly?

Probes the trained model to understand:
1. Per-position breakdown: which digit positions have high loss?
2. Decoder contribution: how much does the decoder residual help vs hurt?
3. Per-equation breakdown: which equations dominate focus loss?
4. Token-level analysis: what does the model predict vs ground truth at answer positions?
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast

from embedded_programs.constants import MODELS_ROOT, SEQ_LEN, DTYPE
from embedded_programs.data.physics import (
    PhysicsDataEncoder, collate_examples, TRAIN_TEMPLATES, NOVEL_TEMPLATES,
    OUT_WIDTH,
)
from embedded_programs.compiled_models.physics.physics import EQ_NAMES as EQUATION_NAMES
from embedded_programs.models.physics.physics_model import PhysicsHybridGPT2LM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
CHECKPOINT = MODELS_ROOT / "physics" / "phase3_final.pt"
N_SAMPLES = 32  # per equation


def load_model(tokenizer):
    model = PhysicsHybridGPT2LM()
    model.load_checkpoint(CHECKPOINT)
    model.to(DEVICE).eval()
    return model


def probe_focus_positions(model, batch, tokenizer, digit_token_ids):
    """Break down focus loss by digit position within the answer."""
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=DEVICE == "cuda"):
        outputs = model(batch)

    logits = outputs.logits.float()
    labels = batch["labels"]
    program_mask = batch["program_mask"]
    pred_positions = batch.get("prediction_positions")

    B, T, V = logits.shape
    results = []

    for bi in range(B):
        mask = program_mask[bi].bool()
        if not mask.any():
            continue

        positions = torch.where(mask)[0].tolist()
        eq_type = int(batch["equation_type"][bi].item())

        for rank, pos in enumerate(positions):
            if pos >= T - 1:
                continue
            target = labels[bi, pos + 1].item()
            if target == -100:
                continue

            logit_at_pos = logits[bi, pos]
            loss = F.cross_entropy(logit_at_pos.unsqueeze(0),
                                   torch.tensor([target], device=DEVICE)).item()

            # Top-5 predictions
            probs = F.softmax(logit_at_pos, dim=-1)
            top5_probs, top5_ids = probs.topk(5)
            top5_tokens = [tokenizer.decode([tid]) for tid in top5_ids.tolist()]
            target_prob = probs[target].item()
            target_token = tokenizer.decode([target])

            # Is this a digit token?
            is_digit_target = target in digit_token_ids

            # Check decoder residual contribution
            decoder_residuals = model.solver_state.get("decoder_residuals", {})
            has_residual = (bi, pos + 1) in decoder_residuals

            results.append({
                "batch_idx": bi,
                "eq_type": eq_type,
                "eq_name": EQUATION_NAMES.get(eq_type, f"eq{eq_type}"),
                "digit_rank": rank,
                "position": pos,
                "target_token": target_token,
                "target_prob": target_prob,
                "is_digit": is_digit_target,
                "loss": loss,
                "top5": list(zip(top5_tokens, top5_probs.tolist())),
                "has_residual": has_residual,
            })

    return results


def probe_decoder_ablation(model, batch):
    """Compare logits with and without decoder residuals."""
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=DEVICE == "cuda"):
        # Normal forward
        outputs_with = model(batch)
        logits_with = outputs_with.logits.float()

        # Get base hidden (before decoder) and decoder hidden (after decoder)
        base_hidden = model.solver_state.get("decoder_base_hidden")
        decoder_hidden = model.solver_state.get("decoder_hidden")

    if base_hidden is None:
        return None

    with torch.no_grad():
        # Logits without decoder
        logits_without = model.model.lm_head(base_hidden.float())

    labels = batch["labels"]
    program_mask = batch["program_mask"]
    B = labels.shape[0]
    results = []

    for bi in range(B):
        mask = program_mask[bi].bool()
        if not mask.any():
            continue
        positions = torch.where(mask)[0].tolist()
        eq_type = int(batch["equation_type"][bi].item())

        for rank, pos in enumerate(positions):
            if pos >= labels.shape[1] - 1:
                continue
            target = labels[bi, pos + 1].item()
            if target == -100:
                continue

            loss_with = F.cross_entropy(
                logits_with[bi, pos].unsqueeze(0),
                torch.tensor([target], device=DEVICE),
            ).item()
            loss_without = F.cross_entropy(
                logits_without[bi, pos].unsqueeze(0),
                torch.tensor([target], device=DEVICE),
            ).item()

            results.append({
                "eq_type": eq_type,
                "eq_name": EQUATION_NAMES.get(eq_type, f"eq{eq_type}"),
                "digit_rank": rank,
                "loss_with_decoder": loss_with,
                "loss_without_decoder": loss_without,
                "decoder_delta": loss_without - loss_with,  # positive = decoder helps
            })

    return results


def main():
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    model = load_model(tokenizer)
    digit_token_ids = [tokenizer.encode(str(d))[0] for d in range(10)]

    encoder = PhysicsDataEncoder(tokenizer)
    rng = __import__("random").Random(42)

    print("=" * 80)
    print("PHYSICS FOCUS LOSS DIAGNOSTIC")
    print("=" * 80)

    all_focus = []
    all_ablation = []

    for eq_type in sorted(TRAIN_TEMPLATES.keys()):
        examples = [encoder.build_sample(rng, eq_type=eq_type, training=False)
                     for _ in range(N_SAMPLES)]
        batch = collate_examples(examples)
        batch = {k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                 for k, v in batch.items()}

        focus = probe_focus_positions(model, batch, tokenizer, digit_token_ids)
        ablation = probe_decoder_ablation(model, batch)

        all_focus.extend(focus)
        if ablation:
            all_ablation.extend(ablation)

    # === Report 1: Per-position loss ===
    print("\n--- Focus loss by digit position ---")
    from collections import defaultdict
    by_rank = defaultdict(list)
    for r in all_focus:
        by_rank[r["digit_rank"]].append(r["loss"])
    for rank in sorted(by_rank):
        losses = by_rank[rank]
        print(f"  pos {rank}: mean={sum(losses)/len(losses):.4f}  "
              f"median={sorted(losses)[len(losses)//2]:.4f}  "
              f"n={len(losses)}  "
              f"pct>2.0={sum(1 for l in losses if l > 2.0)/len(losses)*100:.0f}%")

    # === Report 2: Per-equation loss ===
    print("\n--- Focus loss by equation ---")
    by_eq = defaultdict(list)
    for r in all_focus:
        by_eq[r["eq_name"]].append(r["loss"])
    for eq in sorted(by_eq, key=lambda e: -sum(by_eq[e]) / len(by_eq[e])):
        losses = by_eq[eq]
        print(f"  {eq:20s}: mean={sum(losses)/len(losses):.4f}  "
              f"n={len(losses)}")

    # === Report 3: Decoder ablation ===
    if all_ablation:
        print("\n--- Decoder ablation (positive delta = decoder helps) ---")
        by_rank_abl = defaultdict(list)
        for r in all_ablation:
            by_rank_abl[r["digit_rank"]].append(r)
        for rank in sorted(by_rank_abl):
            entries = by_rank_abl[rank]
            deltas = [e["decoder_delta"] for e in entries]
            helps = sum(1 for d in deltas if d > 0.1)
            hurts = sum(1 for d in deltas if d < -0.1)
            print(f"  pos {rank}: mean_delta={sum(deltas)/len(deltas):+.4f}  "
                  f"helps={helps}/{len(deltas)}  hurts={hurts}/{len(deltas)}")

        print("\n--- Decoder ablation by equation ---")
        by_eq_abl = defaultdict(list)
        for r in all_ablation:
            by_eq_abl[r["eq_name"]].append(r["decoder_delta"])
        for eq in sorted(by_eq_abl, key=lambda e: sum(by_eq_abl[e]) / len(by_eq_abl[e])):
            deltas = by_eq_abl[eq]
            print(f"  {eq:20s}: mean_delta={sum(deltas)/len(deltas):+.4f}  "
                  f"helps={sum(1 for d in deltas if d > 0.1)}/{len(deltas)}")

    # === Report 4: Worst predictions ===
    print("\n--- 20 highest-loss predictions ---")
    worst = sorted(all_focus, key=lambda r: -r["loss"])[:20]
    for r in worst:
        top3 = " ".join(f"{t}({p:.2f})" for t, p in r["top5"][:3])
        print(f"  {r['eq_name']:15s} pos{r['digit_rank']} "
              f"target='{r['target_token']}'({r['target_prob']:.4f}) "
              f"loss={r['loss']:.3f}  top3=[{top3}]  "
              f"{'DIGIT' if r['is_digit'] else 'non-digit'}")

    # === Report 5: digit vs non-digit ===
    digit_losses = [r["loss"] for r in all_focus if r["is_digit"]]
    non_digit_losses = [r["loss"] for r in all_focus if not r["is_digit"]]
    print(f"\n--- Digit vs non-digit targets ---")
    if digit_losses:
        print(f"  Digit targets:     mean={sum(digit_losses)/len(digit_losses):.4f}  n={len(digit_losses)}")
    if non_digit_losses:
        print(f"  Non-digit targets: mean={sum(non_digit_losses)/len(non_digit_losses):.4f}  n={len(non_digit_losses)}")


if __name__ == "__main__":
    main()

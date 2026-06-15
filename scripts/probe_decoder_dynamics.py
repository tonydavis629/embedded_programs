"""Probe decoder training dynamics: why dec_sup rises and focus loss plateaus.

Diagnoses:
1. Scale gradient conflict: main_loss pushes scale down, dec_res pushes up
2. Residual vs base model: does the decoder help or hurt CE at digit positions?
3. Focus loss breakdown: per-equation, per-digit-position
4. Full-vocab competition: what tokens beat the correct digit after injection?
5. Dec_sup decomposition: why does residual-only full-vocab CE diverge?
"""

import random
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embedded_programs.compiled_models.physics.physics import ALL_EQ_TYPES, EQ_NAMES
from embedded_programs.compiled_models.physics.gpt2_physics_program import OUT_WIDTH, number_to_digits
from embedded_programs.constants import DTYPE
from embedded_programs.data.physics import (
    PhysicsDataEncoder, collate_examples, move_batch,
)
from embedded_programs.models.physics.physics_model import PhysicsHybridGPT2LM
from embedded_programs.runtime import setup_environment, load_tokenizer

CKPT_PHASE3 = Path("/home/data/models/embedded_programs/physics/phase3_final.pt")
CKPT_PHASE2 = Path("/home/data/models/embedded_programs/physics/phase2_warmstart.pt")
NUM_EXAMPLES = 32  # per equation type
SEED = 7777


def get_digit_token_ids(tokenizer: GPT2TokenizerFast) -> list[int]:
    return [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]


def forward_with_and_without_decoder(
    model: PhysicsHybridGPT2LM,
    batch: dict[str, torch.Tensor],
    device: torch.device,
):
    """Run two forward passes: one with decoder, one without. Return both logits."""
    from types import SimpleNamespace

    # --- Pass WITH decoder (normal forward) ---
    with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=True):
        out_with = model(batch)
    logits_with = out_with.logits.detach().float()
    solver_state_with = dict(model.solver_state)

    # --- Pass WITHOUT decoder ---
    # Run transformer, skip decoder, apply lm_head
    model.solver_state = {}
    context = {
        "is_physics": batch.get("is_physics", torch.zeros(batch["input_ids"].shape[0], dtype=torch.bool)),
        "attention_mask": batch.get("attention_mask"),
    }
    if batch.get("input_positions") is not None:
        context.update({
            "program_mask": batch.get("program_mask", torch.zeros_like(batch["input_ids"])),
            "input_positions": batch["input_positions"],
            "input_abacus": batch["input_abacus"],
            "prediction_positions": batch["prediction_positions"],
            "equation_type": batch["equation_type"],
        })
    if batch.get("prediction_positions") is not None:
        model.solver_state["gt_prediction_positions"] = batch["prediction_positions"]
    model.encoder_wrapper.set_context(context, model.solver_state)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=True):
        transformer_out = model.model.transformer(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        )
        hidden_no_dec = transformer_out[0]
        logits_without = model.model.lm_head(hidden_no_dec).float()

    return logits_with, logits_without, solver_state_with


def compute_scale_gradient(
    model: PhysicsHybridGPT2LM,
    batch: dict[str, torch.Tensor],
    digit_token_ids: list[int],
):
    """Compute gradient of main_loss and dec_res_loss w.r.t. scale separately."""
    model.train()
    model.solver_decoder.scale.grad = None

    # Forward
    with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=True):
        out = model(batch)
        main_loss = out.loss

    # Gradient from main_loss on scale
    main_grad = torch.autograd.grad(
        main_loss, model.solver_decoder.scale, retain_graph=True, allow_unused=True
    )[0]

    # Gradient from dec_res_loss on scale
    eligible = batch.get("solver_eligible")
    with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=True):
        dec_res = model.decoder_residual_loss(digit_token_ids, eligible_mask=eligible)
    if dec_res.requires_grad:
        decres_grad = torch.autograd.grad(
            dec_res, model.solver_decoder.scale, retain_graph=True, allow_unused=True
        )[0]
    else:
        decres_grad = None

    # Gradient from dec_sup_loss on scale
    with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=True):
        dec_sup = model.decoder_supervision_loss(digit_token_ids, eligible_mask=eligible)
    if dec_sup.requires_grad:
        decsup_grad = torch.autograd.grad(
            dec_sup, model.solver_decoder.scale, allow_unused=True
        )[0]
    else:
        decsup_grad = None

    model.eval()
    return {
        "main_loss": main_loss.item(),
        "dec_res_loss": dec_res.item(),
        "dec_sup_loss": dec_sup.item(),
        "main_grad_on_scale": main_grad.item() if main_grad is not None else 0.0,
        "decres_grad_on_scale": decres_grad.item() if decres_grad is not None else 0.0,
        "decsup_grad_on_scale": decsup_grad.item() if decsup_grad is not None else 0.0,
    }


def analyze_digit_positions(
    logits_with: torch.Tensor,
    logits_without: torch.Tensor,
    solver_state: dict,
    batch: dict[str, torch.Tensor],
    digit_token_ids: list[int],
    lm_head_w: torch.Tensor,
    examples: list[dict],
) -> list[dict]:
    """Per-position analysis of decoder's effect on logits."""
    records = []
    solver_digits = solver_state.get("solver_digits", {})
    residual_map = solver_state.get("decoder_residuals", {})
    base_hidden = solver_state.get("decoder_base_hidden")
    pred_positions = solver_state.get(
        "gt_prediction_positions", solver_state.get("prediction_positions"))

    if pred_positions is None or not solver_digits:
        return records

    digit_ids = torch.tensor(digit_token_ids, device=logits_with.device)

    for bi, digits in solver_digits.items():
        eq_type = int(batch["equation_type"][bi].item()) if "equation_type" in batch else -1
        out_val = int(batch["output_val"][bi].item()) if "output_val" in batch else -1
        expected_digits = number_to_digits(out_val, OUT_WIDTH) if out_val >= 0 else digits

        for di, digit in enumerate(digits):
            if di >= OUT_WIDTH:
                break
            pos = int(pred_positions[bi, di].item())
            if pos < 0 or pos >= logits_with.shape[1]:
                continue

            key = (bi, pos)
            target_tid = digit_token_ids[digit]

            # Logits at this position
            logits_w = logits_with[bi, pos]   # with decoder
            logits_wo = logits_without[bi, pos]  # without decoder

            # Digit-only logits
            digit_logits_w = logits_w[digit_ids]
            digit_logits_wo = logits_wo[digit_ids]

            # Rankings in full vocab
            rank_with = int((logits_w > logits_w[target_tid]).sum().item())
            rank_without = int((logits_wo > logits_wo[target_tid]).sum().item())

            # Top-1 predictions
            top1_with = int(logits_w.argmax().item())
            top1_without = int(logits_wo.argmax().item())

            # Among digits only
            digit_rank_w = int((digit_logits_w > digit_logits_w[digit]).sum().item())
            digit_rank_wo = int((digit_logits_wo > digit_logits_wo[digit]).sum().item())
            digit_pred_w = int(digit_logits_w.argmax().item())
            digit_pred_wo = int(digit_logits_wo.argmax().item())

            # Logit shift at correct digit
            logit_shift = (logits_w[target_tid] - logits_wo[target_tid]).item()

            # CE at this single position (with and without decoder)
            ce_with = F.cross_entropy(logits_w.unsqueeze(0), torch.tensor([target_tid], device=logits_w.device)).item()
            ce_without = F.cross_entropy(logits_wo.unsqueeze(0), torch.tensor([target_tid], device=logits_wo.device)).item()

            # Residual analysis
            res_norm = 0.0
            base_norm = 0.0
            if key in residual_map:
                res = residual_map[key].float()
                res_norm = res.norm().item()
                # Project residual onto full vocab to see what tokens it promotes
                res_logits = (res @ lm_head_w.T)
                res_rank_digit = int((res_logits > res_logits[target_tid]).sum().item())
                res_top5_ids = res_logits.topk(5).indices.tolist()
            else:
                res_rank_digit = -1
                res_top5_ids = []

            if base_hidden is not None and pos < base_hidden.shape[1]:
                base_norm = base_hidden[bi, pos].float().norm().item()

            # What tokens beat the correct digit (with decoder)?
            beating_mask = logits_w > logits_w[target_tid]
            if beating_mask.any():
                beating_ids = beating_mask.nonzero(as_tuple=True)[0][:10].tolist()
            else:
                beating_ids = []

            records.append({
                "eq_type": eq_type,
                "digit_pos": di,
                "target_digit": digit,
                "expected_digit": expected_digits[di] if di < len(expected_digits) else -1,
                "solver_correct": digit == (expected_digits[di] if di < len(expected_digits) else -1),
                # Full-vocab rankings
                "rank_with": rank_with,
                "rank_without": rank_without,
                "rank_improved": rank_with < rank_without,
                "rank_worsened": rank_with > rank_without,
                # Digit-only rankings
                "digit_rank_w": digit_rank_w,
                "digit_rank_wo": digit_rank_wo,
                "digit_pred_w": digit_pred_w,
                "digit_pred_wo": digit_pred_wo,
                "digit_correct_w": digit_pred_w == digit,
                "digit_correct_wo": digit_pred_wo == digit,
                # Logit shift
                "logit_shift": logit_shift,
                "ce_with": ce_with,
                "ce_without": ce_without,
                "ce_delta": ce_with - ce_without,  # negative = decoder helps
                # Residual
                "res_norm": res_norm,
                "base_norm": base_norm,
                "res_rank_digit": res_rank_digit,  # rank of target in residual-only logits
                "res_top5_ids": res_top5_ids,
                # Competition
                "top1_with": top1_with,
                "top1_without": top1_without,
                "beating_ids": beating_ids,
            })

    return records


def main():
    setup_environment()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    digit_token_ids = get_digit_token_ids(tokenizer)

    ckpt = CKPT_PHASE3 if CKPT_PHASE3.exists() else CKPT_PHASE2
    print(f"Loading checkpoint: {ckpt}")
    model = PhysicsHybridGPT2LM()
    model.load_checkpoint(ckpt)
    model.to(device)
    model.eval()

    scale_val = model.solver_decoder.scale.item()
    print(f"Decoder scale: {scale_val:.4f}")

    lm_head_w = model.model.lm_head.weight.detach().float()  # (vocab, D)
    encoder = PhysicsDataEncoder(tokenizer)
    rng = random.Random(SEED)

    # -----------------------------------------------------------------------
    # 1. Scale gradient decomposition
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("  SCALE GRADIENT DECOMPOSITION")
    print("=" * 80)

    grad_accum = defaultdict(list)
    for eq in ALL_EQ_TYPES[:6]:  # simple equations for quick probe
        examples = [encoder.build_sample(rng, eq_type=eq, training=True) for _ in range(8)]
        batch = collate_examples(examples)
        batch = move_batch(batch, device)
        grads = compute_scale_gradient(model, batch, digit_token_ids)
        for k, v in grads.items():
            grad_accum[k].append(v)

    print(f"\n{'Metric':<25} {'Mean':>12} {'Std':>12}")
    print("-" * 49)
    for k in ["main_loss", "dec_res_loss", "dec_sup_loss",
              "main_grad_on_scale", "decres_grad_on_scale", "decsup_grad_on_scale"]:
        vals = grad_accum[k]
        mean = sum(vals) / len(vals)
        std = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5
        print(f"{k:<25} {mean:>12.6f} {std:>12.6f}")

    main_g = sum(grad_accum["main_grad_on_scale"]) / len(grad_accum["main_grad_on_scale"])
    decres_g = sum(grad_accum["decres_grad_on_scale"]) / len(grad_accum["decres_grad_on_scale"])
    print(f"\n  Net gradient direction on scale: main={main_g:+.6f} + dec_res={decres_g:+.6f} = {main_g + decres_g:+.6f}")
    if main_g < 0 and decres_g < 0:
        print("  ** BOTH losses push scale DOWN — decoder residual hurts everywhere")
    elif main_g < 0 and decres_g > 0:
        print(f"  ** main_loss pushes scale DOWN (|{main_g:.6f}|), dec_res pushes UP (|{decres_g:.6f}|)")
        if abs(main_g) > abs(decres_g):
            print("  ** main_loss DOMINATES → scale shrinks. This is the core problem.")
    elif main_g > 0:
        print("  ** main_loss pushes scale UP — decoder is helping CE")

    # -----------------------------------------------------------------------
    # 2 & 3. Per-position analysis: decoder helps or hurts?
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("  DECODER EFFECT ON DIGIT POSITIONS")
    print("=" * 80)

    all_records = []
    for eq in ALL_EQ_TYPES:
        examples = [encoder.build_sample(rng, eq_type=eq, training=False) for _ in range(NUM_EXAMPLES)]
        batch = collate_examples(examples)
        batch = move_batch(batch, device)
        with torch.no_grad():
            logits_w, logits_wo, ss = forward_with_and_without_decoder(model, batch, device)
            records = analyze_digit_positions(
                logits_w, logits_wo, ss, batch, digit_token_ids, lm_head_w, examples)
            all_records.extend(records)
        torch.cuda.empty_cache()

    if not all_records:
        print("No records!")
        return

    def avg(lst, key):
        vals = [r[key] for r in lst if key in r and isinstance(r[key], (int, float))]
        return sum(vals) / max(len(vals), 1)

    def pct(lst, key):
        vals = [r[key] for r in lst if key in r]
        return sum(vals) / max(len(vals), 1) * 100

    N = len(all_records)
    helped = [r for r in all_records if r["ce_delta"] < -0.01]
    hurt = [r for r in all_records if r["ce_delta"] > 0.01]
    neutral = [r for r in all_records if abs(r["ce_delta"]) <= 0.01]

    print(f"\nN={N} digit positions analyzed")
    print(f"  Decoder HELPS CE:   {len(helped):>5} ({100*len(helped)/N:.1f}%)")
    print(f"  Decoder HURTS CE:   {len(hurt):>5} ({100*len(hurt)/N:.1f}%)")
    print(f"  Neutral:            {len(neutral):>5} ({100*len(neutral)/N:.1f}%)")
    print(f"  Mean CE delta:      {avg(all_records, 'ce_delta'):+.4f} (negative=good)")
    print(f"  Mean logit shift:   {avg(all_records, 'logit_shift'):+.4f}")
    print(f"  Mean |residual|:    {avg(all_records, 'res_norm'):.4f}")
    print(f"  Mean |base_hidden|: {avg(all_records, 'base_norm'):.4f}")
    print(f"  Ratio |res|/|base|: {avg(all_records, 'res_norm') / max(avg(all_records, 'base_norm'), 1e-8):.6f}")

    # Digit-only accuracy with and without decoder
    digit_acc_w = pct(all_records, "digit_correct_w")
    digit_acc_wo = pct(all_records, "digit_correct_wo")
    print(f"\n  Digit accuracy (among 0-9):")
    print(f"    With decoder:    {digit_acc_w:.1f}%")
    print(f"    Without decoder: {digit_acc_wo:.1f}%")

    # Full-vocab rank
    print(f"\n  Full-vocab rank of correct digit (lower=better):")
    print(f"    With decoder:    {avg(all_records, 'rank_with'):.1f}")
    print(f"    Without decoder: {avg(all_records, 'rank_without'):.1f}")
    print(f"    Improved: {pct(all_records, 'rank_improved'):.1f}%  Worsened: {pct(all_records, 'rank_worsened'):.1f}%")

    # Residual-only rank (how well residual alone predicts correct digit in full vocab)
    res_ranked = [r for r in all_records if r["res_rank_digit"] >= 0]
    if res_ranked:
        print(f"\n  Residual-only full-vocab rank: {avg(res_ranked, 'res_rank_digit'):.1f}")
        print(f"  (This is dec_sup's problem: residual must beat ~50k tokens alone)")

    # -----------------------------------------------------------------------
    # 4. What tokens beat the correct digit?
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("  TOP COMPETITORS AT DIGIT POSITIONS (with decoder)")
    print("=" * 80)

    # Collect most frequent beating tokens
    beat_counts = defaultdict(int)
    for r in all_records:
        for tid in r.get("beating_ids", []):
            beat_counts[tid] += 1
    top_beaters = sorted(beat_counts.items(), key=lambda x: -x[1])[:20]
    print(f"\n{'Token':<20} {'TokenID':>8} {'Count':>8} {'IsDigit':>8}")
    print("-" * 44)
    digit_set = set(digit_token_ids)
    for tid, count in top_beaters:
        tok_str = repr(tokenizer.decode([tid]))
        is_digit = "YES" if tid in digit_set else ""
        print(f"{tok_str:<20} {tid:>8} {count:>8} {is_digit:>8}")

    # -----------------------------------------------------------------------
    # 5. Focus loss breakdown by equation type
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("  FOCUS LOSS (CE AT PROGRAM POSITIONS) BY EQUATION TYPE")
    print("=" * 80)

    print(f"\n{'Equation':<25} {'N':>5} {'CE_w':>8} {'CE_wo':>8} {'ΔCE':>8} "
          f"{'dig_acc_w':>10} {'dig_acc_wo':>11} {'rank_w':>7} {'rank_wo':>8}")
    print("-" * 105)
    for eq in ALL_EQ_TYPES:
        eq_recs = [r for r in all_records if r["eq_type"] == eq]
        if not eq_recs:
            continue
        name = EQ_NAMES.get(eq, f"eq_{eq}")
        print(f"{name:<25} {len(eq_recs):>5} "
              f"{avg(eq_recs, 'ce_with'):>8.3f} {avg(eq_recs, 'ce_without'):>8.3f} "
              f"{avg(eq_recs, 'ce_delta'):>+8.3f} "
              f"{pct(eq_recs, 'digit_correct_w'):>9.1f}% {pct(eq_recs, 'digit_correct_wo'):>10.1f}% "
              f"{avg(eq_recs, 'rank_with'):>7.0f} {avg(eq_recs, 'rank_without'):>8.0f}")

    # -----------------------------------------------------------------------
    # 6. Per digit position breakdown
    # -----------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("  PER DIGIT POSITION")
    print("=" * 80)
    print(f"\n{'Pos':<5} {'N':>5} {'CE_w':>8} {'CE_wo':>8} {'ΔCE':>8} "
          f"{'dig_acc_w':>10} {'dig_acc_wo':>11} {'|res|':>8} {'res_rank':>9}")
    print("-" * 80)
    for pos in range(OUT_WIDTH):
        pos_recs = [r for r in all_records if r["digit_pos"] == pos]
        if not pos_recs:
            continue
        pos_res = [r for r in pos_recs if r["res_rank_digit"] >= 0]
        print(f"{pos:<5} {len(pos_recs):>5} "
              f"{avg(pos_recs, 'ce_with'):>8.3f} {avg(pos_recs, 'ce_without'):>8.3f} "
              f"{avg(pos_recs, 'ce_delta'):>+8.3f} "
              f"{pct(pos_recs, 'digit_correct_w'):>9.1f}% {pct(pos_recs, 'digit_correct_wo'):>10.1f}% "
              f"{avg(pos_recs, 'res_norm'):>8.4f} "
              f"{avg(pos_res, 'res_rank_digit'):>9.1f}")

    # -----------------------------------------------------------------------
    # 7. Solver correctness check
    # -----------------------------------------------------------------------
    solver_correct = [r for r in all_records if r.get("solver_correct", True)]
    solver_wrong = [r for r in all_records if not r.get("solver_correct", True)]
    if solver_wrong:
        print(f"\n  WARNING: {len(solver_wrong)}/{N} positions have solver producing wrong digit!")
        for eq in ALL_EQ_TYPES:
            eq_wrong = [r for r in solver_wrong if r["eq_type"] == eq]
            if eq_wrong:
                print(f"    {EQ_NAMES.get(eq, f'eq_{eq}')}: {len(eq_wrong)} wrong")

    print("\nDone.")


if __name__ == "__main__":
    main()

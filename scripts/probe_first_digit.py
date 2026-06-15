"""Probe first-digit decoder problem.

Investigates why the physics SolverDecoder achieves 100% teacher-forced digit
accuracy but only ~25% autoregressive exact match. Previous probing revealed
that prediction_positions[0] (a space/punctuation token) has fundamentally
different hidden-state geometry than digit tokens at positions 1-5, and the
decoder hurts CE at position 0 while helping at positions 1-5.

Analyses:
A. Token identity at each prediction position
B. Hidden state geometry (norms, cosine similarity) at position 0 vs 1-5
C. Residual analysis per position (norm, cosine with target lm_head row, digit margin)
D. Base model top predictions at position 0
E. Logit decomposition: base_logits + residual_logits at digit token IDs
F. Autoregressive cascade: position-0 errors → subsequent digit/exact-match failures
G. Per-equation breakdown of position-0 accuracy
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
    EVAL_BATCH_SIZE,
    PhysicsDataEncoder, collate_examples, move_batch,
    build_generation_batch,
)
from embedded_programs.models.physics.physics_model import PhysicsHybridGPT2LM
from embedded_programs.runtime import setup_environment, load_tokenizer

CKPT_PHASE3 = Path("/home/data/models/embedded_programs/physics/phase3_final.pt")
CKPT_PHASE2 = Path("/home/data/models/embedded_programs/physics/phase2_warmstart.pt")
NUM_EXAMPLES = 32  # per equation type
SEED = 4242


def get_digit_token_ids(tokenizer: GPT2TokenizerFast) -> list[int]:
    return [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]


# ---------------------------------------------------------------------------
# A-E: Teacher-forced analyses
# ---------------------------------------------------------------------------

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


def analyze_positions(
    model: PhysicsHybridGPT2LM,
    batch: dict[str, torch.Tensor],
    logits_with: torch.Tensor,
    logits_without: torch.Tensor,
    solver_state: dict,
    tokenizer: GPT2TokenizerFast,
    digit_token_ids: list[int],
    lm_head_w: torch.Tensor,
) -> list[dict]:
    """Sections A-E in one pass: token identity, hidden geometry, residual analysis,
    base model predictions, logit decomposition."""
    records = []
    solver_digits = solver_state.get("solver_digits", {})
    residual_map = solver_state.get("decoder_residuals", {})
    base_hidden = solver_state.get("decoder_base_hidden")
    pred_positions = solver_state.get(
        "gt_prediction_positions", solver_state.get("prediction_positions"))

    if pred_positions is None or not solver_digits:
        return records

    digit_ids = torch.tensor(digit_token_ids, device=logits_with.device)
    ln_f = model.model.transformer.ln_f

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

            # --- A: Token identity ---
            token_id_at_pos = int(batch["input_ids"][bi, pos].item())
            token_str = tokenizer.decode([token_id_at_pos])
            is_digit_token = token_id_at_pos in set(digit_token_ids)

            # --- B: Hidden state geometry ---
            h_norm = 0.0
            h_vec = None
            if base_hidden is not None and pos < base_hidden.shape[1]:
                h_vec = base_hidden[bi, pos].float()
                h_norm = h_vec.norm().item()

            # Cosine similarity between position 0's hidden and digit-position hiddens
            # (computed in aggregation step)

            # --- C: Residual analysis ---
            res_norm = 0.0
            cos_target_w = 0.0
            digit_margin = 0.0
            res_logits_at_digits = None
            if key in residual_map:
                res = residual_map[key].float()
                res_norm = res.norm().item()
                # Cosine with correct digit's lm_head row
                target_w = lm_head_w[target_tid]
                cos_target_w = F.cosine_similarity(
                    res.unsqueeze(0), target_w.unsqueeze(0)
                ).item()
                # Residual-projected logits at digit IDs
                res_logits_full = res @ lm_head_w.T
                res_logits_at_digits = res_logits_full[digit_ids].cpu().tolist()
            else:
                res_logits_at_digits = [0.0] * 10

            # --- Logits ---
            logits_w = logits_with[bi, pos]
            logits_wo = logits_without[bi, pos]

            # Digit margin: logit[target] - max(logit[wrong digits])
            digit_logits_w = logits_w[digit_ids]
            wrong_mask = torch.ones(10, dtype=torch.bool, device=logits_w.device)
            wrong_mask[digit] = False
            max_wrong = digit_logits_w[wrong_mask].max().item()
            digit_margin = (digit_logits_w[digit].item() - max_wrong)

            digit_logits_wo = logits_wo[digit_ids]
            max_wrong_wo = digit_logits_wo[wrong_mask].max().item()
            digit_margin_wo = (digit_logits_wo[digit].item() - max_wrong_wo)

            # CE
            ce_with = F.cross_entropy(
                logits_w.unsqueeze(0),
                torch.tensor([target_tid], device=logits_w.device)
            ).item()
            ce_without = F.cross_entropy(
                logits_wo.unsqueeze(0),
                torch.tensor([target_tid], device=logits_wo.device)
            ).item()

            # Digit-only accuracy
            digit_pred_w = int(digit_logits_w.argmax().item())
            digit_pred_wo = int(digit_logits_wo.argmax().item())

            # --- D: Base model top predictions (stored for position 0 deep-dive) ---
            top10_wo = logits_wo.topk(10)
            top10_ids = top10_wo.indices.tolist()
            top10_vals = top10_wo.values.tolist()

            # Entropy of base model softmax
            probs_wo = F.softmax(logits_wo, dim=0)
            entropy_wo = -(probs_wo * (probs_wo + 1e-10).log()).sum().item()
            frac_digit_prob_wo = probs_wo[digit_ids].sum().item()

            # --- E: Logit decomposition ---
            base_logits_at_digits = logits_wo[digit_ids].cpu().tolist()
            combined_logits_at_digits = logits_w[digit_ids].cpu().tolist()
            # residual_logits = combined - base (at digit token IDs)
            residual_effect_at_digits = [c - b for c, b in zip(combined_logits_at_digits, base_logits_at_digits)]

            # Is residual pointing at correct digit but overwhelmed by base?
            res_correct = (res_logits_at_digits[digit] == max(res_logits_at_digits)) if res_logits_at_digits else False
            base_correct = (digit_pred_wo == digit)
            combined_correct = (digit_pred_w == digit)

            records.append({
                "eq_type": eq_type,
                "digit_pos": di,
                "target_digit": digit,
                # A: Token identity
                "token_id_at_pos": token_id_at_pos,
                "token_str": token_str,
                "is_digit_token": is_digit_token,
                # B: Hidden geometry
                "h_norm": h_norm,
                # C: Residual
                "res_norm": res_norm,
                "cos_target_w": cos_target_w,
                "digit_margin": digit_margin,
                "digit_margin_wo": digit_margin_wo,
                # D: Base predictions
                "top10_ids": top10_ids,
                "top10_vals": top10_vals,
                "entropy_wo": entropy_wo,
                "frac_digit_prob_wo": frac_digit_prob_wo,
                # E: Logit decomposition
                "base_logits_at_digits": base_logits_at_digits,
                "combined_logits_at_digits": combined_logits_at_digits,
                "residual_effect_at_digits": residual_effect_at_digits,
                "res_logits_at_digits": res_logits_at_digits,
                "res_correct": res_correct,
                "base_correct": base_correct,
                "combined_correct": combined_correct,
                # CE
                "ce_with": ce_with,
                "ce_without": ce_without,
                "ce_delta": ce_with - ce_without,
                "digit_pred_w": digit_pred_w,
                "digit_pred_wo": digit_pred_wo,
            })

    return records


# ---------------------------------------------------------------------------
# F: Autoregressive cascade analysis
# ---------------------------------------------------------------------------

@torch.no_grad()
def analyze_autoregressive(
    model: PhysicsHybridGPT2LM,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    examples: list[dict],
    digit_token_ids: list[int],
) -> list[dict]:
    """Run autoregressive generation and track per-position accuracy + cascade."""
    digit_ids = torch.tensor(digit_token_ids, device=device)

    num_result_tokens = examples[0]["num_result_tokens"]
    first_result_pos = next(p for p in examples[0]["result_positions"] if p >= 0)

    sequences = [e["input_ids"][:first_result_pos] for e in examples]
    generated: list[list[int]] = [[] for _ in examples]

    for step in range(num_result_tokens):
        gen_batch = build_generation_batch(tokenizer, examples, sequences)
        gen_batch = move_batch(gen_batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=True):
            out = model(gen_batch)

        logits = out.logits.detach().float().cpu()
        lengths = gen_batch["attention_mask"].sum(dim=1).cpu().tolist()
        for ri, cl in enumerate(lengths):
            nt = int(torch.argmax(logits[ri, cl - 1]).item())
            sequences[ri].append(nt)
            generated[ri].append(nt)

    # Decode predictions
    records = []
    for ri, ex in enumerate(examples):
        pred_text = tokenizer.decode(generated[ri])
        pred_d = [int(c) for c in pred_text if c.isdigit()]
        expected = [d for d in ex["output_digits"] if d >= 0]
        if len(pred_d) >= len(expected):
            pred_d = pred_d[:len(expected)]
        else:
            pred_d = pred_d + [-1] * (len(expected) - len(pred_d))

        # Per-position correctness
        pos_correct = []
        for di in range(min(len(expected), OUT_WIDTH)):
            pos_correct.append(di < len(pred_d) and pred_d[di] == expected[di])

        exact_match = all(pos_correct)
        pos0_correct = pos_correct[0] if pos_correct else False

        records.append({
            "eq_type": int(ex.get("equation_type", -1)),
            "expected": expected,
            "predicted": pred_d,
            "pos_correct": pos_correct,
            "exact_match": exact_match,
            "pos0_correct": pos0_correct,
            "num_correct": sum(pos_correct),
        })

    return records


# ---------------------------------------------------------------------------
# Output tables
# ---------------------------------------------------------------------------

def avg(lst, key):
    vals = [r[key] for r in lst if key in r and isinstance(r[key], (int, float, bool))]
    return sum(vals) / max(len(vals), 1)


def pct(lst, key):
    vals = [r[key] for r in lst if key in r]
    return sum(bool(v) for v in vals) / max(len(vals), 1) * 100


def print_tables(tf_records, ar_records, tokenizer, digit_token_ids):
    digit_set = set(digit_token_ids)

    # ===================================================================
    # TABLE 1: Per-position summary
    # ===================================================================
    print("\n" + "=" * 100)
    print("  TABLE 1: PER-POSITION SUMMARY (Teacher-Forced)")
    print("=" * 100)
    print(f"\n{'Pos':<5} {'N':>5} {'TokenType':>10} {'BaseAcc':>8} {'DecAcc':>8} "
          f"{'ΔCE':>8} {'|res|':>8} {'cos(r,w)':>9} {'DigMarg':>8} {'DigMarg0':>9} {'Entropy':>8}")
    print("-" * 98)
    for pos in range(OUT_WIDTH):
        pos_recs = [r for r in tf_records if r["digit_pos"] == pos]
        if not pos_recs:
            continue
        # Token type: fraction that are digit tokens
        n_digit = sum(1 for r in pos_recs if r["is_digit_token"])
        n_total = len(pos_recs)
        if n_digit == n_total:
            ttype = "digit"
        elif n_digit == 0:
            ttype = "non-digit"
        else:
            ttype = f"mixed({n_digit}/{n_total})"

        base_acc = pct(pos_recs, "base_correct")
        dec_acc = pct(pos_recs, "combined_correct")
        print(f"{pos:<5} {n_total:>5} {ttype:>10} {base_acc:>7.1f}% {dec_acc:>7.1f}% "
              f"{avg(pos_recs, 'ce_delta'):>+8.3f} "
              f"{avg(pos_recs, 'res_norm'):>8.3f} "
              f"{avg(pos_recs, 'cos_target_w'):>9.4f} "
              f"{avg(pos_recs, 'digit_margin'):>8.2f} "
              f"{avg(pos_recs, 'digit_margin_wo'):>9.2f} "
              f"{avg(pos_recs, 'entropy_wo'):>8.2f}")

    # ===================================================================
    # TABLE 1b: Hidden state geometry comparison
    # ===================================================================
    print("\n" + "=" * 100)
    print("  TABLE 1b: HIDDEN STATE GEOMETRY (post-ln_f, before decoder)")
    print("=" * 100)
    pos0_recs = [r for r in tf_records if r["digit_pos"] == 0]
    pos15_recs = [r for r in tf_records if r["digit_pos"] >= 1]
    print(f"\n  Position 0 (N={len(pos0_recs)}):")
    print(f"    Mean |hidden|:       {avg(pos0_recs, 'h_norm'):.4f}")
    print(f"    Mean entropy (base): {avg(pos0_recs, 'entropy_wo'):.4f}")
    print(f"    Frac digit prob:     {avg(pos0_recs, 'frac_digit_prob_wo'):.4f}")
    print(f"\n  Positions 1-5 (N={len(pos15_recs)}):")
    print(f"    Mean |hidden|:       {avg(pos15_recs, 'h_norm'):.4f}")
    print(f"    Mean entropy (base): {avg(pos15_recs, 'entropy_wo'):.4f}")
    print(f"    Frac digit prob:     {avg(pos15_recs, 'frac_digit_prob_wo'):.4f}")

    # ===================================================================
    # TABLE 2: Position 0 deep-dive
    # ===================================================================
    print("\n" + "=" * 100)
    print("  TABLE 2: POSITION 0 DEEP-DIVE")
    print("=" * 100)

    # Token identity distribution at position 0
    token_counts = defaultdict(int)
    for r in pos0_recs:
        token_counts[r["token_str"]] += 1
    print("\n  Token identity at position 0:")
    for tok, count in sorted(token_counts.items(), key=lambda x: -x[1])[:10]:
        print(f"    {repr(tok):<20} {count:>5} ({100*count/len(pos0_recs):.1f}%)")

    # Top-10 base predictions aggregated
    print("\n  Base model top-10 predictions at position 0 (aggregated):")
    top_counts = defaultdict(int)
    for r in pos0_recs:
        for tid in r["top10_ids"][:5]:
            top_counts[tid] += 1
    top_sorted = sorted(top_counts.items(), key=lambda x: -x[1])[:15]
    print(f"    {'Token':<20} {'ID':>8} {'Count':>8} {'IsDigit':>8}")
    print("    " + "-" * 48)
    for tid, count in top_sorted:
        tok_str = repr(tokenizer.decode([tid]))
        is_d = "YES" if tid in digit_set else ""
        print(f"    {tok_str:<20} {tid:>8} {count:>8} {is_d:>8}")

    # Logit decomposition for digits at position 0
    print("\n  Logit decomposition at position 0 (mean across examples):")
    print(f"    {'Digit':>6} {'Base':>10} {'Combined':>10} {'ResEffect':>10} {'ResOnly':>10}")
    print("    " + "-" * 48)
    for d in range(10):
        base_vals = [r["base_logits_at_digits"][d] for r in pos0_recs]
        comb_vals = [r["combined_logits_at_digits"][d] for r in pos0_recs]
        reff_vals = [r["residual_effect_at_digits"][d] for r in pos0_recs]
        ronly_vals = [r["res_logits_at_digits"][d] for r in pos0_recs]
        print(f"    {d:>6} {sum(base_vals)/len(base_vals):>10.3f} "
              f"{sum(comb_vals)/len(comb_vals):>10.3f} "
              f"{sum(reff_vals)/len(reff_vals):>10.3f} "
              f"{sum(ronly_vals)/len(ronly_vals):>10.3f}")

    # Fraction where residual correct but base overwhelms
    res_correct_but_wrong = [r for r in pos0_recs if r["res_correct"] and not r["combined_correct"]]
    res_correct_and_right = [r for r in pos0_recs if r["res_correct"] and r["combined_correct"]]
    res_wrong = [r for r in pos0_recs if not r["res_correct"]]
    print(f"\n  Position 0 residual diagnosis:")
    print(f"    Residual points at correct digit:  {len(res_correct_and_right) + len(res_correct_but_wrong)}/{len(pos0_recs)} "
          f"({100*(len(res_correct_and_right)+len(res_correct_but_wrong))/max(len(pos0_recs),1):.1f}%)")
    print(f"    ...but base overwhelms (wrong):    {len(res_correct_but_wrong)}/{len(pos0_recs)} "
          f"({100*len(res_correct_but_wrong)/max(len(pos0_recs),1):.1f}%)")
    print(f"    Residual itself misdirected:       {len(res_wrong)}/{len(pos0_recs)} "
          f"({100*len(res_wrong)/max(len(pos0_recs),1):.1f}%)")

    # ===================================================================
    # TABLE 3: Autoregressive cascade
    # ===================================================================
    print("\n" + "=" * 100)
    print("  TABLE 3: AUTOREGRESSIVE CASCADE")
    print("=" * 100)

    if ar_records:
        total = len(ar_records)
        p0_right = [r for r in ar_records if r["pos0_correct"]]
        p0_wrong = [r for r in ar_records if not r["pos0_correct"]]

        print(f"\n  Total examples: {total}")
        print(f"  Position 0 correct: {len(p0_right)} ({100*len(p0_right)/total:.1f}%)")
        print(f"  Position 0 wrong:   {len(p0_wrong)} ({100*len(p0_wrong)/total:.1f}%)")

        em_given_p0_right = sum(1 for r in p0_right if r["exact_match"]) / max(len(p0_right), 1) * 100
        em_given_p0_wrong = sum(1 for r in p0_wrong if r["exact_match"]) / max(len(p0_wrong), 1) * 100
        em_overall = sum(1 for r in ar_records if r["exact_match"]) / total * 100

        print(f"\n  Exact match overall:              {em_overall:.1f}%")
        print(f"  Exact match | position 0 correct: {em_given_p0_right:.1f}%")
        print(f"  Exact match | position 0 wrong:   {em_given_p0_wrong:.1f}%")

        # Per-position accuracy conditioned on pos 0
        print(f"\n  Per-position accuracy conditioned on position 0:")
        print(f"    {'Pos':<5} {'All':>8} {'P0=✓':>8} {'P0=✗':>8}")
        print("    " + "-" * 32)
        for di in range(OUT_WIDTH):
            all_at_di = [r for r in ar_records if di < len(r["pos_correct"])]
            right_at_di = [r for r in p0_right if di < len(r["pos_correct"])]
            wrong_at_di = [r for r in p0_wrong if di < len(r["pos_correct"])]
            acc_all = sum(r["pos_correct"][di] for r in all_at_di) / max(len(all_at_di), 1) * 100
            acc_r = sum(r["pos_correct"][di] for r in right_at_di) / max(len(right_at_di), 1) * 100
            acc_w = sum(r["pos_correct"][di] for r in wrong_at_di) / max(len(wrong_at_di), 1) * 100
            print(f"    {di:<5} {acc_all:>7.1f}% {acc_r:>7.1f}% {acc_w:>7.1f}%")

        # Mean correct digits
        mean_nc_right = sum(r["num_correct"] for r in p0_right) / max(len(p0_right), 1)
        mean_nc_wrong = sum(r["num_correct"] for r in p0_wrong) / max(len(p0_wrong), 1)
        print(f"\n  Mean correct digits | P0=✓: {mean_nc_right:.2f}")
        print(f"  Mean correct digits | P0=✗: {mean_nc_wrong:.2f}")

    # ===================================================================
    # TABLE 4: Per-equation breakdown
    # ===================================================================
    print("\n" + "=" * 100)
    print("  TABLE 4: PER-EQUATION BREAKDOWN")
    print("=" * 100)

    print(f"\n{'Equation':<25} {'N_tf':>5} {'P0_BaseAcc':>11} {'P0_DecAcc':>10} "
          f"{'P0_ΔCE':>8} {'N_ar':>5} {'AR_EM':>7} {'AR_P0Acc':>9}")
    print("-" * 90)
    for eq in ALL_EQ_TYPES:
        eq_tf = [r for r in tf_records if r["eq_type"] == eq and r["digit_pos"] == 0]
        eq_ar = [r for r in ar_records if r["eq_type"] == eq]
        if not eq_tf and not eq_ar:
            continue
        name = EQ_NAMES.get(eq, f"eq_{eq}")
        p0_base = pct(eq_tf, "base_correct") if eq_tf else 0
        p0_dec = pct(eq_tf, "combined_correct") if eq_tf else 0
        p0_dce = avg(eq_tf, "ce_delta") if eq_tf else 0
        ar_em = sum(1 for r in eq_ar if r["exact_match"]) / max(len(eq_ar), 1) * 100 if eq_ar else 0
        ar_p0 = sum(1 for r in eq_ar if r["pos0_correct"]) / max(len(eq_ar), 1) * 100 if eq_ar else 0
        print(f"{name:<25} {len(eq_tf):>5} {p0_base:>10.1f}% {p0_dec:>9.1f}% "
              f"{p0_dce:>+8.3f} {len(eq_ar):>5} {ar_em:>6.1f}% {ar_p0:>8.1f}%")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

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

    lm_head_w = model.model.lm_head.weight.detach().float()
    encoder = PhysicsDataEncoder(tokenizer)
    rng = random.Random(SEED)

    # -----------------------------------------------------------------------
    # Teacher-forced analysis (A-E)
    # -----------------------------------------------------------------------
    print("\nRunning teacher-forced analysis...")
    tf_records = []
    for eq in ALL_EQ_TYPES:
        examples = [encoder.build_sample(rng, eq_type=eq, training=False) for _ in range(NUM_EXAMPLES)]
        batch = collate_examples(examples)
        batch = move_batch(batch, device)
        with torch.no_grad():
            logits_w, logits_wo, ss = forward_with_and_without_decoder(model, batch, device)
            records = analyze_positions(
                model, batch, logits_w, logits_wo, ss,
                tokenizer, digit_token_ids, lm_head_w)
            tf_records.extend(records)
        torch.cuda.empty_cache()
    print(f"  Collected {len(tf_records)} teacher-forced records")

    # -----------------------------------------------------------------------
    # Autoregressive analysis (F)
    # -----------------------------------------------------------------------
    print("Running autoregressive analysis...")
    ar_records = []
    for eq in ALL_EQ_TYPES:
        examples = [encoder.build_sample(rng, eq_type=eq, training=False) for _ in range(NUM_EXAMPLES)]
        for i in range(0, len(examples), EVAL_BATCH_SIZE):
            chunk = examples[i:i + EVAL_BATCH_SIZE]
            records = analyze_autoregressive(model, tokenizer, device, chunk, digit_token_ids)
            ar_records.extend(records)
        torch.cuda.empty_cache()
    print(f"  Collected {len(ar_records)} autoregressive records")

    # -----------------------------------------------------------------------
    # Print all tables
    # -----------------------------------------------------------------------
    print_tables(tf_records, ar_records, tokenizer, digit_token_ids)

    print("\nDone.")


if __name__ == "__main__":
    main()

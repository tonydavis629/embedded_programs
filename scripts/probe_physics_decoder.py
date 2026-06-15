"""Probe physics decoder during AUTOREGRESSIVE generation.

At each generation step, captures the decoder's residual and hidden state
to understand why predictions fail. Compares decoder behavior between
teacher-forced (clean) and autoregressive (possibly-corrupted) settings.
"""

import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast

# Project imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from embedded_programs.compiled_models.physics.physics import ALL_EQ_TYPES, EQ_NAMES
from embedded_programs.constants import DTYPE
from embedded_programs.data.physics import (
    OUT_WIDTH,
    PhysicsDataEncoder, collate_examples, move_batch,
    build_generation_batch, EVAL_BATCH_SIZE,
)
from embedded_programs.models.physics.physics_model import PhysicsHybridGPT2LM
from embedded_programs.runtime import setup_environment, load_tokenizer

CKPT = Path("/home/data/models/embedded_programs/physics/phase3_final.pt")
NUM_EXAMPLES = 64
SEED = 9999


def get_digit_token_ids(tokenizer: GPT2TokenizerFast) -> list[int]:
    return [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]


@torch.no_grad()
def probe_single_batch(
    model: PhysicsHybridGPT2LM,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    examples: list[dict],
    digit_token_ids: list[int],
) -> list[dict]:
    """Run autoregressive generation, capturing decoder state at each step."""

    digit_ids = torch.tensor(digit_token_ids, device=device)
    digit_w = model.model.lm_head.weight[digit_ids].float()  # (10, D)
    ln_f = model.model.transformer.ln_f

    num_result_tokens = examples[0]["num_result_tokens"]
    first_result_pos = next(p for p in examples[0]["result_positions"] if p >= 0)
    pred_positions = examples[0]["prediction_positions"]  # list of ints

    # --- Teacher-forced pass for comparison ---
    tf_batch = collate_examples(examples)
    tf_batch = move_batch(tf_batch, device)
    with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=True):
        model(tf_batch)
    tf_residuals = {k: v.float().clone() for k, v in model.solver_state.get("decoder_residuals", {}).items()}
    tf_base = model.solver_state.get("decoder_base_hidden")
    if tf_base is not None:
        tf_base = tf_base.float().clone()
    tf_solver_digits = dict(model.solver_state.get("solver_digits", {}))

    # --- Autoregressive generation, capturing decoder state at each step ---
    sequences = [e["input_ids"][:first_result_pos] for e in examples]
    generated: list[list[int]] = [[] for _ in examples]

    # Per-step decoder state
    ar_residuals: dict[int, dict] = {}  # step -> {(bi, pos): residual}
    ar_base: dict[int, torch.Tensor] = {}  # step -> base_hidden
    ar_logits_at_pred: dict[int, torch.Tensor] = {}  # step -> (B, vocab) logits at pred position

    for step in range(num_result_tokens):
        gen_batch = build_generation_batch(tokenizer, examples, sequences)
        gen_batch = move_batch(gen_batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=True):
            out = model(gen_batch)

        # Capture decoder state for this step
        res_map = model.solver_state.get("decoder_residuals", {})
        ar_residuals[step] = {k: v.float().clone() for k, v in res_map.items()}
        bh = model.solver_state.get("decoder_base_hidden")
        if bh is not None:
            ar_base[step] = bh.float().clone()

        logits = out.logits.detach().float().cpu()
        lengths = gen_batch["attention_mask"].sum(dim=1).cpu().tolist()
        for ri, cl in enumerate(lengths):
            nt = int(torch.argmax(logits[ri, cl - 1]).item())
            sequences[ri].append(nt)
            generated[ri].append(nt)

    # Decode predictions
    pred_digits_per_example = []
    for ri, ex in enumerate(examples):
        pred_text = tokenizer.decode(generated[ri])
        pred_d = [int(c) for c in pred_text if c.isdigit()]
        expected = [d for d in ex["output_digits"] if d >= 0]
        if len(pred_d) >= len(expected):
            pred_d = pred_d[:len(expected)]
        else:
            pred_d = pred_d + [-1] * (len(expected) - len(pred_d))
        pred_digits_per_example.append(pred_d)

    # --- Analyze per digit position ---
    records = []
    for bi in range(len(examples)):
        if bi not in tf_solver_digits:
            continue
        digits = tf_solver_digits[bi]
        expected = [d for d in examples[bi]["output_digits"] if d >= 0]
        preds = pred_digits_per_example[bi]

        # Count how many prior digits were wrong for each position
        prior_wrong = 0
        for di, digit in enumerate(digits):
            if di >= OUT_WIDTH or di >= len(expected):
                break

            # Teacher-forced analysis at this position
            pp = pred_positions[di]
            if pp < 0:
                continue
            tf_key = (bi, pp)
            tf_res = tf_residuals.get(tf_key)
            tf_h = tf_base[bi, pp].detach() if tf_base is not None and pp < tf_base.shape[1] else None

            # Autoregressive analysis at this position
            # The decoder injects at step=di (when the generation step produces digit di)
            ar_res = None
            ar_h = None
            ar_step_base = ar_base.get(di)
            ar_step_residuals = ar_residuals.get(di, {})

            # Find the residual for this batch item at this step
            # At generation step di, the sequence length is first_result_pos + di
            # The prediction position for digit di in the original example is pred_positions[di]
            ar_key = (bi, pp)
            if ar_key in ar_step_residuals:
                ar_res = ar_step_residuals[ar_key]
            if ar_step_base is not None and pp < ar_step_base.shape[1]:
                ar_h = ar_step_base[bi, pp].detach()

            digit_correct = (di < len(preds) and preds[di] == digit)
            pred_digit = preds[di] if di < len(preds) and preds[di] >= 0 else -1

            rec = {
                "eq_type": int(examples[bi].get("equation_type", -1)),
                "batch_idx": bi,
                "digit_pos": di,
                "target_digit": digit,
                "pred_digit": pred_digit,
                "digit_correct": digit_correct,
                "prior_wrong": prior_wrong,
                "dec_scale": model.solver_decoder.scale.item(),
            }

            # Teacher-forced metrics
            if tf_res is not None and tf_h is not None:
                h_mod = tf_h + tf_res
                logits_base = (ln_f(tf_h.unsqueeze(0)) @ digit_w.T).squeeze(0)
                logits_mod = (ln_f(h_mod.unsqueeze(0)) @ digit_w.T).squeeze(0)
                full_logits_mod = (ln_f(h_mod.unsqueeze(0)) @ model.model.lm_head.weight.float().T).squeeze(0)
                rec["tf_res_norm"] = tf_res.norm().item()
                rec["tf_base_norm"] = tf_h.norm().item()
                rec["tf_cos_target"] = F.cosine_similarity(tf_res.unsqueeze(0), digit_w[digit].unsqueeze(0)).item()
                rec["tf_logit_shift"] = (logits_mod[digit] - logits_base[digit]).item()
                rec["tf_rank"] = (full_logits_mod > full_logits_mod[digit_token_ids[digit]]).sum().item()
                rec["tf_correct_logit"] = logits_mod[digit].item()
                rec["tf_argmax"] = int(logits_mod.argmax().item())

            # Autoregressive metrics
            if ar_res is not None and ar_h is not None:
                h_mod_ar = ar_h + ar_res
                logits_base_ar = (ln_f(ar_h.unsqueeze(0)) @ digit_w.T).squeeze(0)
                logits_mod_ar = (ln_f(h_mod_ar.unsqueeze(0)) @ digit_w.T).squeeze(0)
                full_logits_mod_ar = (ln_f(h_mod_ar.unsqueeze(0)) @ model.model.lm_head.weight.float().T).squeeze(0)
                rec["ar_res_norm"] = ar_res.norm().item()
                rec["ar_base_norm"] = ar_h.norm().item()
                rec["ar_cos_target"] = F.cosine_similarity(ar_res.unsqueeze(0), digit_w[digit].unsqueeze(0)).item()
                rec["ar_logit_shift"] = (logits_mod_ar[digit] - logits_base_ar[digit]).item()
                rec["ar_rank"] = (full_logits_mod_ar > full_logits_mod_ar[digit_token_ids[digit]]).sum().item()
                rec["ar_correct_logit"] = logits_mod_ar[digit].item()
                rec["ar_argmax"] = int(logits_mod_ar.argmax().item())

                # Residual direction change: cosine between TF and AR residuals
                if tf_res is not None:
                    rec["res_cos_tf_ar"] = F.cosine_similarity(
                        tf_res.unsqueeze(0), ar_res.unsqueeze(0)
                    ).item()
                    rec["res_norm_ratio"] = ar_res.norm().item() / max(tf_res.norm().item(), 1e-8)

                # Base hidden state change
                if tf_h is not None:
                    rec["base_cos_tf_ar"] = F.cosine_similarity(
                        tf_h.unsqueeze(0), ar_h.unsqueeze(0)
                    ).item()
            else:
                rec["ar_missing"] = True

            records.append(rec)
            if not digit_correct:
                prior_wrong += 1

    return records


def main():
    setup_environment()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    digit_token_ids = get_digit_token_ids(tokenizer)

    model = PhysicsHybridGPT2LM()
    model.load_checkpoint(CKPT)
    model.to(device)
    model.eval()

    print(f"Loaded checkpoint: {CKPT}")
    print(f"Decoder scale: {model.solver_decoder.scale.item():.4f}")
    print()

    encoder = PhysicsDataEncoder(tokenizer)
    rng = random.Random(SEED)

    all_records = []
    for eq in ALL_EQ_TYPES:
        examples = []
        for _ in range(NUM_EXAMPLES):
            examples.append(encoder.build_sample(rng, eq_type=eq, training=False))
        for i in range(0, len(examples), EVAL_BATCH_SIZE):
            chunk = examples[i:i + EVAL_BATCH_SIZE]
            records = probe_single_batch(model, tokenizer, device, chunk, digit_token_ids)
            all_records.extend(records)
        torch.cuda.empty_cache()

    if not all_records:
        print("No records collected!")
        return

    correct = [r for r in all_records if r["digit_correct"]]
    wrong = [r for r in all_records if not r["digit_correct"]]

    def avg(lst, key):
        vals = [r[key] for r in lst if key in r and r[key] == r[key]]
        return sum(vals) / max(len(vals), 1)

    def median(lst, key):
        vals = sorted(r[key] for r in lst if key in r and r[key] == r[key])
        if not vals:
            return 0.0
        return vals[len(vals) // 2]

    print("=" * 80)
    print(f"DECODER PROBE — TEACHER-FORCED vs AUTOREGRESSIVE")
    print(f"N={len(all_records)}, correct={len(correct)}, wrong={len(wrong)}")
    print("=" * 80)

    # --- Comparison: TF vs AR ---
    print(f"\n{'Metric':<30} {'TF(correct)':>12} {'TF(wrong)':>12} {'AR(correct)':>12} {'AR(wrong)':>12}")
    print("-" * 78)
    for base in ["res_norm", "base_norm", "cos_target", "logit_shift", "rank", "correct_logit"]:
        tf_key = f"tf_{base}"
        ar_key = f"ar_{base}"
        print(f"{base:<30} "
              f"{avg(correct, tf_key):>12.3f} {avg(wrong, tf_key):>12.3f} "
              f"{avg(correct, ar_key):>12.3f} {avg(wrong, ar_key):>12.3f}")

    # --- TF vs AR argmax agreement ---
    both_have = [r for r in all_records if "tf_argmax" in r and "ar_argmax" in r]
    argmax_agree = sum(1 for r in both_have if r["tf_argmax"] == r["ar_argmax"])
    print(f"\nArgmax agreement (TF vs AR): {argmax_agree}/{len(both_have)} ({100*argmax_agree/max(len(both_have),1):.1f}%)")

    # Among correct: does AR agree with TF?
    both_c = [r for r in correct if "tf_argmax" in r and "ar_argmax" in r]
    both_w = [r for r in wrong if "tf_argmax" in r and "ar_argmax" in r]
    agree_c = sum(1 for r in both_c if r["tf_argmax"] == r["ar_argmax"])
    agree_w = sum(1 for r in both_w if r["tf_argmax"] == r["ar_argmax"])
    print(f"  Correct digits: {agree_c}/{len(both_c)} ({100*agree_c/max(len(both_c),1):.1f}%)")
    print(f"  Wrong digits:   {agree_w}/{len(both_w)} ({100*agree_w/max(len(both_w),1):.1f}%)")

    # --- Residual direction stability ---
    has_cos = [r for r in all_records if "res_cos_tf_ar" in r]
    print(f"\n--- Residual stability (TF→AR) ---")
    print(f"{'Metric':<30} {'Correct':>12} {'Wrong':>12}")
    print("-" * 54)
    has_c = [r for r in correct if "res_cos_tf_ar" in r]
    has_w = [r for r in wrong if "res_cos_tf_ar" in r]
    print(f"{'res_cos(TF,AR)':<30} {avg(has_c, 'res_cos_tf_ar'):>12.4f} {avg(has_w, 'res_cos_tf_ar'):>12.4f}")
    print(f"{'res_norm_ratio(AR/TF)':<30} {avg(has_c, 'res_norm_ratio'):>12.4f} {avg(has_w, 'res_norm_ratio'):>12.4f}")
    print(f"{'base_cos(TF,AR)':<30} {avg(has_c, 'base_cos_tf_ar'):>12.4f} {avg(has_w, 'base_cos_tf_ar'):>12.4f}")

    # --- Per digit position ---
    print(f"\n--- Per digit position (AR metrics) ---")
    print(f"{'Pos':<5} {'N_c':>6} {'N_w':>6} {'Acc':>7} "
          f"{'AR_rank(c)':>11} {'AR_rank(w)':>11} "
          f"{'AR_shift(c)':>12} {'AR_shift(w)':>12} "
          f"{'res_cos':>10} {'base_cos':>10}")
    for pos in range(OUT_WIDTH):
        pos_c = [r for r in correct if r["digit_pos"] == pos]
        pos_w = [r for r in wrong if r["digit_pos"] == pos]
        n_c, n_w = len(pos_c), len(pos_w)
        acc = n_c / max(n_c + n_w, 1)
        all_pos = [r for r in all_records if r["digit_pos"] == pos and "res_cos_tf_ar" in r]
        print(f"{pos:<5} {n_c:>6} {n_w:>6} {acc:>7.3f} "
              f"{avg(pos_c, 'ar_rank'):>11.1f} {avg(pos_w, 'ar_rank'):>11.1f} "
              f"{avg(pos_c, 'ar_logit_shift'):>12.2f} {avg(pos_w, 'ar_logit_shift'):>12.2f} "
              f"{avg(all_pos, 'res_cos_tf_ar'):>10.4f} {avg(all_pos, 'base_cos_tf_ar'):>10.4f}")

    # --- Impact of prior errors ---
    print(f"\n--- Impact of prior wrong digits on current accuracy ---")
    for pw in range(6):
        recs = [r for r in all_records if r["prior_wrong"] == pw]
        if not recs:
            continue
        c = sum(1 for r in recs if r["digit_correct"])
        print(f"  prior_wrong={pw}: {len(recs):>5} samples, accuracy={c/len(recs):.3f} "
              f"  ar_rank(avg)={avg(recs, 'ar_rank'):.1f} "
              f"  base_cos={avg(recs, 'base_cos_tf_ar'):.4f}")

    # --- Per equation ---
    print(f"\n--- Per equation (AR) ---")
    print(f"{'Equation':<25} {'N':>5} {'Acc':>7} {'AR_rank':>8} {'AR_shift':>9} "
          f"{'res_cos':>8} {'base_cos':>9}")
    for eq in ALL_EQ_TYPES:
        eq_recs = [r for r in all_records if r["eq_type"] == eq]
        if not eq_recs:
            continue
        eq_c = [r for r in eq_recs if r["digit_correct"]]
        acc = len(eq_c) / max(len(eq_recs), 1)
        print(f"{EQ_NAMES[eq]:<25} {len(eq_recs):>5} {acc:>7.3f} "
              f"{avg(eq_recs, 'ar_rank'):>8.1f} {avg(eq_recs, 'ar_logit_shift'):>9.2f} "
              f"{avg(eq_recs, 'res_cos_tf_ar'):>8.4f} {avg(eq_recs, 'base_cos_tf_ar'):>9.4f}")


if __name__ == "__main__":
    main()

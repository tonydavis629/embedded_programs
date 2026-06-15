"""
Diagnostic probe for GPT-2 addition decoder injection failures.

Runs every pipeline stage on individual examples (train + novel templates),
identifies where failures concentrate, and characterizes the decoder injection's
behavior on passing vs failing examples.
"""

import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast

from embedded_programs.constants import (
    MODELS_ROOT, SEQ_LEN, DTYPE, TRAIN_TEMPLATES, NOVEL_TEMPLATES,
)
from embedded_programs.compiled_models.addition.addition_adder import OUTPUT_DIGITS
from embedded_programs.compiled_models.addition.addition_encoder_decoder import (
    ROLE_DIGIT,
    AdditionResultPredictor,
)
from embedded_programs.data.addition import AdditionEncoder
from embedded_programs.data.batches import collate_examples, build_generation_batch, move_batch
from embedded_programs.models.addition.gpt2_addition_model import GPT2AdditionHybrid
from embedded_programs.runtime import setup_environment, load_tokenizer


def probe_sample(
    model: GPT2AdditionHybrid,
    tokenizer: GPT2TokenizerFast,
    sample: dict[str, Any],
    device: torch.device,
    digit_token_ids: list[int],
) -> dict[str, Any]:
    """Run a single sample through the pipeline and extract detailed diagnostics."""
    result: dict[str, Any] = {}
    result["a"] = sample["a"]
    result["b"] = sample["b"]
    result["expected_result"] = sample["result"]
    width = sample["width"]
    r_str = f"{sample['result']:0{width + 1}d}"
    result["expected_digits"] = [int(c) for c in r_str]

    # --- Full forward pass (teacher-forced) ---
    batch = collate_examples([sample])
    batch = move_batch(batch, device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        model(batch)

    state = model.state
    hidden = state.early_hidden_states  # (1, T, D)
    if hidden is None:
        result["error"] = "no_hidden_states"
        return result

    T = hidden.shape[1]

    # --- A. Expression detector: role classification accuracy ---
    with torch.no_grad():
        role_logits, place_logits, op_logits = model.encoder.expression_detector(hidden)

    pred_roles = role_logits.argmax(-1).squeeze(0)  # (T,)

    # Build GT digit positions from batch metadata
    op_a_pos = batch["operand_a_positions"][0]
    op_a_ab = batch["operand_a_abacus"][0]
    op_b_pos = batch["operand_b_positions"][0]
    op_b_ab = batch["operand_b_abacus"][0]

    gt_digit_positions: set[int] = set()
    for positions in [op_a_pos, op_b_pos]:
        for j in range(positions.size(0)):
            p = int(positions[j].item())
            if 0 <= p < T:
                gt_digit_positions.add(p)

    role_correct = sum(1 for p in gt_digit_positions if int(pred_roles[p].item()) == ROLE_DIGIT)
    role_total = len(gt_digit_positions)
    result["role_correct"] = role_correct
    result["role_total"] = role_total

    # Count digit groups
    roles_1d = role_logits.squeeze(0).argmax(-1)
    groups: list[list[int]] = []
    current: list[int] = []
    for t in range(T):
        if roles_1d[t] == ROLE_DIGIT:
            current.append(t)
        else:
            if current:
                groups.append(current)
                current = []
    if current:
        groups.append(current)
    result["n_digit_groups"] = len(groups)
    result["group_sizes"] = [len(g) for g in groups]

    # --- B. Result predictor: prediction position recovery ---
    with torch.no_grad():
        rp_logits, rp_place_logits = model.encoder.result_predictor(hidden)

    pred_is_result = rp_logits.argmax(-1).squeeze(0)  # (T,)
    gt_pred_pos = batch["prediction_positions"][0]
    gt_pred_set = {int(gt_pred_pos[j].item()) for j in range(gt_pred_pos.size(0)) if int(gt_pred_pos[j].item()) >= 0}
    det_pred_set = {t for t in range(T) if int(pred_is_result[t].item()) == AdditionResultPredictor.IS_RESULT}

    rp_recovered = len(gt_pred_set & det_pred_set)
    rp_total = len(gt_pred_set)
    result["rp_recovered"] = rp_recovered
    result["rp_total"] = rp_total

    # --- C. Digit reading: per-operand digit classification accuracy ---
    # In eval mode the encoder uses detector-derived positions/abacus, not GT.
    # We must use the same keys to look up encoder_logits.
    a_str = f"{sample['a']:0{width}d}"
    b_str = f"{sample['b']:0{width}d}"
    digit_correct = 0
    digit_total = 0
    el = state.encoder_logits.get(0, {})

    det_ctx = model.encoder._extract_operand_context_from_expression_detector(
        role_logits.squeeze(0),
    )
    for val_str, det_pos_key, det_ab_key in [
        (a_str, "operand_a_positions", "operand_a_abacus"),
        (b_str, "operand_b_positions", "operand_b_abacus"),
    ]:
        det_pos = det_ctx[det_pos_key]
        det_ab = det_ctx[det_ab_key]
        for di in range(len(val_str)):
            if di >= det_pos.size(0):
                break
            p = int(det_pos[di].item())
            ab = int(det_ab[di].item())
            if p < 0:
                continue
            key = p * 1000 + ab
            if key in el:
                pred_digit = int(el[key].argmax().item())
                gt_digit = int(val_str[di])
                digit_total += 1
                if pred_digit == gt_digit:
                    digit_correct += 1

    result["digit_correct"] = digit_correct
    result["digit_total"] = digit_total

    # --- D. Program execution: Spirit20Adder output correctness ---
    out_digits = state.output_digits.get(0, [])
    expected = result["expected_digits"]
    result["program_digits"] = out_digits
    result["program_correct"] = out_digits[:len(expected)] == expected

    # --- E. Decoder injection analysis ---
    decoder = model.decoder_module
    lm_head_weight = model.model.lm_head.weight.detach().float()  # (vocab, hidden_dim)
    decoder_digits = state.decoder_digits.get(0, {})
    last_logits = model._last_logits  # (1, seq_len, vocab)

    injection_details: list[dict] = []
    injection_norms: list[float] = []
    correct_ranks_decoder: list[int] = []
    correct_ranks_model: list[int] = []
    correct_in_top1: list[bool] = []

    for pos, digit in sorted(decoder_digits.items()):
        one_hot = F.one_hot(torch.tensor(digit, device=device), 10).float()
        with torch.no_grad():
            raw_injection = decoder.decoder(one_hot).float()
            # Reproduce norm-adaptive scaling used in forward()
            if state.late_hidden_states is not None and pos < state.late_hidden_states.size(1):
                h_norm = state.late_hidden_states[0, pos].float().norm().clamp(min=1e-6).item()
            else:
                h_norm = 1.0
            raw_norm = raw_injection.norm().clamp(min=1e-6).item()
            effective_scale = decoder.injection_ratio.item() * (h_norm / raw_norm)
            injection_f = effective_scale * raw_injection
        inj_norm = injection_f.norm().item()
        injection_norms.append(inj_norm)

        # Project injection through lm_head to see vocab-space effect
        vocab_logits = injection_f @ lm_head_weight.T  # (vocab,)
        correct_tid = digit_token_ids[digit]
        correct_rank_dec = int((vocab_logits > vocab_logits[correct_tid]).sum().item()) + 1
        correct_ranks_decoder.append(correct_rank_dec)

        # Model's actual prediction at this position
        if last_logits is not None and pos < last_logits.size(1):
            model_logits = last_logits[0, pos].float()
            model_top1 = int(model_logits.argmax().item())
            model_correct_rank = int((model_logits > model_logits[correct_tid]).sum().item()) + 1
            correct_ranks_model.append(model_correct_rank)
            correct_in_top1.append(model_correct_rank == 1)
            model_top1_token = tokenizer.decode([model_top1])
        else:
            model_top1 = -1
            model_correct_rank = -1
            model_top1_token = "?"
            correct_ranks_model.append(model_correct_rank)
            correct_in_top1.append(False)

        # Get base hidden norm at this position for comparison
        base_hidden = state.late_hidden_states
        if base_hidden is not None and pos < base_hidden.size(1):
            base_norm = base_hidden[0, pos].float().norm().item()
        else:
            base_norm = 0.0

        injection_details.append({
            "pos": pos,
            "injected_digit": digit,
            "injection_norm": inj_norm,
            "base_hidden_norm": base_norm,
            "decoder_correct_rank": correct_rank_dec,
            "model_top1_token": model_top1_token,
            "correct_token": tokenizer.decode([correct_tid]),
            "model_correct_rank": model_correct_rank,
        })

    result["injection_details"] = injection_details
    result["mean_injection_norm"] = sum(injection_norms) / len(injection_norms) if injection_norms else 0.0
    result["mean_correct_rank_decoder"] = sum(correct_ranks_decoder) / len(correct_ranks_decoder) if correct_ranks_decoder else 0.0
    result["mean_correct_rank_model"] = sum(r for r in correct_ranks_model if r > 0) / max(sum(1 for r in correct_ranks_model if r > 0), 1)
    result["correct_in_top1_frac"] = sum(correct_in_top1) / len(correct_in_top1) if correct_in_top1 else 0.0

    # Per-position breakdown: first result position vs rest
    if injection_details:
        first = injection_details[0]
        rest = injection_details[1:]
        result["first_pos_rank"] = first["model_correct_rank"]
        result["first_pos_ratio"] = first["injection_norm"] / max(first["base_hidden_norm"], 1e-6)
        result["first_pos_top1"] = first["model_correct_rank"] == 1
        if rest:
            result["rest_mean_rank"] = sum(d["model_correct_rank"] for d in rest) / len(rest)
            result["rest_top1_frac"] = sum(1 for d in rest if d["model_correct_rank"] == 1) / len(rest)
            result["rest_mean_ratio"] = sum(d["injection_norm"] / max(d["base_hidden_norm"], 1e-6) for d in rest) / len(rest)
        else:
            result["rest_mean_rank"] = 0
            result["rest_top1_frac"] = 0
            result["rest_mean_ratio"] = 0
    else:
        result["first_pos_rank"] = 0
        result["first_pos_ratio"] = 0
        result["first_pos_top1"] = False
        result["rest_mean_rank"] = 0
        result["rest_top1_frac"] = 0
        result["rest_mean_ratio"] = 0

    # --- F. Autoregressive generation ---
    pred_pos_list = [int(gt_pred_pos[j].item()) for j in range(gt_pred_pos.size(0)) if int(gt_pred_pos[j].item()) >= 0]
    if pred_pos_list:
        first_pred = min(pred_pos_list)
    else:
        first_pred = len(sample["input_ids"])

    sequence = list(sample["input_ids"][:first_pred])
    num_result_tokens = sample["num_result_tokens"]
    generated: list[int] = []

    for step in range(num_result_tokens):
        gen_batch = build_generation_batch(tokenizer, [sample], [sequence])
        gen_batch = move_batch(gen_batch, device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            logits = model(gen_batch).logits.detach().float().cpu()
        cl = int(gen_batch["attention_mask"].sum(dim=1)[0].item())
        nt = int(torch.argmax(logits[0, cl - 1]).item())
        sequence.append(nt)
        generated.append(nt)

    pred_text = tokenizer.decode(generated)
    pred_digits = [int(c) for c in pred_text if c.isdigit()]
    if len(pred_digits) >= len(expected):
        pred_digits = pred_digits[:len(expected)]
    else:
        pred_digits = pred_digits + [-1] * (len(expected) - len(pred_digits))

    gen_digit_correct = sum(int(p == e) for p, e in zip(pred_digits, expected))
    result["gen_digits"] = pred_digits
    result["gen_exact"] = gen_digit_correct == len(expected)
    result["gen_digit_correct"] = gen_digit_correct
    result["gen_digit_total"] = len(expected)

    # --- Error attribution ---
    if not result["gen_exact"]:
        if role_total > 0 and role_correct < role_total:
            result["error_category"] = "role_misclass"
        elif result["n_digit_groups"] != 2:
            result["error_category"] = "grouping_error"
        elif rp_total > 0 and rp_recovered < rp_total:
            result["error_category"] = "rp_misclass"
        elif digit_total > 0 and digit_correct < digit_total:
            result["error_category"] = "digit_read_error"
        elif not result["program_correct"]:
            result["error_category"] = "program_error"
        elif result["correct_in_top1_frac"] < 1.0:
            result["error_category"] = "injection_weak"
        else:
            result["error_category"] = "gen_wrong"
    else:
        result["error_category"] = None

    # Decoded text for display
    result["text"] = tokenizer.decode([t for t in sample["input_ids"] if t != tokenizer.pad_token_id])

    return result


def aggregate_diagnostics(results: list[dict], label: str) -> dict[str, Any]:
    """Compute group-level statistics."""
    n = len(results)
    if n == 0:
        return {"label": label, "n": 0}

    stats: dict[str, Any] = {"label": label, "n": n}

    # Generation
    stats["gen_exact"] = sum(1 for r in results if r.get("gen_exact", False)) / n
    gen_dc = sum(r.get("gen_digit_correct", 0) for r in results)
    gen_dt = sum(r.get("gen_digit_total", 0) for r in results)
    stats["gen_digit_accuracy"] = gen_dc / max(gen_dt, 1)

    # Program
    stats["program_exact"] = sum(1 for r in results if r.get("program_correct", False)) / n

    # Role accuracy
    role_c = sum(r["role_correct"] for r in results)
    role_t = sum(r["role_total"] for r in results)
    stats["role_accuracy"] = role_c / max(role_t, 1)

    # Grouping
    stats["correct_2_groups"] = sum(1 for r in results if r["n_digit_groups"] == 2) / n

    # Result position recovery
    rp_c = sum(r["rp_recovered"] for r in results)
    rp_t = sum(r["rp_total"] for r in results)
    stats["rp_recovery"] = rp_c / max(rp_t, 1)

    # Digit read accuracy
    dc = sum(r["digit_correct"] for r in results)
    dt = sum(r["digit_total"] for r in results)
    stats["digit_read_accuracy"] = dc / max(dt, 1)

    # Decoder injection stats
    norms = [r["mean_injection_norm"] for r in results if r["mean_injection_norm"] > 0]
    stats["decoder_injection_norm"] = sum(norms) / len(norms) if norms else 0.0

    ranks = [r["mean_correct_rank_model"] for r in results if r["mean_correct_rank_model"] > 0]
    stats["correct_digit_rank"] = sum(ranks) / len(ranks) if ranks else 0.0

    top1s = [r["correct_in_top1_frac"] for r in results]
    stats["correct_digit_top1"] = sum(top1s) / len(top1s) if top1s else 0.0

    # First position vs rest
    first_ranks = [r["first_pos_rank"] for r in results if r["first_pos_rank"] > 0]
    stats["first_pos_mean_rank"] = sum(first_ranks) / len(first_ranks) if first_ranks else 0.0
    stats["first_pos_top1"] = sum(1 for r in results if r.get("first_pos_top1", False)) / n
    first_ratios = [r["first_pos_ratio"] for r in results if r["first_pos_ratio"] > 0]
    stats["first_pos_inj_ratio"] = sum(first_ratios) / len(first_ratios) if first_ratios else 0.0
    rest_ranks = [r["rest_mean_rank"] for r in results if r["rest_mean_rank"] > 0]
    stats["rest_mean_rank"] = sum(rest_ranks) / len(rest_ranks) if rest_ranks else 0.0
    stats["rest_top1"] = sum(r.get("rest_top1_frac", 0) for r in results) / n
    rest_ratios = [r["rest_mean_ratio"] for r in results if r["rest_mean_ratio"] > 0]
    stats["rest_inj_ratio"] = sum(rest_ratios) / len(rest_ratios) if rest_ratios else 0.0

    # Error attribution
    failures = [r for r in results if not r.get("gen_exact", False)]
    if failures:
        err_counts = Counter(r.get("error_category", "unknown") for r in failures)
        stats["error_attribution"] = {k: v / len(failures) for k, v in sorted(err_counts.items())}
        stats["n_failures"] = len(failures)
    else:
        stats["error_attribution"] = {}
        stats["n_failures"] = 0

    return stats


def print_report(
    train_stats: dict, novel_stats: dict,
    train_results: list[dict], novel_results: list[dict],
) -> None:
    """Print tabular summary + detailed failing examples."""
    print("\n" + "=" * 70)
    print("ADDITION DECODER INJECTION DIAGNOSTIC REPORT")
    print("=" * 70)

    header = f"{'Metric':<35}  {'TRAIN':>10}  {'NOVEL':>10}"
    print(header)
    print("-" * 70)

    metrics = [
        ("gen_exact", "Generation exact match"),
        ("gen_digit_accuracy", "Generation digit accuracy"),
        ("program_exact", "Program exact match"),
        ("role_accuracy", "Role accuracy (all digits)"),
        ("correct_2_groups", "Correct 2 groups"),
        ("rp_recovery", "Result position recovery"),
        ("digit_read_accuracy", "Digit read accuracy"),
    ]

    for key, label in metrics:
        tv = train_stats.get(key, 0)
        nv = novel_stats.get(key, 0)
        print(f"{label:<35}  {tv:>10.3f}  {nv:>10.3f}")

    # Float metrics (not percentages)
    float_metrics = [
        ("decoder_injection_norm", "Decoder injection norm (mean)"),
        ("correct_digit_rank", "Correct digit rank (mean)"),
        ("correct_digit_top1", "Correct digit in top-1"),
    ]
    for key, label in float_metrics:
        tv = train_stats.get(key, 0)
        nv = novel_stats.get(key, 0)
        print(f"{label:<35}  {tv:>10.3f}  {nv:>10.3f}")

    # First position vs rest analysis
    print("\n--- First Result Position vs Rest ---")
    pos_metrics = [
        ("first_pos_mean_rank", "First pos: correct digit rank"),
        ("first_pos_top1", "First pos: correct in top-1"),
        ("first_pos_inj_ratio", "First pos: inj/hidden ratio"),
        ("rest_mean_rank", "Rest: correct digit rank"),
        ("rest_top1", "Rest: correct in top-1"),
        ("rest_inj_ratio", "Rest: inj/hidden ratio"),
    ]
    for key, label in pos_metrics:
        tv = train_stats.get(key, 0)
        nv = novel_stats.get(key, 0)
        print(f"{label:<35}  {tv:>10.3f}  {nv:>10.3f}")

    # Error attribution
    print("\n--- Error Attribution (fraction of failures) ---")
    categories = sorted(set(
        list(train_stats.get("error_attribution", {}).keys()) +
        list(novel_stats.get("error_attribution", {}).keys())
    ))
    if categories:
        header = f"{'Error category':<25}  {'TRAIN':>10}  {'NOVEL':>10}"
        print(header)
        print("-" * 50)
        for cat in categories:
            tv = train_stats.get("error_attribution", {}).get(cat, 0)
            nv = novel_stats.get("error_attribution", {}).get(cat, 0)
            print(f"{cat:<25}  {tv:>10.1%}  {nv:>10.1%}")
        print(f"\n  TRAIN: {train_stats.get('n_failures', 0)} failures / {train_stats.get('n', 0)} total")
        print(f"  NOVEL: {novel_stats.get('n_failures', 0)} failures / {novel_stats.get('n', 0)} total")

    # Detailed failing novel examples
    novel_failures = [r for r in novel_results if not r.get("gen_exact", False)]
    print(f"\n--- Detailed failing NOVEL examples (showing 5 of {len(novel_failures)}) ---")
    for i, r in enumerate(novel_failures[:5]):
        print(f"\n  [{i+1}] {r['a']} + {r['b']} = {r['expected_result']}")
        print(f"      Error: {r.get('error_category', '?')}")
        print(f"      Digit groups: {r['n_digit_groups']}, sizes: {r['group_sizes']}")
        print(f"      Role acc: {r['role_correct']}/{r['role_total']}")
        print(f"      RP recovery: {r['rp_recovered']}/{r['rp_total']}")
        print(f"      Digit read: {r['digit_correct']}/{r['digit_total']}")
        print(f"      Program correct: {r['program_correct']}")
        print(f"      Program digits: {r.get('program_digits', [])[:len(r['expected_digits'])]}")
        print(f"      Expected digits: {r['expected_digits']}")
        print(f"      Gen digits:     {r.get('gen_digits', [])}")

        # Decoder injection details
        for d in r.get("injection_details", []):
            mark = "OK" if d["model_correct_rank"] == 1 else f"RANK={d['model_correct_rank']}"
            print(f"      pos={d['pos']}: injected={d['injected_digit']}"
                  f" model_top1={d['model_top1_token']!r}"
                  f" correct={d['correct_token']!r}"
                  f" inj_norm={d['injection_norm']:.2f}"
                  f" base_norm={d['base_hidden_norm']:.1f}"
                  f" [{mark}]")

        text = r.get("text", "")
        if len(text) > 120:
            text = text[:120] + "..."
        print(f"      Text: {text}")


def main():
    setup_environment()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    encoder = AdditionEncoder(tokenizer)

    digit_token_ids = [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]

    # Load model
    model = GPT2AdditionHybrid(early_layer=4, late_layer=10)
    checkpoint_path = MODELS_ROOT / "gpt2_addition" / "phase2_best.pt"
    print(f"Loading checkpoint: {checkpoint_path}")
    model.load_checkpoint(checkpoint_path)
    model.set_digit_token_ids(digit_token_ids)
    model.to(device)
    model.eval()

    N = 64

    groups = {
        "TRAIN": (TRAIN_TEMPLATES, True, 9999),
        "NOVEL": (NOVEL_TEMPLATES, False, 9999),
    }

    all_results: dict[str, list[dict]] = {}
    for group_name, (templates, training, seed) in groups.items():
        print(f"\nProbing {group_name} ({N} samples)...")
        rng = random.Random(seed)
        results = []
        for i in range(N):
            sample = encoder.build_sample(rng, templates, training=training)
            diag = probe_sample(model, tokenizer, sample, device, digit_token_ids)
            results.append(diag)
            if (i + 1) % 16 == 0:
                exact = sum(1 for r in results if r.get("gen_exact", False))
                print(f"  {i+1}/{N}: exact={exact}/{i+1}")
        all_results[group_name] = results

    train_stats = aggregate_diagnostics(all_results["TRAIN"], "TRAIN")
    novel_stats = aggregate_diagnostics(all_results["NOVEL"], "NOVEL")

    print_report(train_stats, novel_stats, all_results["TRAIN"], all_results["NOVEL"])


if __name__ == "__main__":
    main()

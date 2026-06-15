"""
Diagnostic probe for MUL word problem failures.

Probes the internal pipeline state on MUL samples (with ADD as control)
to identify where failures concentrate: role classification, operand grouping,
op classification, digit reading, program execution, or generation.
"""

import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast

from embedded_programs.constants import MODELS_ROOT, SEQ_LEN, DTYPE
from embedded_programs.data.arithmetic import (
    GeneralArithmeticEncoder,
    InferenceContextParser,
    MAX_OPERANDS,
    MAX_DIGITS_PER_OPERAND,
    MAX_OPS,
    OUT_WIDTH,
    OP_ADD,
    OP_MUL,
    OP_NOP,
)
from embedded_programs.data.arithmetic_wp import (
    SYNTH_TRAIN_TEMPLATES,
    SYNTH_NOVEL_TEMPLATES,
    build_synthetic_sample,
    collate_word_arithmetic,
)
from embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program import (
    digits_to_number,
    number_to_digits,
)
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
    ROLE_NONE,
    ROLE_DIGIT,
    ROLE_OPERATOR,
    extract_input_from_detector,
)
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2
from embedded_programs.models.arithmetic.arithmetic_model import ArithmeticModel
from embedded_programs.runtime import setup_environment, load_tokenizer


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _build_synth_gen_batch(
    tokenizer: GPT2TokenizerFast,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    """Build generation batch for word problems using ground-truth metadata."""
    max_len = max(len(s) for s in sequences)
    input_rows, attn_rows, label_rows, mask_rows = [], [], [], []
    for ex, seq in zip(examples, sequences):
        cur = len(seq)
        pad = max_len - cur
        input_rows.append(seq + [tokenizer.pad_token_id] * pad)
        attn_rows.append([1] * cur + [0] * pad)
        label_rows.append([-100] * max_len)
        m = [0] * max_len
        for p in ex["prediction_positions"]:
            pv = int(p) if not isinstance(p, int) else p
            if 0 <= pv < cur:
                m[pv] = 1
        mask_rows.append(m)

    bs = len(examples)
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "program_mask": torch.tensor(mask_rows, dtype=torch.long),
        "is_general_arithmetic": torch.ones(bs, dtype=torch.bool),
        "input_positions": torch.tensor([e["input_positions"] for e in examples], dtype=torch.long),
        "input_abacus": torch.tensor([e["input_abacus"] for e in examples], dtype=torch.long),
        "prediction_positions": torch.tensor([e["prediction_positions"] for e in examples], dtype=torch.long),
        "expression_ops": torch.tensor([e["expression_ops"] for e in examples], dtype=torch.long),
        "num_operands": torch.tensor([e["num_operands"] for e in examples], dtype=torch.long),
        "num_ops": torch.tensor([e["num_ops"] for e in examples], dtype=torch.long),
        "operator_positions": torch.tensor([e["operator_positions"] for e in examples], dtype=torch.long),
        "operator_types": torch.tensor([e["operator_types"] for e in examples], dtype=torch.long),
        "result_abacus": torch.tensor([e.get("result_abacus", [0] * OUT_WIDTH) for e in examples], dtype=torch.long),
        "synth_op": torch.tensor([e.get("synth_op", -1) for e in examples], dtype=torch.long),
    }


def probe_sample(
    model: ArithmeticModel,
    tokenizer: GPT2TokenizerFast,
    sample: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Run a single sample through the pipeline and extract detailed diagnostics."""
    result: dict[str, Any] = {}
    result["input_vals"] = [sample["input_vals"][0], sample["input_vals"][1]]
    result["output_val"] = sample["output_val"]
    result["expected_digits"] = [d for d in sample["output_digits"] if d >= 0]
    result["op"] = sample["synth_op"]

    # --- Step A: Full forward pass ---
    batch = collate_word_arithmetic([sample])
    batch = move_batch(batch, device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        model(batch)

    hidden = model.state.early_hidden_states  # (1, T, D)
    if hidden is None:
        result["error"] = "no_hidden_states"
        return result

    T = hidden.shape[1]

    # --- Step B: Expression detector analysis ---
    with torch.no_grad():
        role_logits, place_logits, op_logits = model.encoder.expression_detector(hidden)

    pred_roles = role_logits.argmax(-1).squeeze(0)  # (T,)
    pred_places = place_logits.argmax(-1).squeeze(0)  # (T,)

    # Build GT role targets (same logic as expression_detector_loss)
    input_pos = batch["input_positions"][0]
    input_ab = batch["input_abacus"][0]
    n_op = int(batch["num_operands"][0].item())

    gt_digit_positions: dict[int, dict] = {}  # pos -> {operand, digit_idx, abacus, gt_digit_val}
    for oi in range(n_op):
        start = oi * MAX_DIGITS_PER_OPERAND
        val_str = f"{sample['input_vals'][oi]:0{MAX_DIGITS_PER_OPERAND}d}"
        for di in range(MAX_DIGITS_PER_OPERAND):
            j = start + di
            if j < input_pos.size(0):
                p = int(input_pos[j].item())
                ab = int(input_ab[j].item())
                if 0 <= p < T:
                    gt_digit_positions[p] = {
                        "operand": oi,
                        "digit_idx": di,
                        "abacus": ab,
                        "gt_digit_val": int(val_str[di]),
                    }

    # Role accuracy on digit positions
    role_correct = 0
    role_total = 0
    role_correct_a = 0
    role_total_a = 0
    role_correct_b = 0
    role_total_b = 0
    leading_zero_correct = 0
    leading_zero_total = 0

    for p, info in gt_digit_positions.items():
        role_total += 1
        pred = int(pred_roles[p].item())
        correct = pred == ROLE_DIGIT
        if correct:
            role_correct += 1

        if info["operand"] == 0:
            role_total_a += 1
            if correct:
                role_correct_a += 1
        else:
            role_total_b += 1
            if correct:
                role_correct_b += 1

        if info["gt_digit_val"] == 0:
            leading_zero_total += 1
            if correct:
                leading_zero_correct += 1

    result["role_correct"] = role_correct
    result["role_total"] = role_total
    result["role_correct_a"] = role_correct_a
    result["role_total_a"] = role_total_a
    result["role_correct_b"] = role_correct_b
    result["role_total_b"] = role_total_b
    result["leading_zero_correct"] = leading_zero_correct
    result["leading_zero_total"] = leading_zero_total

    # --- Step C: Operand grouping analysis ---
    rl = role_logits.squeeze(0)
    pl = place_logits.squeeze(0)
    ol = op_logits.squeeze(0)

    # Without op_override
    raw_ctx = extract_input_from_detector(rl, pl, ol, op_override=None)
    result["raw_n_operands"] = raw_ctx["num_operands"] if raw_ctx else 0
    result["raw_n_ops"] = raw_ctx["num_ops"] if raw_ctx else 0

    # With op_override (GT op)
    gt_op = sample["synth_op"]
    override_ctx = extract_input_from_detector(rl, pl, ol, op_override=gt_op)
    result["override_n_operands"] = override_ctx["num_operands"] if override_ctx else 0
    result["override_n_ops"] = override_ctx["num_ops"] if override_ctx else 0

    # Count how many operand groups the detector found
    roles_1d = rl.argmax(-1)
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

    # --- Step D: Operation classifier ---
    attn = torch.zeros(1, T, dtype=torch.bool, device=hidden.device)
    seq_len = int(batch["attention_mask"][0].sum().item())
    attn[0, :min(seq_len, T)] = True
    non_digit_mask = (role_logits.argmax(-1) != ROLE_DIGIT) & attn

    with torch.no_grad():
        cls_logits = model.operation_classifier(hidden.detach(), non_digit_mask)
    pred_op = int(cls_logits.argmax(-1).item())
    result["pred_op"] = pred_op
    result["op_correct"] = pred_op == gt_op

    # --- Step E: Digit reading ---
    # Use detector-derived context (override_ctx) to match the keys the encoder
    # actually used — GT positions/abacus differ from detector predictions.
    arith = model.state
    read_vals = []
    digit_read_details: list[dict] = []  # per-operand details

    # Also dump raw encoder_logits keys for debugging
    el_keys = sorted(arith.encoder_logits.get(0, {}).keys()) if arith.encoder_logits else []
    result["encoder_logits_keys"] = el_keys

    det_n_op = override_ctx["num_operands"] if override_ctx else 0
    det_positions = override_ctx["input_positions"] if override_ctx else []
    det_abacus = override_ctx["input_abacus"] if override_ctx else []

    for oi in range(n_op):
        start = oi * MAX_DIGITS_PER_OPERAND
        operand_details: list[dict] = []
        digits_read = []
        val_str = f"{sample['input_vals'][oi]:0{MAX_DIGITS_PER_OPERAND}d}"
        for di in range(MAX_DIGITS_PER_OPERAND):
            j = start + di
            # Use detector-derived positions/abacus (what the encoder actually used)
            if j < len(det_positions):
                p = det_positions[j]
                ab = det_abacus[j]
            else:
                p, ab = -1, 0
            # Also get GT position for comparison
            gt_p = int(input_pos[j].item()) if j < input_pos.size(0) else -1
            gt_ab = int(input_ab[j].item()) if j < input_ab.size(0) else 0

            if p >= 0 and 0 in arith.encoder_logits and (p * 1000 + ab) in arith.encoder_logits[0]:
                logits = arith.encoder_logits[0][p * 1000 + ab]
                pred_digit = int(logits.argmax().item())
                conf = F.softmax(logits, dim=-1).max().item()
                gt_digit = int(val_str[di])
                operand_details.append({
                    "pos": p, "abacus": ab, "gt_pos": gt_p, "gt_abacus": gt_ab,
                    "pred": pred_digit, "gt": gt_digit,
                    "correct": pred_digit == gt_digit,
                    "confidence": conf,
                })
                digits_read.append(pred_digit)
            elif gt_p >= 0:
                # Detector position didn't match — record mismatch
                gt_digit = int(val_str[di])
                operand_details.append({
                    "pos": p, "abacus": ab, "gt_pos": gt_p, "gt_abacus": gt_ab,
                    "pred": -1, "gt": gt_digit,
                    "correct": False, "confidence": 0.0,
                    "note": "key_mismatch",
                })
        if digits_read:
            read_vals.append(digits_to_number(digits_read))
        else:
            read_vals.append(-1)
        digit_read_details.append(operand_details)

    result["read_vals"] = read_vals
    result["digit_read_details"] = digit_read_details

    # Per-operand digit accuracy
    for oi, details in enumerate(digit_read_details):
        key = "a" if oi == 0 else "b"
        correct = sum(1 for d in details if d["correct"])
        total = sum(1 for d in details if d.get("pred", -1) >= 0)
        result[f"digit_correct_{key}"] = correct
        result[f"digit_total_{key}"] = total

    # --- Step E2: Check actual expression_ops in state ---
    state_expr_ops = arith.expression_ops.get(0, None)
    if state_expr_ops is not None:
        result["state_expression_ops"] = state_expr_ops.tolist() if hasattr(state_expr_ops, 'tolist') else list(state_expr_ops)
        result["state_op_code"] = int(state_expr_ops[0, 0].item()) if state_expr_ops.dim() >= 2 else int(state_expr_ops[0].item())
    else:
        result["state_expression_ops"] = None
        result["state_op_code"] = -1
    result["state_n_operands"] = arith.n_operands.get(0, -1)
    result["state_n_ops"] = arith.n_ops.get(0, -1)

    # --- Step F: Program output ---
    out_digits = arith.output_digits.get(0, [])
    result["program_digits"] = out_digits
    result["program_correct"] = out_digits[:len(result["expected_digits"])] == result["expected_digits"]

    # --- Step G: Autoregressive generation ---
    first_result = next((p for p in sample["result_positions"] if p >= 0), len(sample["input_ids"]))
    sequence = list(sample["input_ids"][:first_result])
    num_result_tokens = sample["num_result_tokens"]
    generated: list[int] = []

    for step in range(num_result_tokens):
        gen_batch = _build_synth_gen_batch(tokenizer, [sample], [sequence])
        gen_batch = move_batch(gen_batch, device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            logits = model(gen_batch).logits.detach().float().cpu()
        cl = int(gen_batch["attention_mask"].sum(dim=1)[0].item())
        nt = int(torch.argmax(logits[0, cl - 1]).item())
        sequence.append(nt)
        generated.append(nt)

    pred_text = tokenizer.decode(generated)
    pred_digits = [int(c) for c in pred_text if c.isdigit()]
    expected = result["expected_digits"]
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
        if result["role_total"] > 0 and result["role_correct"] < result["role_total"]:
            result["error_category"] = "role_misclass"
        elif result["n_digit_groups"] != 2:
            result["error_category"] = "grouping_error"
        elif not result["op_correct"]:
            result["error_category"] = "op_misclass"
        elif any(
            not d["correct"]
            for details in digit_read_details
            for d in details
        ):
            result["error_category"] = "digit_read_error"
        elif not result["program_correct"]:
            result["error_category"] = "program_error"
        else:
            result["error_category"] = "gen_wrong"
    else:
        result["error_category"] = None

    # Decoded text for display
    result["text"] = tokenizer.decode([t for t in sample["input_ids"] if t != tokenizer.pad_token_id])

    return result


def aggregate_diagnostics(results: list[dict], label: str) -> dict[str, Any]:
    """Compute per-group statistics."""
    n = len(results)
    if n == 0:
        return {"label": label, "n": 0}

    stats: dict[str, Any] = {"label": label, "n": n}

    # Role accuracy
    role_c = sum(r["role_correct"] for r in results)
    role_t = sum(r["role_total"] for r in results)
    stats["role_accuracy"] = role_c / max(role_t, 1)

    role_ca = sum(r["role_correct_a"] for r in results)
    role_ta = sum(r["role_total_a"] for r in results)
    stats["role_accuracy_a"] = role_ca / max(role_ta, 1)

    role_cb = sum(r["role_correct_b"] for r in results)
    role_tb = sum(r["role_total_b"] for r in results)
    stats["role_accuracy_b"] = role_cb / max(role_tb, 1)

    lz_c = sum(r["leading_zero_correct"] for r in results)
    lz_t = sum(r["leading_zero_total"] for r in results)
    stats["leading_zero_accuracy"] = lz_c / max(lz_t, 1)
    stats["leading_zero_total"] = lz_t

    # Grouping
    from collections import Counter
    group_counts = Counter(r["n_digit_groups"] for r in results)
    stats["group_distribution"] = dict(sorted(group_counts.items()))
    stats["correct_2_groups"] = sum(1 for r in results if r["n_digit_groups"] == 2) / n

    # Op classification
    stats["op_accuracy"] = sum(1 for r in results if r["op_correct"]) / n

    # Digit reading per operand
    for key in ["a", "b"]:
        dc = sum(r.get(f"digit_correct_{key}", 0) for r in results)
        dt = sum(r.get(f"digit_total_{key}", 0) for r in results)
        stats[f"digit_read_{key}"] = dc / max(dt, 1)

    # Program output
    stats["program_exact"] = sum(1 for r in results if r.get("program_correct", False)) / n

    # Generation
    stats["gen_exact"] = sum(1 for r in results if r.get("gen_exact", False)) / n
    gen_dc = sum(r.get("gen_digit_correct", 0) for r in results)
    gen_dt = sum(r.get("gen_digit_total", 0) for r in results)
    stats["gen_digit_accuracy"] = gen_dc / max(gen_dt, 1)

    # Error attribution for failures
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
    mul_train: dict, mul_novel: dict, add_train: dict, add_novel: dict,
    mul_train_results: list[dict], mul_novel_results: list[dict],
) -> None:
    """Print side-by-side comparison."""
    print("\n" + "=" * 80)
    print("MUL WORD PROBLEM DIAGNOSTIC REPORT")
    print("=" * 80)

    groups = [
        ("MUL-train", mul_train),
        ("MUL-novel", mul_novel),
        ("ADD-train", add_train),
        ("ADD-novel", add_novel),
    ]

    # Header
    header = f"{'Metric':<30}"
    for label, _ in groups:
        header += f"  {label:>10}"
    print(header)
    print("-" * 80)

    metrics = [
        ("gen_exact", "Generation exact match"),
        ("gen_digit_accuracy", "Generation digit accuracy"),
        ("program_exact", "Program exact match"),
        ("role_accuracy", "Role accuracy (all digits)"),
        ("role_accuracy_a", "  Role accuracy operand A"),
        ("role_accuracy_b", "  Role accuracy operand B"),
        ("leading_zero_accuracy", "  Leading zero accuracy"),
        ("correct_2_groups", "Correct 2 groups"),
        ("op_accuracy", "Op classification accuracy"),
        ("digit_read_a", "Digit read accuracy (A)"),
        ("digit_read_b", "Digit read accuracy (B)"),
    ]

    for key, label in metrics:
        row = f"{label:<30}"
        for _, stats in groups:
            val = stats.get(key, 0)
            row += f"  {val:>10.1%}"
        print(row)

    # Group distribution
    print(f"\n{'Group distribution':<30}", end="")
    for _, stats in groups:
        dist = stats.get("group_distribution", {})
        dist_str = " ".join(f"{k}:{v}" for k, v in dist.items())
        print(f"  {dist_str:>10}", end="")
    print()

    # Leading zeros count
    print(f"{'Leading zero positions':<30}", end="")
    for _, stats in groups:
        print(f"  {stats.get('leading_zero_total', 0):>10}", end="")
    print()

    # Error attribution for MUL
    print("\n--- Error Attribution (fraction of failures) ---")
    for label, stats in [("MUL-train", mul_train), ("MUL-novel", mul_novel)]:
        print(f"\n  {label} ({stats.get('n_failures', 0)} failures / {stats.get('n', 0)} total):")
        for cat, frac in stats.get("error_attribution", {}).items():
            print(f"    {cat:<25} {frac:.1%}")

    # Detailed failure examples
    all_mul_failures = [
        r for r in (mul_train_results + mul_novel_results)
        if not r.get("gen_exact", False)
    ]
    print(f"\n--- First 10 MUL failure details ({len(all_mul_failures)} total) ---")
    for i, r in enumerate(all_mul_failures[:10]):
        print(f"\n  [{i+1}] {r['input_vals'][0]} * {r['input_vals'][1]} = {r['output_val']}")
        print(f"      Error: {r.get('error_category', '?')}")
        print(f"      Digit groups: {r['n_digit_groups']}, sizes: {r['group_sizes']}")
        print(f"      Role acc: {r['role_correct']}/{r['role_total']}"
              f" (A: {r['role_correct_a']}/{r['role_total_a']},"
              f" B: {r['role_correct_b']}/{r['role_total_b']})")
        print(f"      Leading zeros: {r['leading_zero_correct']}/{r['leading_zero_total']}")
        print(f"      Op pred: {r['pred_op']} (gt: {r['op']}), correct: {r['op_correct']}"
              f"  | state_op_code: {r.get('state_op_code', '?')}"
              f" state_n_ops: {r.get('state_n_ops', '?')}")
        print(f"      Read vals: {r['read_vals']} (gt: {r['input_vals']})")
        print(f"      Program digits: {r.get('program_digits', [])} | expected: {r['expected_digits']}")
        print(f"      Gen digits:     {r.get('gen_digits', [])} | expected: {r['expected_digits']}")

        # Per-digit details for both operands
        for oi, op_label in enumerate(["A", "B"]):
            if oi < len(r["digit_read_details"]):
                details = r["digit_read_details"][oi]
                if details:
                    print(f"      Operand {op_label} digit details:")
                    for d in details:
                        mark = "OK" if d["correct"] else "WRONG"
                        note = f" ({d['note']})" if "note" in d else ""
                        print(f"        det_pos={d['pos']} det_ab={d['abacus']} | gt_pos={d.get('gt_pos','?')} gt_ab={d.get('gt_abacus','?')}: pred={d['pred']} gt={d['gt']} conf={d['confidence']:.3f} [{mark}]{note}")

        # Truncated text
        text = r.get("text", "")
        if len(text) > 120:
            text = text[:120] + "..."
        print(f"      Text: {text}")


def main():
    setup_environment()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    encoder = GeneralArithmeticEncoder(tokenizer)

    # Load model
    early_layer = 4
    late_layer = 10
    base_model = ArithmeticHybridGPT2(early_layer=early_layer, late_layer=late_layer)
    checkpoint_path = MODELS_ROOT / "word_arithmetic" / "best.pt"
    print(f"Loading checkpoint: {checkpoint_path}")

    model = ArithmeticModel(base_model).to(device)
    model.load_checkpoint(checkpoint_path)
    model.set_digit_token_ids(
        [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
    )
    model.eval()

    N = 64  # samples per group

    # Generate samples
    groups = {
        "MUL-train": (OP_MUL, SYNTH_TRAIN_TEMPLATES, True, 7001),
        "MUL-novel": (OP_MUL, SYNTH_NOVEL_TEMPLATES, False, 7002),
        "ADD-train": (OP_ADD, SYNTH_TRAIN_TEMPLATES, True, 7003),
        "ADD-novel": (OP_ADD, SYNTH_NOVEL_TEMPLATES, False, 7004),
    }

    all_results: dict[str, list[dict]] = {}
    for group_name, (op, templates, training, seed) in groups.items():
        print(f"\nProbing {group_name} ({N} samples)...")
        rng = random.Random(seed)
        results = []
        for i in range(N):
            sample = build_synthetic_sample(
                encoder, rng, templates=templates, training=training,
                ops_allowed=[op],
            )
            diag = probe_sample(model, tokenizer, sample, device)
            results.append(diag)
            if (i + 1) % 16 == 0:
                exact = sum(1 for r in results if r.get("gen_exact", False))
                print(f"  {i+1}/{N}: exact={exact}/{i+1}")
        all_results[group_name] = results

    # Aggregate
    mul_train_stats = aggregate_diagnostics(all_results["MUL-train"], "MUL-train")
    mul_novel_stats = aggregate_diagnostics(all_results["MUL-novel"], "MUL-novel")
    add_train_stats = aggregate_diagnostics(all_results["ADD-train"], "ADD-train")
    add_novel_stats = aggregate_diagnostics(all_results["ADD-novel"], "ADD-novel")

    print_report(
        mul_train_stats, mul_novel_stats, add_train_stats, add_novel_stats,
        all_results["MUL-train"], all_results["MUL-novel"],
    )


if __name__ == "__main__":
    main()

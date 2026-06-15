"""
Diagnostic probe for multi-op word problem failures.

Traces every stage of the pipeline on multi-op samples to identify
where errors concentrate: operand detection, op classification,
AST/precedence mismatch, digit reading, result placement.
"""

import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast

from embedded_programs.constants import MODELS_ROOT, SEQ_LEN, DTYPE
from embedded_programs.data.arithmetic import (
    GeneralArithmeticEncoder,
    MAX_OPERANDS,
    MAX_DIGITS_PER_OPERAND,
    MAX_OPS,
    OUT_WIDTH,
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
    OP_NOP,
    _linearize_ops,
)
from embedded_programs.data.arithmetic_wp import (
    SYNTH_MULTI_TRAIN_TEMPLATES,
    SYNTH_MULTI_NOVEL_TEMPLATES,
    build_multi_op_synthetic_sample,
    collate_word_arithmetic,
    _build_multi_op_ast,
)
from embedded_programs.compiled_models.arithmetic.arithmetic import (
    parse_expression,
    evaluate_ast,
    BinOp,
    Num,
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


OP_NAMES = {OP_ADD: "ADD", OP_SUB: "SUB", OP_MUL: "MUL", OP_DIV: "DIV"}
OP_CHAR = {OP_ADD: '+', OP_SUB: '-', OP_MUL: '*', OP_DIV: '/'}


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _build_gen_batch(
    tokenizer: GPT2TokenizerFast,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    """Build generation batch — no GT metadata leaks."""
    max_len = max(len(s) for s in sequences)
    input_rows, attn_rows, label_rows, mask_rows = [], [], [], []
    for ex, seq in zip(examples, sequences):
        cur = len(seq)
        pad = max_len - cur
        input_rows.append(seq + [tokenizer.pad_token_id] * pad)
        attn_rows.append([1] * cur + [0] * pad)
        label_rows.append([-100] * max_len)
        mask_rows.append([0] * max_len)

    bs = len(examples)
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "program_mask": torch.tensor(mask_rows, dtype=torch.long),
        "is_general_arithmetic": torch.ones(bs, dtype=torch.bool),
        "input_positions": torch.full((bs, MAX_OPERANDS * MAX_DIGITS_PER_OPERAND), -1, dtype=torch.long),
        "input_abacus": torch.zeros((bs, MAX_OPERANDS * MAX_DIGITS_PER_OPERAND), dtype=torch.long),
        "prediction_positions": torch.full((bs, OUT_WIDTH), -1, dtype=torch.long),
        "expression_ops": torch.full((bs, MAX_OPS, 4), OP_NOP, dtype=torch.long),
        "num_operands": torch.zeros(bs, dtype=torch.long),
        "num_ops": torch.zeros(bs, dtype=torch.long),
        "operator_positions": torch.full((bs, MAX_OPS), -1, dtype=torch.long),
        "operator_types": torch.full((bs, MAX_OPS), -1, dtype=torch.long),
        "result_abacus": torch.zeros((bs, OUT_WIDTH), dtype=torch.long),
        "synth_op": torch.full((bs,), -1, dtype=torch.long),
        "synth_ops": torch.full((bs, MAX_OPS), -1, dtype=torch.long),
    }


def check_ast_mismatch(ops_list: list[int], n_operands: int) -> dict[str, Any]:
    """Compare left-associative AST (training) vs precedence AST (old inference).

    Returns dict with 'mismatch' flag and details.
    """
    # Left-associative (training)
    left_assoc_node = Num(0)
    for i, op_code in enumerate(ops_list):
        left_assoc_node = BinOp(OP_CHAR[op_code], left_assoc_node, Num(i + 1))
    left_assoc_lin = _linearize_ops(left_assoc_node, n_operands)

    # Precedence (old inference via parse_expression)
    expr_tokens = []
    for i in range(n_operands):
        expr_tokens.append(str(i))
        if i < len(ops_list):
            expr_tokens.append(OP_CHAR[ops_list[i]])
    prec_ast = parse_expression(expr_tokens)
    prec_lin = _linearize_ops(prec_ast, n_operands)

    mismatch = left_assoc_lin != prec_lin
    return {
        "mismatch": mismatch,
        "left_assoc_ops": left_assoc_lin,
        "precedence_ops": prec_lin,
    }


def probe_sample(
    model: ArithmeticModel,
    tokenizer: GPT2TokenizerFast,
    sample: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    """Run a single multi-op sample through the pipeline and extract diagnostics."""
    result: dict[str, Any] = {}

    ops_list = sample["synth_ops_list"]
    operand_vals = sample["input_vals"]
    n_operands = sample["num_operands"]
    result["ops_list"] = ops_list
    result["ops_str"] = " ".join(OP_NAMES.get(o, "?") for o in ops_list)
    result["operand_vals"] = operand_vals
    result["n_operands"] = n_operands
    result["expected_answer"] = sample["output_val"]

    # --- AST mismatch check ---
    ast_info = check_ast_mismatch(ops_list, n_operands)
    result["ast_mismatch"] = ast_info["mismatch"]

    # --- Forward pass with GT metadata for detector analysis ---
    batch = collate_word_arithmetic([sample])
    batch = move_batch(batch, device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        model(batch)

    hidden = model.state.early_hidden_states
    if hidden is None:
        result["error"] = "no_hidden_states"
        return result

    T = hidden.shape[1]

    # --- Detector analysis ---
    with torch.no_grad():
        role_logits, place_logits, op_logits = model.encoder.expression_detector(hidden)

    rl = role_logits.squeeze(0)
    pl = place_logits.squeeze(0)
    ol = op_logits.squeeze(0)

    # Count detected operand groups
    pred_roles = rl.argmax(-1)
    groups = []
    current = []
    for t in range(T):
        if pred_roles[t] == ROLE_DIGIT:
            current.append(t)
        else:
            if current:
                groups.append(current)
                current = []
    if current:
        groups.append(current)

    result["detected_n_groups"] = len(groups)
    result["detected_group_sizes"] = [len(g) for g in groups]
    result["operand_detection_error"] = (len(groups) != n_operands)

    # --- Op classification ---
    cls_hidden = model.state.classifier_hidden_states
    if cls_hidden is None:
        cls_hidden = hidden
    n_ops_needed = n_operands - 1
    attn = torch.zeros(1, T, dtype=torch.bool, device=device)
    seq_len = int(batch["attention_mask"][0].sum().item())
    attn[0, :min(seq_len, T)] = True
    non_digit_mask = (role_logits.argmax(-1) != ROLE_DIGIT) & attn

    with torch.no_grad():
        cls_logits = model.operation_classifier(cls_hidden.detach(), non_digit_mask, multi_op=True)
    pred_ops = cls_logits[0, :n_ops_needed].argmax(-1).tolist()

    result["pred_ops"] = pred_ops
    result["gt_ops"] = ops_list
    result["op_classification_error"] = (pred_ops != ops_list)
    result["pred_ops_str"] = " ".join(OP_NAMES.get(o, "?") for o in pred_ops)

    # --- Run generation (no GT) to get actual model output ---
    first_result = next((p for p in sample["result_positions"] if p >= 0), len(sample["input_ids"]))
    seq = list(sample["input_ids"][:first_result])
    num_result_tokens = sample["num_result_tokens"]

    generated = []
    for step in range(num_result_tokens):
        gen_batch = _build_gen_batch(tokenizer, [sample], [seq])
        gen_batch = move_batch(gen_batch, device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            logits = model(gen_batch).logits.detach().float().cpu()
        length = int(gen_batch["attention_mask"].sum(dim=1).item())
        nt = int(torch.argmax(logits[0, length - 1]).item())
        seq.append(nt)
        generated.append(nt)

    pred_text = tokenizer.decode(generated)
    pred_digits = [int(c) for c in pred_text if c.isdigit()]
    expected_digits = [d for d in sample["output_digits"] if d >= 0]

    if len(pred_digits) >= len(expected_digits):
        pred_digits = pred_digits[:len(expected_digits)]

    result["pred_digits"] = pred_digits
    result["expected_digits"] = expected_digits
    result["exact_match"] = (pred_digits == expected_digits)

    digit_correct = sum(p == e for p, e in zip(pred_digits, expected_digits))
    result["digit_accuracy"] = digit_correct / max(len(expected_digits), 1)

    # --- Categorize error type ---
    errors = []
    if result["operand_detection_error"]:
        errors.append("operand_detection")
    if result["op_classification_error"]:
        errors.append("op_classification")
    if result["ast_mismatch"]:
        errors.append("ast_precedence_mismatch")
    if not result["exact_match"] and not errors:
        errors.append("other")
    result["error_categories"] = errors

    return result


def run_probe(
    model: ArithmeticModel,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    templates: list,
    label: str,
    n_per_template: int = 20,
    seed: int = 42,
):
    """Run probe on all templates and print summary."""
    print(f"\n{'='*80}")
    print(f"  {label}")
    print(f"{'='*80}")

    encoder = GeneralArithmeticEncoder(tokenizer)
    rng = random.Random(seed)

    # Group templates by ops signature
    template_groups: dict[str, list[int]] = defaultdict(list)
    for ti, (ops, _) in enumerate(templates):
        key = " ".join(OP_NAMES.get(o, "?") for o in ops)
        template_groups[key].append(ti)

    all_results = []
    error_counts = defaultdict(int)
    total = 0
    exact_total = 0

    per_ops_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "exact": 0, "mismatch": 0})

    for ops_key, template_indices in sorted(template_groups.items()):
        for ti in template_indices:
            ops_list, segments = templates[ti]
            for _ in range(n_per_template):
                sample = build_multi_op_synthetic_sample(
                    encoder, rng, templates=[templates[ti]], training=False
                )
                # Store ops_list for analysis
                sample["synth_ops_list"] = ops_list

                r = probe_sample(model, tokenizer, sample, device)
                all_results.append(r)
                total += 1
                if r.get("exact_match", False):
                    exact_total += 1

                for err in r.get("error_categories", []):
                    error_counts[err] += 1

                stats = per_ops_stats[ops_key]
                stats["total"] += 1
                if r.get("exact_match", False):
                    stats["exact"] += 1
                if r.get("ast_mismatch", False):
                    stats["mismatch"] += 1

    # --- Summary ---
    print(f"\nOverall: {exact_total}/{total} exact ({100*exact_total/max(total,1):.1f}%)\n")

    print("Error breakdown:")
    for err, cnt in sorted(error_counts.items(), key=lambda x: -x[1]):
        print(f"  {err:30s}: {cnt:4d} ({100*cnt/max(total,1):.1f}%)")

    print(f"\nPer ops-signature:")
    print(f"  {'Ops':25s} {'Total':>6s} {'Exact':>6s} {'Acc%':>6s} {'Mismatch':>9s}")
    print(f"  {'-'*25} {'-'*6} {'-'*6} {'-'*6} {'-'*9}")
    for ops_key in sorted(per_ops_stats.keys()):
        s = per_ops_stats[ops_key]
        acc = 100 * s["exact"] / max(s["total"], 1)
        print(f"  {ops_key:25s} {s['total']:6d} {s['exact']:6d} {acc:5.1f}% {s['mismatch']:9d}")

    # Show a few failure examples
    failures = [r for r in all_results if not r.get("exact_match", False)]
    if failures:
        print(f"\n--- Sample failures (showing up to 10) ---")
        for r in failures[:10]:
            print(f"  Ops: {r['ops_str']}  Operands: {r['operand_vals']}  "
                  f"Expected: {r['expected_answer']}  "
                  f"Pred digits: {r['pred_digits']}  "
                  f"Errors: {r['error_categories']}")
            if r.get("ast_mismatch"):
                print(f"    AST mismatch! left-assoc != precedence")
            if r.get("op_classification_error"):
                print(f"    Op pred: {r['pred_ops_str']}  GT: {r['ops_str']}")

    return all_results


def main():
    setup_environment()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()

    early_layer = 4
    late_layer = 10
    base_model = ArithmeticHybridGPT2(early_layer=early_layer, late_layer=late_layer)
    ckpt_path = Path(MODELS_ROOT) / "word_arithmetic" / "best.pt"
    print(f"Loading checkpoint: {ckpt_path}")

    model = ArithmeticModel(base_model).to(device)
    model.load_checkpoint(ckpt_path)
    model.set_digit_token_ids(
        [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
    )
    model.eval()

    # Probe training templates
    run_probe(model, tokenizer, device, SYNTH_MULTI_TRAIN_TEMPLATES, "MULTI-OP TRAIN TEMPLATES", n_per_template=10)

    # Probe novel templates
    run_probe(model, tokenizer, device, SYNTH_MULTI_NOVEL_TEMPLATES, "MULTI-OP NOVEL TEMPLATES", n_per_template=10)


if __name__ == "__main__":
    main()

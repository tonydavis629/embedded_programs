"""
ASDIV benchmark evaluation for word arithmetic model.

Downloads and parses the ASDiv dataset (Miao et al., 2020), filters to
problems with operands in range, constructs samples, runs through the model,
and reports accuracy per-operation and per-split (single-op vs multi-op).

Usage:
    uv run python scripts/eval/eval_asdiv.py [--checkpoint PATH] [--max-examples N]
"""

import argparse
import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from transformers import GPT2TokenizerFast

from embedded_programs.compiled_models.arithmetic.arithmetic import (
    BinOp,
    Num,
    compile_and_run,
    evaluate_ast,
    parse_expression,
)
from embedded_programs.constants import MODELS_ROOT, SEQ_LEN, DTYPE
from embedded_programs.data.arithmetic import (
    GeneralArithmeticEncoder,
    InferenceContextParser,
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
from embedded_programs.data.arithmetic_wp import OP_CHAR
from embedded_programs.embeddings.abacus import compute_abacus_positions
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2
from embedded_programs.models.arithmetic.arithmetic_model import ArithmeticModel
from embedded_programs.runtime import setup_environment, load_tokenizer

ASDIV_URL = "https://raw.githubusercontent.com/chaoss-study/ASDiv/master/ASDiv.xml"
ASDIV_CACHE = Path("/home/data/datasets/asdiv/ASDiv.xml")

EVAL_BATCH_SIZE = 32

OP_NAMES = {OP_ADD: "ADD", OP_SUB: "SUB", OP_MUL: "MUL", OP_DIV: "DIV"}
FORMULA_OP_MAP = {"+": OP_ADD, "-": OP_SUB, "*": OP_MUL, "/": OP_DIV}


def download_asdiv() -> Path:
    """Download ASDiv XML if not cached."""
    if ASDIV_CACHE.exists():
        return ASDIV_CACHE
    ASDIV_CACHE.parent.mkdir(parents=True, exist_ok=True)
    import urllib.request
    print(f"Downloading ASDiv from {ASDIV_URL}...")
    urllib.request.urlretrieve(ASDIV_URL, ASDIV_CACHE)
    print(f"Saved to {ASDIV_CACHE}")
    return ASDIV_CACHE


def parse_asdiv(xml_path: Path) -> list[dict[str, Any]]:
    """Parse ASDiv XML into a list of problem records."""
    tree = ET.parse(xml_path)
    root = tree.getroot()
    problems = []
    for prob in root.iter("Problem"):
        pid = prob.get("ID", "")
        body = (prob.findtext("Body") or "").strip()
        question = (prob.findtext("Question") or "").strip()
        formula = (prob.findtext("Formula") or "").strip()
        answer = (prob.findtext("Answer") or "").strip()
        solution_type = (prob.findtext("Solution-Type") or "").strip()
        grade = (prob.findtext("Grade") or "").strip()

        problems.append({
            "id": pid,
            "body": body,
            "question": question,
            "text": f"{body} {question}",
            "formula": formula,
            "answer": answer,
            "solution_type": solution_type,
            "grade": grade,
        })
    return problems


def parse_formula(formula: str) -> tuple[list[int], list[float]] | None:
    """Parse ASDiv formula like '35+27' or '12*3+5' into ops and operands.

    Returns (ops_list, operand_values) or None if unparseable.
    """
    # Tokenize: split on operators while keeping them
    tokens = re.split(r'([+\-*/])', formula.strip())
    tokens = [t.strip() for t in tokens if t.strip()]

    if len(tokens) < 3 or len(tokens) % 2 == 0:
        return None

    operands = []
    ops = []
    for i, tok in enumerate(tokens):
        if i % 2 == 0:
            try:
                operands.append(float(tok))
            except ValueError:
                return None
        else:
            if tok not in FORMULA_OP_MAP:
                return None
            ops.append(FORMULA_OP_MAP[tok])

    return ops, operands


def extract_numbers_from_text(text: str) -> list[float]:
    """Extract all numbers from problem text."""
    return [float(m) for m in re.findall(r'\b\d+(?:\.\d+)?\b', text)]


def is_in_range(operands: list[float], result: float) -> bool:
    """Check if all operands and result are in our model's range."""
    for v in operands:
        if v != int(v) or v < 0 or v >= 10**MAX_DIGITS_PER_OPERAND:
            return False
    if result != int(result) or result < 0 or result >= 10**OUT_WIDTH:
        return False
    if len(operands) > MAX_OPERANDS:
        return False
    return True


def build_asdiv_sample(
    encoder: GeneralArithmeticEncoder,
    text: str,
    operands: list[int],
    ops: list[int],
    result_int: int,
    training: bool = False,
) -> dict[str, Any] | None:
    """Build a sample from an ASDIV problem by locating operands in text.

    Finds the surface forms of operands in the text, replaces them with
    spaced-digit format, and constructs the full sample dict.
    """
    import random as _random
    rng = _random.Random(hash(text) & 0xFFFFFFFF)
    n_operands = len(operands)

    # Build text segments by finding operand positions
    # Strategy: find each operand number in the text, replace with digit placeholder
    segments: list[str] = []
    operand_order: list[int] = []
    remaining = text
    used_positions: set[int] = set()

    # Find positions of each operand in text
    positions: list[tuple[int, int, int]] = []  # (start, end, operand_idx)
    for oi, val in enumerate(operands):
        pattern = rf'\b{val}\b'
        for m in re.finditer(pattern, text):
            if m.start() not in used_positions:
                positions.append((m.start(), m.end(), oi))
                used_positions.add(m.start())
                break
        else:
            # Operand not found in text — can't build sample
            return None

    # Sort by position in text
    positions.sort(key=lambda x: x[0])

    # Build segments between operands
    prev_end = 0
    for start, end, oi in positions:
        segments.append(text[prev_end:start])
        operand_order.append(oi)
        prev_end = end

    # Add segment before result and after result
    # We append a standardized "The answer is {result}." ending
    segments.append(text[prev_end:] + " The answer is ")
    segments.append(" .")

    # Now we have: seg[0] op_ordered[0] seg[1] op_ordered[1] ... seg[N] result seg[N+1]
    # Reorder operands to match text order
    ordered_operands = [operands[oi] for oi in operand_order]

    # Build left-associative AST matching the formula order (not text order)
    # We need to figure out the mapping from formula order to text order
    # For simplicity, build the AST from the ops and operands in formula order
    from embedded_programs.data.arithmetic_wp import _build_multi_op_ast
    ast = _build_multi_op_ast(ops, operands)

    # Format digits
    operand_strs = [f"{v:0{MAX_DIGITS_PER_OPERAND}d}" for v in ordered_operands]
    result_str = f"{result_int:0{OUT_WIDTH}d}"

    seg_ids_list = [encoder.encode_segment(s) for s in segments]
    digit_groups = []
    for oi, op_str in enumerate(operand_strs):
        leading_space = not seg_ids_list[oi]
        ids, local_pos = encoder.encode_digits(op_str, leading_space=leading_space)
        digit_groups.append((ids, local_pos))

    r_leading = not seg_ids_list[n_operands]
    r_ids, r_local_pos = encoder.encode_digits(result_str, leading_space=r_leading)

    # Assemble tokens
    token_ids: list[int] = []
    offsets: list[int] = []
    for oi in range(n_operands):
        token_ids.extend(seg_ids_list[oi])
        offsets.append(len(token_ids))
        token_ids.extend(digit_groups[oi][0])

    token_ids.extend(seg_ids_list[n_operands])
    r_offset = len(token_ids)
    token_ids.extend(r_ids)
    token_ids.extend(seg_ids_list[n_operands + 1])

    # input_positions — map from text-order to formula-order for the expression
    # Since the AST uses formula order, we need input_positions for formula-order operands
    # but the digits in the token stream are in text order.
    # We remap: for each formula-order operand i, find its text-order index.
    formula_to_text = {}
    for text_idx, formula_idx in enumerate(operand_order):
        formula_to_text[formula_idx] = text_idx

    input_positions = [-1] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
    input_abacus = [0] * (MAX_OPERANDS * MAX_DIGITS_PER_OPERAND)
    input_vals = [-1] * MAX_OPERANDS

    for formula_oi in range(n_operands):
        text_oi = formula_to_text.get(formula_oi)
        if text_oi is None:
            return None
        input_vals[formula_oi] = operands[formula_oi]
        local_pos = digit_groups[text_oi][1]
        offset = offsets[text_oi]
        digit_pos_list = [p + offset for p in local_pos]
        abacus = compute_abacus_positions(
            list(range(len(digit_pos_list))), len(digit_pos_list),
            training=training, rng=rng,
        )
        for di, (pos, ab_val) in enumerate(zip(digit_pos_list, abacus)):
            slot = formula_oi * MAX_DIGITS_PER_OPERAND + di
            if slot < len(input_positions):
                input_positions[slot] = pos
                input_abacus[slot] = ab_val

    # Result positions
    r_digit_token_positions = [p + r_offset for p in r_local_pos]
    result_positions = r_digit_token_positions
    result_token_ids_list = [token_ids[pos] for pos in result_positions]
    prediction_positions = [result_positions[0] - 1] + result_positions[:-1]
    program_mask = [0] * len(token_ids)
    for pos in prediction_positions:
        if 0 <= pos < len(token_ids):
            program_mask[pos] = 1

    token_ids.append(encoder.tokenizer.eos_token_id)
    attention_mask = [1] * len(token_ids)
    labels = list(token_ids)
    program_mask.append(0)

    if len(token_ids) > SEQ_LEN:
        return None  # too long

    pad = SEQ_LEN - len(token_ids)
    input_ids = token_ids + [encoder.tokenizer.pad_token_id] * pad
    attention_mask = attention_mask + [0] * pad
    labels = labels + [-100] * pad
    program_mask = program_mask + [0] * pad

    result_positions_padded = result_positions + [-1] * (OUT_WIDTH - len(result_positions))
    result_token_ids_padded = result_token_ids_list + [-1] * (OUT_WIDTH - len(result_token_ids_list))
    prediction_positions_padded = prediction_positions + [-1] * (OUT_WIDTH - len(prediction_positions))

    linearized = _linearize_ops(ast, n_operands)
    expression_ops = []
    for op_c, left_idx, right_idx, target_idx in linearized:
        expression_ops.append([op_c, left_idx, right_idx, target_idx])
    while len(expression_ops) < MAX_OPS:
        expression_ops.append([OP_NOP, -1, -1, -1])

    wp_ops = list(ops) + [-1] * (MAX_OPS - len(ops))

    output_digits = [int(c) for c in result_str]
    while len(output_digits) < OUT_WIDTH:
        output_digits = [-1] * (OUT_WIDTH - len(output_digits)) + output_digits

    r_abacus = compute_abacus_positions(
        list(range(OUT_WIDTH)), OUT_WIDTH, training=training, rng=rng,
    )

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": program_mask,
        "input_positions": input_positions,
        "input_abacus": input_abacus,
        "input_vals": input_vals,
        "expression_ops": expression_ops,
        "num_operands": n_operands,
        "num_ops": len(linearized),
        "result_positions": result_positions_padded,
        "prediction_positions": prediction_positions_padded,
        "result_token_ids": result_token_ids_padded,
        "num_result_tokens": len(result_positions),
        "output_digits": output_digits,
        "output_val": result_int,
        "result_abacus": r_abacus,
        "operator_positions": [-1] * MAX_OPS,
        "operator_types": [-1] * MAX_OPS,
        "is_general_arithmetic": 1,
        "synth_op": ops[0] if len(ops) == 1 else -1,
        "synth_ops": wp_ops,
    }


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def build_gen_batch(
    tokenizer: GPT2TokenizerFast,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    """Build generation batch from ASDIV samples — no GT metadata.

    Only provides input_ids, attention_mask, and is_general_arithmetic=True.
    The detector + classifier + result predictor handle everything from hidden states.
    """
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


@torch.no_grad()
def evaluate_batch(
    model: torch.nn.Module,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    pending: list[dict[str, Any]],
) -> list[bool]:
    """Evaluate a batch of ASDIV samples, return per-sample exact match."""
    num_result_tokens = max(e["num_result_tokens"] for e in pending)
    sequences = []
    for e in pending:
        first_result = next((p for p in e["result_positions"] if p >= 0), len(e["input_ids"]))
        sequences.append(list(e["input_ids"][:first_result]))

    generated: list[list[int]] = [[] for _ in pending]

    for step in range(num_result_tokens):
        batch = build_gen_batch(tokenizer, pending, sequences)
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            logits = model(batch).logits.detach().float().cpu()
        lengths = batch["attention_mask"].sum(dim=1).cpu().tolist()
        for ri, cl in enumerate(lengths):
            nt = int(torch.argmax(logits[ri, cl - 1]).item())
            sequences[ri].append(nt)
            generated[ri].append(nt)

    results = []
    for ri, ex in enumerate(pending):
        pred_text = tokenizer.decode(generated[ri])
        pred_digits = [int(c) for c in pred_text if c.isdigit()]
        expected_digits = [d for d in ex["output_digits"] if d >= 0]
        if len(pred_digits) >= len(expected_digits):
            pred_digits = pred_digits[:len(expected_digits)]
        else:
            pred_digits = pred_digits + [-1] * (len(expected_digits) - len(pred_digits))
        results.append(pred_digits == expected_digits)

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate on ASDiv benchmark")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Path to word_arithmetic checkpoint (default: best.pt)")
    parser.add_argument("--max-examples", type=int, default=0,
                        help="Max examples to evaluate (0=all)")
    parser.add_argument("--early-layer", type=int, default=4)
    parser.add_argument("--late-layer", type=int, default=10)
    parser.add_argument("--classifier-layer", type=int, default=6)
    args = parser.parse_args()

    setup_environment()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    encoder = GeneralArithmeticEncoder(tokenizer)

    # Download and parse ASDIV
    xml_path = download_asdiv()
    problems = parse_asdiv(xml_path)
    print(f"Loaded {len(problems)} ASDiv problems")

    # Filter and build samples
    samples: list[tuple[dict[str, Any], dict[str, Any]]] = []  # (sample, problem_info)
    skipped = {"no_formula": 0, "non_integer": 0, "out_of_range": 0, "operand_not_found": 0, "too_long": 0}

    for prob in problems:
        parsed = parse_formula(prob["formula"])
        if parsed is None:
            skipped["no_formula"] += 1
            continue

        ops, operand_floats = parsed
        # Check all integer
        if not all(v == int(v) for v in operand_floats):
            skipped["non_integer"] += 1
            continue

        operands = [int(v) for v in operand_floats]

        # Compute expected result
        from embedded_programs.data.arithmetic_wp import _build_multi_op_ast
        ast = _build_multi_op_ast(ops, operands)
        try:
            result = compile_and_run(ast)
        except Exception:
            skipped["non_integer"] += 1
            continue

        if not is_in_range(operand_floats, float(result)):
            skipped["out_of_range"] += 1
            continue

        sample = build_asdiv_sample(encoder, prob["text"], operands, ops, result)
        if sample is None:
            skipped["operand_not_found"] += 1
            continue

        info = {
            "id": prob["id"],
            "ops": ops,
            "n_ops": len(ops),
            "operands": operands,
            "result": result,
            "solution_type": prob["solution_type"],
            "grade": prob["grade"],
        }
        samples.append((sample, info))

        if args.max_examples and len(samples) >= args.max_examples:
            break

    print(f"\nUsable samples: {len(samples)}")
    print(f"Skipped: {json.dumps(skipped)}")

    single_op = [(s, i) for s, i in samples if i["n_ops"] == 1]
    multi_op = [(s, i) for s, i in samples if i["n_ops"] > 1]
    print(f"  Single-op: {len(single_op)}, Multi-op: {len(multi_op)}")

    # Load model
    checkpoint = args.checkpoint
    if checkpoint is None:
        checkpoint = str(MODELS_ROOT / "word_arithmetic" / "best.pt")
        if not Path(checkpoint).exists():
            checkpoint = str(MODELS_ROOT / "word_arithmetic" / "final.pt")
    print(f"\nLoading checkpoint: {checkpoint}")

    base_model = ArithmeticHybridGPT2(early_layer=args.early_layer, late_layer=args.late_layer)
    base_ckpt = MODELS_ROOT / "arithmetic" / "phase2_best.pt"
    if not base_ckpt.exists():
        base_ckpt = MODELS_ROOT / "arithmetic" / "phase2_final.pt"
    base_model.load_checkpoint(base_ckpt)

    model = ArithmeticModel(base_model, classifier_layer=args.classifier_layer).to(device)
    model.load_checkpoint(Path(checkpoint))
    model.set_digit_token_ids(
        [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
    )
    model.eval()

    # Evaluate
    print("\n" + "=" * 70)
    print("ASDIV EVALUATION")
    print("=" * 70)

    def eval_subset(subset: list[tuple[dict, dict]], label: str):
        if not subset:
            print(f"\n{label}: no examples")
            return {}

        correct = 0
        total = 0
        per_op: dict[str, dict[str, int]] = {}

        pending_samples = []
        pending_infos = []

        for sample, info in subset:
            pending_samples.append(sample)
            pending_infos.append(info)
            if len(pending_samples) == EVAL_BATCH_SIZE:
                results = evaluate_batch(model, tokenizer, device, pending_samples)
                for r, inf in zip(results, pending_infos):
                    total += 1
                    if r:
                        correct += 1
                    # Per-op tracking
                    op_key = "+".join(OP_NAMES.get(o, "?") for o in inf["ops"])
                    if op_key not in per_op:
                        per_op[op_key] = {"correct": 0, "total": 0}
                    per_op[op_key]["total"] += 1
                    if r:
                        per_op[op_key]["correct"] += 1
                pending_samples = []
                pending_infos = []

        if pending_samples:
            results = evaluate_batch(model, tokenizer, device, pending_samples)
            for r, inf in zip(results, pending_infos):
                total += 1
                if r:
                    correct += 1
                op_key = "+".join(OP_NAMES.get(o, "?") for o in inf["ops"])
                if op_key not in per_op:
                    per_op[op_key] = {"correct": 0, "total": 0}
                per_op[op_key]["total"] += 1
                if r:
                    per_op[op_key]["correct"] += 1

        acc = correct / max(total, 1)
        print(f"\n{label}: {correct}/{total} = {acc:.3f}")
        for op_key in sorted(per_op.keys()):
            d = per_op[op_key]
            op_acc = d["correct"] / max(d["total"], 1)
            print(f"  {op_key}: {d['correct']}/{d['total']} = {op_acc:.3f}")

        return {"accuracy": acc, "correct": correct, "total": total, "per_op": per_op}

    all_results = eval_subset(samples, "ALL")
    single_results = eval_subset(single_op, "SINGLE-OP")
    multi_results = eval_subset(multi_op, "MULTI-OP")

    # Save results
    output = {
        "all": {"accuracy": all_results.get("accuracy", 0), "total": all_results.get("total", 0)},
        "single_op": {"accuracy": single_results.get("accuracy", 0), "total": single_results.get("total", 0)},
        "multi_op": {"accuracy": multi_results.get("accuracy", 0), "total": multi_results.get("total", 0)},
        "skipped": skipped,
        "checkpoint": checkpoint,
    }
    print(f"\n{json.dumps(output, indent=2)}")


if __name__ == "__main__":
    main()

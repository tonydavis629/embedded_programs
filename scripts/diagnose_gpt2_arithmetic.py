"""
Comprehensive diagnostic for GPT-2 arithmetic failures.

Traces every stage of the pipeline for multi-op, single-op WP, and ASDIV
samples to identify exactly where and why failures occur.

For each sample reports:
  - Detector: operand groups found, digit values read
  - Classifier: predicted ops vs GT ops (per-slot)
  - Arithmetic: computed answer vs expected
  - Generation: predicted digits vs expected digits
  - Error category
"""

import random
import sys
from collections import defaultdict, Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast

from embedded_programs.constants import MODELS_ROOT, SEQ_LEN, DTYPE
from embedded_programs.data.arithmetic import (
    GeneralArithmeticEncoder,
    MAX_OPERANDS, MAX_DIGITS_PER_OPERAND, MAX_OPS, OUT_WIDTH,
    OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_NOP,
)
from embedded_programs.data.arithmetic_wp import (
    SYNTH_TRAIN_TEMPLATES, SYNTH_NOVEL_TEMPLATES,
    SYNTH_MULTI_TRAIN_TEMPLATES, SYNTH_MULTI_NOVEL_TEMPLATES,
    build_synthetic_sample, build_multi_op_synthetic_sample,
    build_asdiv_sample, collate_word_arithmetic,
)
from embedded_programs.data.word_problems import load_word_problem_records
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
    ROLE_DIGIT, extract_input_from_detector,
)
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2
from embedded_programs.models.arithmetic.arithmetic_model import ArithmeticModel
from embedded_programs.runtime import setup_environment, load_tokenizer

OP_NAMES = {OP_ADD: "ADD", OP_SUB: "SUB", OP_MUL: "MUL", OP_DIV: "DIV", -1: "?"}


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def _build_gen_batch(tokenizer, examples, sequences):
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


def generate_and_trace(model, tokenizer, sample, device):
    """Run generation on a single sample and return predicted digits + classifier info."""
    first_result = next((p for p in sample["result_positions"] if p >= 0), len(sample["input_ids"]))
    seq = list(sample["input_ids"][:first_result])
    num_result_tokens = sample["num_result_tokens"]

    generated = []
    classifier_preds = None

    for step in range(num_result_tokens):
        gen_batch = _build_gen_batch(tokenizer, [sample], [seq])
        gen_batch = move_batch(gen_batch, device)
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            logits = model(gen_batch).logits.detach().float().cpu()
        length = int(gen_batch["attention_mask"].sum(dim=1).item())
        nt = int(torch.argmax(logits[0, length - 1]).item())
        seq.append(nt)
        generated.append(nt)

        # Capture classifier prediction from first step
        if step == 0 and hasattr(model, 'state'):
            eh = model.state.early_hidden_states
            ch = model.state.classifier_hidden_states
            if eh is not None and ch is not None:
                T = ch.shape[1]
                with torch.no_grad():
                    rl, _, _ = model.encoder.expression_detector(eh)
                pr = rl.argmax(-1)
                attn = gen_batch["attention_mask"][:, :T].bool()
                ndm = (pr[:, :T] != ROLE_DIGIT) & attn
                # Count detected operand groups
                roles_1d = pr[0, :T]
                groups = []
                cur = []
                for t in range(T):
                    if roles_1d[t] == ROLE_DIGIT:
                        cur.append(t)
                    else:
                        if cur:
                            groups.append(cur)
                            cur = []
                if cur:
                    groups.append(cur)
                n_det = len(groups)

                # Multi-op prediction
                n_ops_needed = max(1, n_det - 1)
                with torch.no_grad():
                    if n_ops_needed == 1:
                        cls_logits = model.operation_classifier(ch, ndm, multi_op=False)
                        pred_op = int(cls_logits[0].argmax(-1).item())
                        classifier_preds = [pred_op]
                    else:
                        cls_logits = model.operation_classifier(ch, ndm, multi_op=True)
                        classifier_preds = cls_logits[0, :n_ops_needed].argmax(-1).tolist()

    pred_text = tokenizer.decode(generated)
    pred_digits = [int(c) for c in pred_text if c.isdigit()]
    expected_digits = [d for d in sample["output_digits"] if d >= 0]
    if len(pred_digits) >= len(expected_digits):
        pred_digits = pred_digits[:len(expected_digits)]

    return {
        "pred_digits": pred_digits,
        "expected_digits": expected_digits,
        "exact_match": pred_digits == expected_digits,
        "classifier_preds": classifier_preds,
        "n_detected_operands": n_det if classifier_preds else None,
    }


def diagnose_multi_op(model, tokenizer, device, encoder, templates, label, n_per=15, seed=42):
    """Diagnose multi-op failures per template."""
    rng = random.Random(seed)
    print(f"\n{'='*80}")
    print(f"  {label} ({len(templates)} templates, {n_per} samples each)")
    print(f"{'='*80}")

    total = 0
    exact_total = 0
    error_cats = Counter()

    for ti, tmpl in enumerate(templates):
        ops_list = tmpl[0]
        gt_str = "+".join(OP_NAMES[o] for o in ops_list)
        text_preview = tmpl[1][0][:35].strip()

        tmpl_exact = 0
        tmpl_total = 0
        tmpl_cls_correct = 0
        tmpl_det_correct = 0
        failure_examples = []

        for _ in range(n_per):
            sample = build_multi_op_synthetic_sample(encoder, rng, templates=[tmpl], training=False)
            result = generate_and_trace(model, tokenizer, sample, device)

            total += 1
            tmpl_total += 1
            if result["exact_match"]:
                exact_total += 1
                tmpl_exact += 1

            n_operands = sample["num_operands"]
            n_det = result.get("n_detected_operands")
            cls_preds = result.get("classifier_preds", [])
            cls_str = "+".join(OP_NAMES.get(p, "?") for p in cls_preds) if cls_preds else "?"

            det_ok = (n_det == n_operands) if n_det is not None else False
            cls_ok = (cls_preds == ops_list) if cls_preds else False
            if det_ok:
                tmpl_det_correct += 1
            if cls_ok:
                tmpl_cls_correct += 1

            if not result["exact_match"]:
                errors = []
                if not det_ok:
                    errors.append("det")
                if not cls_ok:
                    errors.append("cls")
                if det_ok and cls_ok:
                    errors.append("arith/decode")
                for e in errors:
                    error_cats[e] += 1

                if len(failure_examples) < 2:
                    vals = [v for v in sample["input_vals"] if v >= 0]
                    failure_examples.append({
                        "vals": vals,
                        "expected": sample["output_val"],
                        "pred": result["pred_digits"],
                        "cls": cls_str,
                        "n_det": n_det,
                    })

        acc = 100 * tmpl_exact / tmpl_total
        det_pct = 100 * tmpl_det_correct / tmpl_total
        cls_pct = 100 * tmpl_cls_correct / tmpl_total
        status = "OK" if acc >= 80 else "FAIL" if acc < 30 else "WEAK"
        print(f"  T{ti:2d} {status:4s} GT={gt_str:10s} exact={acc:5.1f}% det={det_pct:5.1f}% cls={cls_pct:5.1f}%  \"{text_preview}...\"")
        for fe in failure_examples:
            print(f"         vals={fe['vals']} expected={fe['expected']} pred={fe['pred']} cls={fe['cls']} det={fe['n_det']}")

    print(f"\n  Overall: {exact_total}/{total} = {100*exact_total/max(total,1):.1f}%")
    print(f"  Error categories: {dict(error_cats)}")


def diagnose_single_op(model, tokenizer, device, encoder, templates, label, n_per=10, seed=42):
    """Diagnose single-op WP failures per op type."""
    rng = random.Random(seed)
    print(f"\n{'='*80}")
    print(f"  {label}")
    print(f"{'='*80}")

    per_op = defaultdict(lambda: {"total": 0, "exact": 0, "failures": []})

    for _ in range(n_per * len(templates)):
        sample = build_synthetic_sample(encoder, rng, templates=templates, training=False)
        result = generate_and_trace(model, tokenizer, sample, device)

        op = sample.get("synth_op", -1)
        op_name = OP_NAMES.get(op, "?")
        per_op[op_name]["total"] += 1
        if result["exact_match"]:
            per_op[op_name]["exact"] += 1
        elif len(per_op[op_name]["failures"]) < 3:
            vals = [v for v in sample["input_vals"] if v >= 0]
            per_op[op_name]["failures"].append({
                "vals": vals, "expected": sample["output_val"],
                "pred": result["pred_digits"],
                "cls": result.get("classifier_preds"),
            })

    for op_name in ["ADD", "SUB", "MUL", "DIV"]:
        s = per_op[op_name]
        if s["total"] == 0:
            continue
        acc = 100 * s["exact"] / s["total"]
        print(f"  {op_name}: {s['exact']}/{s['total']} = {acc:.1f}%")
        for f in s["failures"]:
            print(f"    FAIL vals={f['vals']} expected={f['expected']} pred={f['pred']} cls={f['cls']}")


def diagnose_asdiv(model, tokenizer, device, encoder, records, label, n=50, seed=42):
    """Diagnose ASDIV failures."""
    rng = random.Random(seed)
    print(f"\n{'='*80}")
    print(f"  {label} ({len(records)} records, sampling {n})")
    print(f"{'='*80}")

    shuffled = list(records)
    rng.shuffle(shuffled)

    per_op = defaultdict(lambda: {"total": 0, "exact": 0, "failures": []})
    attempted = 0
    skipped = 0

    for record in shuffled:
        if attempted >= n:
            break
        sample = build_asdiv_sample(encoder, record, rng, training=False)
        if sample is None:
            skipped += 1
            continue
        attempted += 1

        result = generate_and_trace(model, tokenizer, sample, device)

        # Determine op from synth_ops
        wp_ops = sample.get("synth_ops", [-1] * MAX_OPS)
        ops_valid = [o for o in wp_ops if o >= 0]
        if len(ops_valid) == 1:
            op_name = OP_NAMES.get(ops_valid[0], "?")
        elif len(ops_valid) > 1:
            op_name = "+".join(OP_NAMES.get(o, "?") for o in ops_valid)
        else:
            op_name = OP_NAMES.get(sample.get("synth_op", -1), "?")

        per_op[op_name]["total"] += 1
        if result["exact_match"]:
            per_op[op_name]["exact"] += 1
        elif len(per_op[op_name]["failures"]) < 3:
            vals = [v for v in sample["input_vals"] if v >= 0]
            # Get text preview from the record
            question = record.get("question", "")[:60]
            per_op[op_name]["failures"].append({
                "vals": vals, "expected": sample["output_val"],
                "pred": result["pred_digits"],
                "cls": result.get("classifier_preds"),
                "q": question,
            })

    print(f"  Attempted: {attempted}, Skipped: {skipped}")
    for op_name in sorted(per_op.keys()):
        s = per_op[op_name]
        acc = 100 * s["exact"] / max(s["total"], 1)
        print(f"  {op_name}: {s['exact']}/{s['total']} = {acc:.1f}%")
        for f in s["failures"]:
            print(f"    FAIL vals={f['vals']} expected={f['expected']} pred={f['pred']} cls={f['cls']}")
            if f.get("q"):
                print(f"         \"{f['q']}...\"")


def main():
    setup_environment()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    encoder = GeneralArithmeticEncoder(tokenizer)

    base = ArithmeticHybridGPT2(early_layer=4, late_layer=10)
    ckpt = Path(MODELS_ROOT) / "gpt2_word_arithmetic" / "final.pt"
    print(f"Loading: {ckpt}")
    model = ArithmeticModel(base).to(device)
    model.load_checkpoint(ckpt)
    model.set_digit_token_ids(
        [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
    )
    model.eval()

    # 1. Multi-op train templates
    diagnose_multi_op(model, tokenizer, device, encoder,
                      SYNTH_MULTI_TRAIN_TEMPLATES, "MULTI-OP TRAIN")

    # 2. Multi-op novel templates
    diagnose_multi_op(model, tokenizer, device, encoder,
                      SYNTH_MULTI_NOVEL_TEMPLATES, "MULTI-OP NOVEL")

    # 3. Single-op synth novel (the synth_novel_exact=0.867 regression)
    diagnose_single_op(model, tokenizer, device, encoder,
                       SYNTH_NOVEL_TEMPLATES, "SINGLE-OP WP NOVEL")

    # 4. ASDIV val
    asdiv_val = load_word_problem_records("validation", datasets=["asdiv"])
    diagnose_asdiv(model, tokenizer, device, encoder,
                   asdiv_val, "ASDIV VALIDATION", n=80)


if __name__ == "__main__":
    main()

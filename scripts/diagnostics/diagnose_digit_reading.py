"""Deep-dive into why digit reading returns all zeros for multi-op word problems.

Traces the full pipeline: detector role predictions → operand grouping →
input_positions/input_abacus → digit classifier → read values.

Compares detector-identified positions against ground-truth positions to
identify whether the problem is:
  (a) Detector identifies wrong positions as DIGIT
  (b) Detector identifies correct positions but wrong place values
  (c) Digit classifier fails on correct positions
  (d) Positions map to non-digit tokens entirely
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from embedded_programs.constants import DTYPE
from embedded_programs.data.arithmetic import (
    GeneralArithmeticEncoder,
    MAX_OPERANDS,
    MAX_DIGITS_PER_OPERAND,
    MAX_OPS,
    OUT_WIDTH,
    OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_NOP,
)
from embedded_programs.data.arithmetic_wp import (
    SYNTH_MULTI_TRAIN_TEMPLATES,
    SYNTH_MULTI_NOVEL_TEMPLATES,
    build_multi_op_synthetic_sample,
)
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
    ROLE_DIGIT, ROLE_OPERATOR, ROLE_NONE,
    extract_input_from_detector,
)
from embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program import (
    digits_to_number,
)
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2
from embedded_programs.models.arithmetic.arithmetic_model import ArithmeticModel
from embedded_programs.runtime import load_tokenizer, setup_environment

OP_NAMES = {OP_ADD: "ADD", OP_SUB: "SUB", OP_MUL: "MUL", OP_DIV: "DIV", OP_NOP: "NOP"}
ROLE_NAMES = {0: "NONE", 1: "DIGIT", 2: "OP"}


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def make_single_batch(sample):
    batch = {}
    for k, v in sample.items():
        if isinstance(v, list):
            batch[k] = torch.tensor([v], dtype=torch.long)
        elif isinstance(v, int):
            if k == "is_general_arithmetic":
                batch[k] = torch.tensor([v], dtype=torch.bool)
            else:
                batch[k] = torch.tensor([v], dtype=torch.long)
        elif isinstance(v, torch.Tensor):
            batch[k] = v.unsqueeze(0)
    return batch


# ── Setup ──────────────────────────────────────────────────────────────
setup_environment()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = load_tokenizer()
digit_token_ids = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
arith_encoder = GeneralArithmeticEncoder(tokenizer)

print("Loading model...")
base_model = ArithmeticHybridGPT2(early_layer=4, late_layer=10)

ckpt_path = Path("/home/data/models/embedded_programs/gpt2_arithmetic/phase2_best.pt")
print(f"Loading checkpoint into base model first: {ckpt_path}")
base_model.load_checkpoint(ckpt_path)

model = ArithmeticModel(base_model, classifier_layer=6)
model.set_digit_token_ids(digit_token_ids)
model.to(device)
model.eval()

# Build digit token set for quick lookup
digit_token_set = set(digit_token_ids)
digit_token_to_int = {tid: d for d, tid in enumerate(digit_token_ids)}

# ── Generate samples ───────────────────────────────────────────────────
rng = random.Random(42)
samples = []
for i in range(10):
    templates = SYNTH_MULTI_TRAIN_TEMPLATES if i < 5 else SYNTH_MULTI_NOVEL_TEMPLATES
    label = f"multi_op_{'train' if i < 5 else 'novel'}_{i}"
    sample = build_multi_op_synthetic_sample(arith_encoder, rng, templates=templates, training=False)
    samples.append((label, sample))


for idx, (label, sample) in enumerate(samples):
    print(f"\n{'='*100}")
    print(f"SAMPLE {idx}: {label}")
    print(f"{'='*100}")

    input_ids = sample["input_ids"]
    seq_len = sum(1 for t in input_ids if t != tokenizer.pad_token_id)
    text = tokenizer.decode(input_ids[:seq_len])
    print(f"Text: {text[:200]}...")

    gt_input_vals = [v for v in sample["input_vals"] if v >= 0]
    gt_ops = [o for o in sample["synth_ops"] if o >= 0]
    expected_val = sample["output_val"]
    print(f"GT operands: {gt_input_vals}, GT ops: {[OP_NAMES[o] for o in gt_ops]}, Expected: {expected_val}")

    # Show GT input_positions
    gt_positions = sample["input_positions"]
    gt_abacus = sample["input_abacus"]
    print(f"\nGT input_positions (non-padding):")
    for slot_i in range(MAX_OPERANDS * MAX_DIGITS_PER_OPERAND):
        pos = gt_positions[slot_i]
        if pos < 0:
            continue
        ab = gt_abacus[slot_i]
        op_i = slot_i // MAX_DIGITS_PER_OPERAND
        dig_i = slot_i % MAX_DIGITS_PER_OPERAND
        tok = input_ids[pos]
        tok_str = tokenizer.decode([tok])
        is_digit_tok = tok in digit_token_set
        print(f"  operand[{op_i}].digit[{dig_i}]: pos={pos} abacus={ab} "
              f"token='{tok_str}' (id={tok}) is_digit_token={is_digit_tok}")

    # ── Run forward to get early_hidden_states ──
    batch = make_single_batch(sample)
    batch = move_batch(batch, device)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        model._cached_attn_mask = batch.get("attention_mask")
        model.base.encoder._op_classifier_hook = model._classify_operation
        _ = model.base(batch)
        model.base.encoder._op_classifier_hook = None
        model._cached_attn_mask = None

    early_hidden = model.state.early_hidden_states
    if early_hidden is None:
        print("  [No early_hidden_states captured]")
        continue

    # ── Run ExpressionDetector ──
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        role_logits, place_logits, op_logits = model.encoder.expression_detector(early_hidden)

    roles = role_logits[0].argmax(-1).cpu()      # (T,)
    places = place_logits[0].argmax(-1).cpu()     # (T,)
    ops_pred = op_logits[0].argmax(-1).cpu()      # (T,)
    role_probs = role_logits[0].softmax(-1).cpu() # (T, 3)

    # ── Show detector predictions at ALL positions with role != NONE ──
    print(f"\nDetector non-NONE predictions (first {seq_len} tokens):")
    det_digit_positions = []
    det_op_positions = []
    for t in range(seq_len):
        role = roles[t].item()
        if role == ROLE_NONE:
            continue
        tok = input_ids[t]
        tok_str = repr(tokenizer.decode([tok]))
        place = places[t].item()
        op = ops_pred[t].item()
        prob = role_probs[t, role].item()
        is_digit_tok = tok in digit_token_set
        extra = ""
        if role == ROLE_DIGIT:
            det_digit_positions.append(t)
            if is_digit_tok:
                extra = f" (actual digit: {digit_token_to_int[tok]})"
            else:
                extra = " ** NOT A DIGIT TOKEN **"
        elif role == ROLE_OPERATOR:
            det_op_positions.append(t)
            extra = f" op_pred={OP_NAMES.get(op, '?')}"
        print(f"  pos {t:3d}: role={ROLE_NAMES[role]:5s} place={place} prob={prob:.3f} "
              f"token={tok_str:15s}{extra}")

    # ── Compare detector digit positions vs GT digit positions ──
    gt_digit_positions = set()
    for slot_i in range(MAX_OPERANDS * MAX_DIGITS_PER_OPERAND):
        pos = gt_positions[slot_i]
        if pos >= 0:
            gt_digit_positions.add(pos)

    det_digit_set = set(det_digit_positions)
    overlap = gt_digit_positions & det_digit_set
    missed = gt_digit_positions - det_digit_set
    false_pos = det_digit_set - gt_digit_positions

    print(f"\nDigit position comparison:")
    print(f"  GT digit positions:       {sorted(gt_digit_positions)}")
    print(f"  Detector digit positions: {sorted(det_digit_set)}")
    print(f"  Overlap (correct):        {sorted(overlap)} ({len(overlap)}/{len(gt_digit_positions)})")
    print(f"  Missed by detector:       {sorted(missed)}")
    print(f"  False positives:          {sorted(false_pos)}")

    # Show what tokens are at missed positions
    if missed:
        print(f"  Missed position details:")
        for p in sorted(missed):
            tok = input_ids[p]
            tok_str = repr(tokenizer.decode([tok]))
            r = roles[p].item()
            rp = role_probs[p].tolist()
            print(f"    pos {p}: token={tok_str:15s} detected_role={ROLE_NAMES.get(r, '?')} "
                  f"role_probs=[NONE={rp[0]:.3f}, DIGIT={rp[1]:.3f}, OP={rp[2]:.3f}]")

    # Show what tokens are at false positive positions
    if false_pos:
        print(f"  False positive position details:")
        for p in sorted(false_pos):
            tok = input_ids[p]
            tok_str = repr(tokenizer.decode([tok]))
            is_digit = tok in digit_token_set
            print(f"    pos {p}: token={tok_str:15s} is_actual_digit={is_digit}")

    # ── Run extract_input_from_detector and trace what it returns ──
    det_ctx = extract_input_from_detector(
        role_logits[0].squeeze(0) if role_logits[0].dim() == 2 else role_logits.squeeze(0),
        place_logits[0].squeeze(0) if place_logits[0].dim() == 2 else place_logits.squeeze(0),
        op_logits[0].squeeze(0) if op_logits[0].dim() == 2 else op_logits.squeeze(0),
    )
    if det_ctx is None:
        print("\n  extract_input_from_detector returned None!")
        continue

    print(f"\nextract_input_from_detector result:")
    print(f"  num_operands={det_ctx['num_operands']}, num_ops={det_ctx['num_ops']}")

    det_inp_pos = det_ctx["input_positions"]
    det_inp_ab = det_ctx["input_abacus"]
    print(f"  Detector input positions (non-padding):")
    for slot_i in range(MAX_OPERANDS * MAX_DIGITS_PER_OPERAND):
        pos = det_inp_pos[slot_i]
        if pos < 0:
            continue
        ab = det_inp_ab[slot_i]
        op_i = slot_i // MAX_DIGITS_PER_OPERAND
        dig_i = slot_i % MAX_DIGITS_PER_OPERAND
        tok = input_ids[pos]
        tok_str = repr(tokenizer.decode([tok]))
        is_digit_tok = tok in digit_token_set
        in_gt = pos in gt_digit_positions
        print(f"    operand[{op_i}].digit[{dig_i}]: pos={pos} abacus={ab} "
              f"token={tok_str:15s} is_digit={is_digit_tok} in_GT={in_gt}")

    # ── Run digit classifier on detector positions ──
    print(f"\n  Digit classifier outputs at detector positions:")
    with torch.no_grad():
        for slot_i in range(MAX_OPERANDS * MAX_DIGITS_PER_OPERAND):
            pos = det_inp_pos[slot_i]
            if pos < 0:
                continue
            ab = det_inp_ab[slot_i]
            op_i = slot_i // MAX_DIGITS_PER_OPERAND
            dig_i = slot_i % MAX_DIGITS_PER_OPERAND

            hidden_at_pos = early_hidden[0, pos].float()
            logits = model.encoder._classify_digit(hidden_at_pos, ab)
            probs = F.softmax(logits, dim=-1)
            pred_digit = int(logits.argmax().item())
            pred_conf = probs[pred_digit].item()
            top3 = torch.topk(probs, 3)

            tok = input_ids[pos]
            actual = digit_token_to_int.get(tok, -1)

            print(f"    operand[{op_i}].digit[{dig_i}] pos={pos} ab={ab}: "
                  f"pred={pred_digit} conf={pred_conf:.3f} "
                  f"top3={list(zip(top3.indices.tolist(), [f'{p:.3f}' for p in top3.values.tolist()]))} "
                  f"actual_digit={actual}")

    # ── Run digit classifier on GT positions for comparison ──
    print(f"\n  Digit classifier outputs at GT positions:")
    with torch.no_grad():
        gt_read_vals = []
        for slot_i in range(MAX_OPERANDS * MAX_DIGITS_PER_OPERAND):
            pos = gt_positions[slot_i]
            if pos < 0:
                continue
            ab = gt_abacus[slot_i]
            op_i = slot_i // MAX_DIGITS_PER_OPERAND
            dig_i = slot_i % MAX_DIGITS_PER_OPERAND

            hidden_at_pos = early_hidden[0, pos].float()
            logits = model.encoder._classify_digit(hidden_at_pos, ab)
            probs = F.softmax(logits, dim=-1)
            pred_digit = int(logits.argmax().item())
            pred_conf = probs[pred_digit].item()

            tok = input_ids[pos]
            actual = digit_token_to_int.get(tok, -1)
            correct = pred_digit == actual

            print(f"    operand[{op_i}].digit[{dig_i}] pos={pos} ab={ab}: "
                  f"pred={pred_digit} conf={pred_conf:.3f} actual={actual} "
                  f"{'OK' if correct else 'WRONG'}")


# ── Aggregate ──────────────────────────────────────────────────────────
print(f"\n{'='*100}")
print("AGGREGATE ANALYSIS")
print(f"{'='*100}")

total_gt_digits = 0
total_det_correct_pos = 0
total_det_false_pos = 0
total_det_missed = 0
total_digit_clf_correct_at_gt = 0
total_digit_clf_total_at_gt = 0
total_det_on_non_digit_tokens = 0

for idx, (label, sample) in enumerate(samples):
    input_ids = sample["input_ids"]
    gt_positions_s = set(p for p in sample["input_positions"] if p >= 0)
    total_gt_digits += len(gt_positions_s)

    batch = make_single_batch(sample)
    batch = move_batch(batch, device)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        model._cached_attn_mask = batch.get("attention_mask")
        model.base.encoder._op_classifier_hook = model._classify_operation
        _ = model.base(batch)
        model.base.encoder._op_classifier_hook = None
        model._cached_attn_mask = None

    early_hidden = model.state.early_hidden_states
    if early_hidden is None:
        continue

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        role_logits, place_logits, op_logits = model.encoder.expression_detector(early_hidden)

    roles = role_logits[0].argmax(-1).cpu()
    seq_len = sum(1 for t in input_ids if t != tokenizer.pad_token_id)

    det_digit_set = set(t for t in range(seq_len) if roles[t].item() == ROLE_DIGIT)

    total_det_correct_pos += len(gt_positions_s & det_digit_set)
    total_det_missed += len(gt_positions_s - det_digit_set)
    total_det_false_pos += len(det_digit_set - gt_positions_s)

    # How many detector DIGIT predictions land on non-digit tokens?
    for t in det_digit_set:
        if input_ids[t] not in digit_token_set:
            total_det_on_non_digit_tokens += 1

    # Digit classifier accuracy at GT positions
    with torch.no_grad():
        for slot_i in range(MAX_OPERANDS * MAX_DIGITS_PER_OPERAND):
            pos = sample["input_positions"][slot_i]
            if pos < 0:
                continue
            ab = sample["input_abacus"][slot_i]
            hidden_at_pos = early_hidden[0, pos].float()
            logits = model.encoder._classify_digit(hidden_at_pos, ab)
            pred = int(logits.argmax().item())
            actual = digit_token_to_int.get(input_ids[pos], -1)
            total_digit_clf_total_at_gt += 1
            if pred == actual:
                total_digit_clf_correct_at_gt += 1

print(f"\nDetector digit position accuracy:")
print(f"  GT digit positions total:         {total_gt_digits}")
print(f"  Correctly detected:               {total_det_correct_pos} ({100*total_det_correct_pos/max(1,total_gt_digits):.0f}%)")
print(f"  Missed:                           {total_det_missed} ({100*total_det_missed/max(1,total_gt_digits):.0f}%)")
print(f"  False positives:                  {total_det_false_pos}")
print(f"  Det DIGIT on non-digit tokens:    {total_det_on_non_digit_tokens}/{total_det_correct_pos + total_det_false_pos}")

print(f"\nDigit classifier accuracy at GT positions:")
print(f"  Correct:  {total_digit_clf_correct_at_gt}/{total_digit_clf_total_at_gt} "
      f"({100*total_digit_clf_correct_at_gt/max(1,total_digit_clf_total_at_gt):.0f}%)")
print()
if total_det_missed > total_gt_digits * 0.3:
    print("FINDING: Detector misses many GT digit positions → operand groups are incomplete")
if total_det_on_non_digit_tokens > total_det_false_pos * 0.5:
    print("FINDING: Many detector DIGIT predictions land on non-digit tokens → detector hallucinates digits")
if total_digit_clf_correct_at_gt < total_digit_clf_total_at_gt * 0.7:
    print("FINDING: Digit classifier is inaccurate even at GT positions → classifier needs more training")
elif total_digit_clf_correct_at_gt > total_digit_clf_total_at_gt * 0.9:
    print("FINDING: Digit classifier works well at GT positions → problem is in position detection, not classification")

"""Diagnose multi-op WP and ASDIV SUB failures on the Llama arithmetic model.

Probes the encoder, decoder, expression detector, and operation classifier
to identify where the pipeline breaks for these problem types.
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
    InferenceContextParser,
    OUT_WIDTH,
    MAX_OPERANDS,
    MAX_DIGITS_PER_OPERAND,
    MAX_OPS,
    OP_ADD, OP_SUB, OP_MUL, OP_DIV, OP_NOP,
)
from embedded_programs.data.arithmetic_wp import (
    SYNTH_TRAIN_TEMPLATES,
    SYNTH_NOVEL_TEMPLATES,
    SYNTH_MULTI_TRAIN_TEMPLATES,
    SYNTH_MULTI_NOVEL_TEMPLATES,
    build_synthetic_sample,
    build_multi_op_synthetic_sample,
    build_asdiv_sample,
    WordArithmeticBatchGenerator,
)
from embedded_programs.data.word_problems import load_word_problem_records
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import ROLE_DIGIT, ROLE_OPERATOR, ROLE_NONE
from embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program import number_to_digits, digits_to_number
from embedded_programs.models.arithmetic.llama_arithmetic_base_model import LlamaArithmeticLM
from embedded_programs.models.arithmetic.llama_arithmetic_model import LlamaArithmeticModel
from embedded_programs.runtime import load_llama_tokenizer, setup_environment

OP_NAMES = {OP_ADD: 'ADD', OP_SUB: 'SUB', OP_MUL: 'MUL', OP_DIV: 'DIV', OP_NOP: 'NOP'}

setup_environment()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = load_llama_tokenizer()
digit_token_ids = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]
encoder = GeneralArithmeticEncoder(tokenizer)
parser = InferenceContextParser(tokenizer)

# Load model
print("Loading model...")
base_model = LlamaArithmeticLM(encoder_layer=4, decoder_layer=15)
model = LlamaArithmeticModel(base_model, classifier_layer=10)
model.set_digit_token_ids(digit_token_ids)

# Try phase4_best first, then best
ckpt_path = Path("/home/data/models/embedded_programs/llama_arithmetic/phase4_best.pt")
if not ckpt_path.exists():
    ckpt_path = Path("/home/data/models/embedded_programs/llama_arithmetic/best.pt")
print(f"Loading checkpoint: {ckpt_path}")
model.load_checkpoint(ckpt_path)
model.to(device)
model.eval()


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def make_single_batch(sample):
    """Convert a single sample dict to a batch with batch_size=1."""
    from embedded_programs.constants import SEQ_LEN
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


def diagnose_sample(sample, label=""):
    """Run a sample through the model and diagnose each stage."""
    batch = make_single_batch(sample)
    batch = move_batch(batch, device)

    text = tokenizer.decode([t for t in sample["input_ids"] if t != tokenizer.pad_token_id])
    print(f"\n{'='*80}")
    print(f"SAMPLE: {label}")
    print(f"Text: {text[:200]}...")
    print(f"Expected output: {sample['output_val']} -> digits {[d for d in sample['output_digits'] if d >= 0]}")

    # Get expression_ops
    ops = sample["expression_ops"]
    n_ops = sample["num_ops"]
    n_operands = sample["num_operands"]
    print(f"Operands: {n_operands}, Ops: {n_ops}")
    for i in range(n_ops):
        op = ops[i]
        print(f"  Op {i}: {OP_NAMES.get(op[0], '?')}(left={op[1]}, right={op[2]}) -> slot {op[3]}")

    # Check synth_op and synth_ops
    wp_op = sample.get("synth_op", -1)
    wp_ops = sample.get("synth_ops", [-1]*MAX_OPS)
    print(f"synth_op: {OP_NAMES.get(wp_op, 'N/A')} ({wp_op})")
    print(f"synth_ops: {[OP_NAMES.get(o, '?') for o in wp_ops if o >= 0]}")

    # Input positions
    inp_pos = sample["input_positions"]
    valid_pos = [(i, p) for i, p in enumerate(inp_pos) if p >= 0]
    print(f"Input positions ({len(valid_pos)} valid):")
    for slot_idx, pos in valid_pos:
        operand_idx = slot_idx // MAX_DIGITS_PER_OPERAND
        digit_idx = slot_idx % MAX_DIGITS_PER_OPERAND
        token = sample["input_ids"][pos]
        print(f"  operand[{operand_idx}].digit[{digit_idx}] @ pos {pos} -> token '{tokenizer.decode([token])}'")

    # Result positions
    res_pos = [p for p in sample["result_positions"] if p >= 0]
    pred_pos = [p for p in sample["prediction_positions"] if p >= 0]
    print(f"Result positions: {res_pos}")
    print(f"Prediction positions: {pred_pos}")

    # Forward pass
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        # Set the op classifier hook
        model._cached_attn_mask = batch.get("attention_mask")
        model.base.encoder._op_classifier_hook = model._classify_operation
        outputs = model.base(batch)
        model.base.encoder._op_classifier_hook = None
        model._cached_attn_mask = None

    state = model.state

    # 1. Expression Detector analysis
    if state.early_hidden_states is not None:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            role_logits, place_logits, op_logits = model.encoder.expression_detector(state.early_hidden_states)

        role_preds = role_logits[0].argmax(-1).cpu()  # (T,)
        role_names = {0: 'NONE', 1: 'DIGIT', 2: 'OPERATOR', 3: 'RESULT'}

        # Show detector predictions at input positions
        print("\nExpression Detector at input positions:")
        for slot_idx, pos in valid_pos:
            operand_idx = slot_idx // MAX_DIGITS_PER_OPERAND
            digit_idx = slot_idx % MAX_DIGITS_PER_OPERAND
            role = role_preds[pos].item()
            place = place_logits[0, pos].argmax(-1).item()
            token = sample["input_ids"][pos]
            print(f"  pos {pos}: role={role_names.get(role, '?')} place={place} "
                  f"token='{tokenizer.decode([token])}' (operand[{operand_idx}].digit[{digit_idx}])")

        # Show detector predictions near result
        print("\nExpression Detector near result positions:")
        for pos in res_pos[:3]:
            for p in range(max(0, pos-2), min(role_preds.shape[0], pos+2)):
                role = role_preds[p].item()
                token = sample["input_ids"][p]
                is_res = " <-- RESULT" if p in res_pos else ""
                is_pred = " <-- PRED_POS" if p in pred_pos else ""
                print(f"  pos {p}: role={role_names.get(role, '?')} "
                      f"token='{tokenizer.decode([token])}'{is_res}{is_pred}")

        # Count digit detections
        seq_len = batch["attention_mask"][0].sum().item()
        digit_count = (role_preds[:int(seq_len)] == ROLE_DIGIT).sum().item()
        op_count = (role_preds[:int(seq_len)] == ROLE_OPERATOR).sum().item()
        print(f"\nDetector summary: {digit_count} DIGIT tokens, {op_count} OPERATOR tokens detected")

    # 2. Check encoder state
    if state.output_digits:
        print(f"\nEncoder output_digits (per batch idx): {state.output_digits}")
    if state.decoder_digits:
        print(f"Decoder digits (per batch idx): {state.decoder_digits}")
    if state.min_confidence:
        print(f"Min confidence: {state.min_confidence}")
    if state.n_operands:
        print(f"Detected n_operands: {state.n_operands}")
    if state.n_ops:
        print(f"Detected n_ops: {state.n_ops}")
    if state.expression_ops:
        print(f"Detected expression_ops: {state.expression_ops}")

    # 3. Check what the model actually generates
    # Autoregressive generation from before first result position
    first_result = next((p for p in sample["result_positions"] if p >= 0), len(sample["input_ids"]))
    prompt = list(sample["input_ids"][:first_result])
    prompt_len = len(prompt)

    num_result_digits = len([d for d in sample["output_digits"] if d >= 0])
    tokens_per_digit = len(tokenizer.encode(" 0", add_special_tokens=False))
    num_gen_tokens = num_result_digits * tokens_per_digit

    seq = list(prompt)
    generated = []

    for step in range(num_gen_tokens):
        gen_batch = _build_gen_batch(tokenizer, [seq], [prompt_len])
        gen_batch = move_batch(gen_batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            model._cached_attn_mask = gen_batch.get("attention_mask")
            model.base.encoder._op_classifier_hook = model._classify_operation
            gen_out = model.base(gen_batch)
            model.base.encoder._op_classifier_hook = None
            model._cached_attn_mask = None
        logits = gen_out.logits.detach().float().cpu()
        cur_len = gen_batch["attention_mask"][0].sum().item()
        next_token = int(torch.argmax(logits[0, int(cur_len) - 1]).item())
        seq.append(next_token)
        generated.append(next_token)

    gen_text = tokenizer.decode(generated)
    gen_digits = [int(c) for c in gen_text if c.isdigit()]
    expected_digits = [d for d in sample['output_digits'] if d >= 0]

    print(f"\nGenerated text: '{gen_text}'")
    print(f"Generated digits: {gen_digits}")
    print(f"Expected digits:  {expected_digits}")
    match = gen_digits[:len(expected_digits)] == expected_digits
    print(f"MATCH: {match}")

    # 4. Operation classification probe
    if state.classifier_hidden_states is not None and state.early_hidden_states is not None:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            cls_hidden = state.classifier_hidden_states
            early_hidden = state.early_hidden_states
            role_logits_2, _, _ = model.encoder.expression_detector(early_hidden)
            pred_roles = role_logits_2[0].argmax(-1)
            T = cls_hidden.shape[1]
            attn_mask = batch["attention_mask"][0, :T].bool()
            non_digit_mask = (pred_roles[:T] != ROLE_DIGIT) & attn_mask
            non_digit_mask = non_digit_mask.unsqueeze(0)

            # Single-op prediction
            single_logits = model.operation_classifier(cls_hidden, non_digit_mask, multi_op=False)
            single_pred = single_logits[0].argmax(-1).item()

            # Multi-op prediction
            multi_logits = model.operation_classifier(cls_hidden, non_digit_mask, multi_op=True)
            multi_preds = multi_logits[0].argmax(-1).cpu().tolist()

        print(f"\nOp classifier - single-op prediction: {OP_NAMES.get(single_pred, '?')} ({single_pred})")
        print(f"Op classifier - multi-op predictions: {[OP_NAMES.get(p, '?') for p in multi_preds[:n_ops]]}")
        if wp_op >= 0:
            print(f"  Expected single-op: {OP_NAMES.get(wp_op, '?')} -> {'CORRECT' if single_pred == wp_op else 'WRONG'}")
        wp_ops_valid = [o for o in wp_ops if o >= 0]
        if wp_ops_valid:
            multi_match = multi_preds[:len(wp_ops_valid)] == wp_ops_valid
            print(f"  Expected multi-ops: {[OP_NAMES.get(o, '?') for o in wp_ops_valid]} -> {'CORRECT' if multi_match else 'WRONG'}")

    return match


def _build_gen_batch(tokenizer, sequences, prompt_lengths):
    from embedded_programs.constants import SEQ_LEN
    max_len = SEQ_LEN
    bs = len(sequences)
    input_rows, attn_rows, label_rows, mask_rows = [], [], [], []

    for i, seq in enumerate(sequences):
        cur = len(seq)
        pad = max_len - cur
        input_rows.append(seq + [tokenizer.pad_token_id] * pad)
        attn_rows.append([1] * cur + [0] * pad)
        label_rows.append([-100] * max_len)
        mask_rows.append([0] * max_len)

    INPUT_POS_SIZE = MAX_OPERANDS * MAX_DIGITS_PER_OPERAND
    batch = {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "program_mask": torch.tensor(mask_rows, dtype=torch.long),
        "is_general_arithmetic": torch.ones(bs, dtype=torch.bool),
        "input_positions": torch.full((bs, INPUT_POS_SIZE), -1, dtype=torch.long),
        "input_abacus": torch.zeros((bs, INPUT_POS_SIZE), dtype=torch.long),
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
    return batch


# ── Diagnose Multi-Op Word Problems ──────────────────────────────────────
print("\n" + "#" * 80)
print("# MULTI-OP WORD PROBLEM DIAGNOSIS")
print("#" * 80)

rng = random.Random(42)
multi_correct = 0
multi_total = 0

for i in range(20):
    templates = SYNTH_MULTI_TRAIN_TEMPLATES if i < 10 else SYNTH_MULTI_NOVEL_TEMPLATES
    label = f"multi_op_{'train' if i < 10 else 'novel'}_{i}"
    sample = build_multi_op_synthetic_sample(encoder, rng, templates=templates, training=False)
    match = diagnose_sample(sample, label)
    multi_total += 1
    multi_correct += int(match)

print(f"\n\nMULTI-OP SUMMARY: {multi_correct}/{multi_total} correct ({100*multi_correct/multi_total:.0f}%)")


# ── Diagnose ASDIV SUB Problems ─────────────────────────────────────────
print("\n" + "#" * 80)
print("# ASDIV SUBTRACTION DIAGNOSIS")
print("#" * 80)

asdiv_records = load_word_problem_records("validation", datasets=["asdiv"])
sub_records = [r for r in asdiv_records if r.get("program_template") == "sub"]
print(f"Found {len(sub_records)} SUB records in ASDIV validation set")

# Also show template distribution
from collections import Counter
templates_dist = Counter(r.get("program_template") for r in asdiv_records)
print(f"ASDIV val template distribution: {dict(templates_dist)}")

rng2 = random.Random(123)
sub_attempted = 0
sub_correct = 0
sub_skipped = 0

for i, record in enumerate(sub_records[:10]):
    print(f"\n--- ASDIV SUB record {i} ---")
    print(f"  Question: {record['question'][:150]}")
    print(f"  Equation: {record.get('equation', 'N/A')}")
    print(f"  Answer: {record.get('answer_value', 'N/A')}")
    print(f"  Template: {record.get('program_template', 'N/A')}")
    print(f"  Arguments: {record.get('arguments', [])}")

    sample = build_asdiv_sample(encoder, record, rng2, training=False)
    if sample is None:
        print(f"  -> build_asdiv_sample returned None (SKIPPED)")
        sub_skipped += 1
        continue

    sub_attempted += 1
    match = diagnose_sample(sample, f"asdiv_sub_{i}")
    sub_correct += int(match)

print(f"\n\nASDIV SUB SUMMARY: {sub_correct}/{sub_attempted} correct, {sub_skipped} skipped")


# ── Diagnose Single-Op SUB Word Problems (synthetic) ────────────────────
print("\n" + "#" * 80)
print("# SYNTHETIC SUB WORD PROBLEM DIAGNOSIS (sanity check)")
print("#" * 80)

# Filter SUB-only templates
sub_templates = [t for t in SYNTH_TRAIN_TEMPLATES if t[0] == OP_SUB]
print(f"Found {len(sub_templates)} SUB templates in SYNTH_TRAIN_TEMPLATES")

rng3 = random.Random(456)
syn_sub_correct = 0
syn_sub_total = 0

for i in range(5):
    sample = build_synthetic_sample(encoder, rng3, templates=sub_templates, training=False)
    match = diagnose_sample(sample, f"synthetic_sub_{i}")
    syn_sub_total += 1
    syn_sub_correct += int(match)

print(f"\n\nSYNTHETIC SUB SUMMARY: {syn_sub_correct}/{syn_sub_total} correct")

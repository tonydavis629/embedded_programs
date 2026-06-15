"""Diagnose multi-op computation errors: partial-forward vs full-forward classifier divergence.

Hypothesis: _classify_operation runs a partial forward (layers 5→6 from raw layer-4
hidden states) that produces different classifier predictions than the full forward
(which sees encoder-modified hidden states). The classifier was trained on full-forward
representations but called at inference on partial-forward representations.

This script:
  1. Monkey-patches _classify_operation to log what it actually predicts during encoder forward
  2. Compares partial-forward vs full-forward hidden states (cosine similarity)
  3. Tests with ground-truth ops override to isolate classification vs operand reading
  4. Checks operand reading accuracy
"""
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn.functional as F

from embedded_programs.constants import DTYPE, SEQ_LEN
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
    ROLE_DIGIT,
    extract_input_from_detector,
)
from embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program import (
    digits_to_number,
    number_to_digits,
    _ops_to_ast,
    compile_and_run,
)
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2
from embedded_programs.models.arithmetic.arithmetic_model import ArithmeticModel
from embedded_programs.runtime import load_tokenizer, setup_environment

OP_NAMES = {OP_ADD: "ADD", OP_SUB: "SUB", OP_MUL: "MUL", OP_DIV: "DIV", OP_NOP: "NOP"}


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def make_single_batch(sample):
    """Convert a single sample dict to a batch with batch_size=1."""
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
if not ckpt_path.exists():
    print(f"ERROR: checkpoint not found at {ckpt_path}")
    sys.exit(1)
print(f"Loading checkpoint into base model first: {ckpt_path}")
base_model.load_checkpoint(ckpt_path)

model = ArithmeticModel(base_model, classifier_layer=6)
model.set_digit_token_ids(digit_token_ids)
model.to(device)
model.eval()


# ── Generate samples ───────────────────────────────────────────────────
rng = random.Random(42)
samples = []
for i in range(20):
    templates = SYNTH_MULTI_TRAIN_TEMPLATES if i < 10 else SYNTH_MULTI_NOVEL_TEMPLATES
    label = f"multi_op_{'train' if i < 10 else 'novel'}_{i}"
    sample = build_multi_op_synthetic_sample(arith_encoder, rng, templates=templates, training=False)
    samples.append((label, sample))


# ══════════════════════════════════════════════════════════════════════
# STEP 1: Log classifier predictions inside _classify_operation
# ══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 90)
print("STEP 1: Compare partial-forward (inside encoder) vs full-forward (post-hook) classifier predictions")
print("=" * 90)

# Monkey-patch _classify_operation to capture predictions
original_classify = model._classify_operation
classify_log = []


def logging_classify(sample_hidden, role_logits, *, bi=0, n_ops_needed=1):
    result = original_classify(sample_hidden, role_logits, bi=bi, n_ops_needed=n_ops_needed)
    classify_log.append({
        "bi": bi,
        "n_ops_needed": n_ops_needed,
        "predicted_ops": list(result),
    })
    return result


model._classify_operation = logging_classify

# Also monkey-patch extract_input_from_detector to log what it returns
import embedded_programs.compiled_models.arithmetic.gpt2_arithmetic_program as _ap_mod
original_extract = _ap_mod.extract_input_from_detector
extract_log = []


def logging_extract(role_logits, place_logits, op_logits, op_override=None):
    result = original_extract(role_logits, place_logits, op_logits, op_override=op_override)
    extract_log.append({
        "op_override": op_override,
        "result": result,
        "n_digit_tokens": int((role_logits.argmax(-1) == ROLE_DIGIT).sum().item()),
        "n_operator_tokens": int((role_logits.argmax(-1) == 2).sum().item()),  # ROLE_OPERATOR=2
    })
    return result


_ap_mod.extract_input_from_detector = logging_extract

# Also monkey-patch _run_program to capture input_vals (operand readings)
original_run_program = model.encoder._run_program
run_program_log = []


def logging_run_program(hidden_states, input_positions_flat, input_abacus_flat,
                        prediction_positions, expression_ops, n_operands, n_ops):
    result = original_run_program(
        hidden_states, input_positions_flat, input_abacus_flat,
        prediction_positions, expression_ops, n_operands, n_ops,
    )
    # Re-read operands to log them (mirrors _run_program logic)
    input_vals = []
    for oi in range(n_operands):
        start = oi * MAX_DIGITS_PER_OPERAND
        positions = [int(input_positions_flat[start + j].item()) for j in range(MAX_DIGITS_PER_OPERAND)]
        abacus_pos = [int(input_abacus_flat[start + j].item()) for j in range(MAX_DIGITS_PER_OPERAND)]
        valid_pos = [(p, a) for p, a in zip(positions, abacus_pos) if p >= 0]
        if valid_pos:
            valid_p = [v[0] for v in valid_pos]
            valid_a = [v[1] for v in valid_pos]
            digits, _, _ = model.encoder._read_digits_abacus(hidden_states, valid_p, valid_a)
            input_vals.append(digits_to_number(digits))
        else:
            input_vals.append(0)
    run_program_log.append({
        "n_operands": n_operands,
        "n_ops": n_ops,
        "input_vals": input_vals,
        "expression_ops": expression_ops.cpu().tolist() if isinstance(expression_ops, torch.Tensor) else expression_ops,
        "output_digits": list(result[2]),  # out_digits
        "min_conf": result[3],
    })
    return result


model.encoder._run_program = logging_run_program

# Run forward for each sample and collect results
step1_results = []

for idx, (label, sample) in enumerate(samples):
    classify_log.clear()
    run_program_log.clear()
    extract_log.clear()

    batch = make_single_batch(sample)
    batch = move_batch(batch, device)

    # Forward pass with monkey-patched hooks
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        model._cached_attn_mask = batch.get("attention_mask")
        model.base.encoder._op_classifier_hook = model._classify_operation
        _ = model.base(batch)
        model.base.encoder._op_classifier_hook = None
        model._cached_attn_mask = None

    state = model.state

    # Ground-truth ops
    gt_ops = [o for o in sample["synth_ops"] if o >= 0]

    # Partial-forward ops (what _classify_operation actually predicted)
    partial_fwd_ops = classify_log[0]["predicted_ops"] if classify_log else []
    n_ops_requested = classify_log[0]["n_ops_needed"] if classify_log else -1
    classify_called = len(classify_log) > 0

    # Detector extract info
    n_digit_tokens = extract_log[0]["n_digit_tokens"] if extract_log else 0
    n_operator_tokens = extract_log[0]["n_operator_tokens"] if extract_log else 0
    det_num_operands = extract_log[0]["result"]["num_operands"] if extract_log and extract_log[0]["result"] else 0

    # Full-forward ops (from post-hook classifier_hidden_states)
    full_fwd_ops = []
    if state.classifier_hidden_states is not None and state.early_hidden_states is not None:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            cls_hidden = state.classifier_hidden_states
            early_hidden = state.early_hidden_states
            role_logits_probe, _, _ = model.encoder.expression_detector(early_hidden)
            pred_roles = role_logits_probe[0].argmax(-1)
            T = cls_hidden.shape[1]
            attn_mask = batch["attention_mask"][0, :T].bool()
            non_digit_mask = ((pred_roles[:T] != ROLE_DIGIT) & attn_mask).unsqueeze(0)

            multi_logits = model.operation_classifier(cls_hidden, non_digit_mask, multi_op=True)
            full_fwd_ops = multi_logits[0, :len(gt_ops)].argmax(-1).cpu().tolist()

    # Operand values — sample stores them in "input_vals" (padded with -1)
    raw_input_vals = sample.get("input_vals", [])
    gt_operand_vals = [v for v in raw_input_vals if v >= 0]
    read_operand_vals = run_program_log[0]["input_vals"] if run_program_log else []
    encoder_output = run_program_log[0]["output_digits"] if run_program_log else []
    min_conf = run_program_log[0]["min_conf"] if run_program_log else 0.0

    # Expected output
    expected_digits = [d for d in sample["output_digits"] if d >= 0]
    expected_val = sample.get("output_val", digits_to_number(expected_digits))

    # Compute encoder's result value
    encoder_val = digits_to_number(encoder_output) if encoder_output else -1

    step1_results.append({
        "label": label,
        "gt_ops": gt_ops,
        "partial_fwd_ops": partial_fwd_ops,
        "full_fwd_ops": full_fwd_ops,
        "gt_operands": gt_operand_vals,
        "read_operands": read_operand_vals,
        "encoder_val": encoder_val,
        "expected_val": expected_val,
        "encoder_output": encoder_output,
        "expected_digits": expected_digits,
        "min_conf": min_conf,
        "match": encoder_output == expected_digits,
        "classify_called": classify_called,
        "n_ops_requested": n_ops_requested,
        "n_digit_tokens": n_digit_tokens,
        "n_operator_tokens": n_operator_tokens,
        "det_num_operands": det_num_operands,
    })

# Print table
print(f"\n{'Idx':<4} {'Label':<25} {'GT Ops':<15} {'Partial Fwd':<15} {'Full Fwd':<15} "
      f"{'nOpsReq':<8} {'DetDig':<7} {'DetOps':<7} {'DetOperands':<12} {'EncOut':<8} {'Exp':<8} {'Conf':<6} {'Match'}")
print("-" * 150)
for i, r in enumerate(step1_results):
    gt_str = ",".join(OP_NAMES.get(o, "?") for o in r["gt_ops"])
    pf_str = ",".join(OP_NAMES.get(o, "?") for o in r["partial_fwd_ops"]) if r["classify_called"] else "(skip)"
    ff_str = ",".join(OP_NAMES.get(o, "?") for o in r["full_fwd_ops"])
    match_str = "OK" if r["match"] else "FAIL"
    print(f"{i:<4} {r['label']:<25} {gt_str:<15} {pf_str:<15} {ff_str:<15} "
          f"{r['n_ops_requested']:<8} {r['n_digit_tokens']:<7} {r['n_operator_tokens']:<7} "
          f"{r['det_num_operands']:<12} {r['encoder_val']:<8} {r['expected_val']:<8} {r['min_conf']:<6.2f} {match_str}")

# Aggregate stats
n = len(step1_results)
partial_matches_gt = sum(1 for r in step1_results if r["partial_fwd_ops"] == r["gt_ops"])
full_matches_gt = sum(1 for r in step1_results if r["full_fwd_ops"] == r["gt_ops"])
exact_matches = sum(1 for r in step1_results if r["match"])

print(f"\nSTEP 1 AGGREGATE:")
print(f"  Partial-fwd matches GT:  {partial_matches_gt}/{n} ({100*partial_matches_gt/n:.0f}%)")
print(f"  Full-fwd matches GT:     {full_matches_gt}/{n} ({100*full_matches_gt/n:.0f}%)")
print(f"  Encoder exact match:     {exact_matches}/{n} ({100*exact_matches/n:.0f}%)")

# Where do they disagree?
disagree = sum(1 for r in step1_results if r["partial_fwd_ops"] != r["full_fwd_ops"])
print(f"  Partial != Full:         {disagree}/{n} ({100*disagree/n:.0f}%)")


# ══════════════════════════════════════════════════════════════════════
# STEP 2: Cosine similarity between partial-forward and full-forward hidden states
# ══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 90)
print("STEP 2: Cosine similarity between partial-forward and full-forward hidden states at layer 6")
print("=" * 90)

cosine_sims = []

for idx, (label, sample) in enumerate(samples):
    batch = make_single_batch(sample)
    batch = move_batch(batch, device)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        # Full forward to get classifier_hidden_states (layer 6 via hook)
        model._cached_attn_mask = batch.get("attention_mask")
        model.base.encoder._op_classifier_hook = model._classify_operation
        _ = model.base(batch)
        model.base.encoder._op_classifier_hook = None
        model._cached_attn_mask = None

        full_fwd_hidden = model.state.classifier_hidden_states  # (1, T, D) from hook
        early_hidden = model.state.early_hidden_states  # (1, T, D) from layer 4

        if full_fwd_hidden is None or early_hidden is None:
            cosine_sims.append(float("nan"))
            continue

        # Partial forward: run layers 5→6 from raw layer-4 hidden states
        partial = early_hidden
        for layer_idx in range(base_model.early_layer + 1, model.classifier_layer + 1):
            layer = model.base.model.transformer.h[layer_idx]
            out = layer(partial)
            partial = out[0] if isinstance(out, tuple) else out

        # Compute cosine similarity (averaged over non-padding tokens)
        seq_len = int(batch["attention_mask"][0].sum().item())
        partial_flat = partial[0, :seq_len].float()
        full_flat = full_fwd_hidden[0, :seq_len].float()

        cos_sim = F.cosine_similarity(partial_flat, full_flat, dim=-1).mean().item()
        cosine_sims.append(cos_sim)

print(f"\n{'Idx':<4} {'Label':<25} {'Cosine Sim':<12}")
print("-" * 45)
for i, (label, _) in enumerate(samples):
    print(f"{i:<4} {label:<25} {cosine_sims[i]:.6f}")

avg_cos = sum(c for c in cosine_sims if not (c != c)) / max(1, sum(1 for c in cosine_sims if not (c != c)))
print(f"\nMean cosine similarity: {avg_cos:.6f}")
print(f"(1.0 = identical, <0.99 suggests meaningful divergence)")


# ══════════════════════════════════════════════════════════════════════
# STEP 3: Test with ground-truth ops override
# ══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 90)
print("STEP 3: Re-run failing samples with ground-truth ops to isolate classification vs computation")
print("=" * 90)

gt_override_results = []
failing_indices = [i for i, r in enumerate(step1_results) if not r["match"]]

if not failing_indices:
    print("No failing samples — nothing to test.")
else:
    for idx in failing_indices:
        label, sample = samples[idx]
        batch = make_single_batch(sample)
        batch = move_batch(batch, device)

        gt_ops = [o for o in sample["synth_ops"] if o >= 0]

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            # Run forward to get early_hidden_states and expression_detector outputs
            model._cached_attn_mask = batch.get("attention_mask")
            model.base.encoder._op_classifier_hook = model._classify_operation
            _ = model.base(batch)
            model.base.encoder._op_classifier_hook = None
            model._cached_attn_mask = None

            early_hidden = model.state.early_hidden_states
            if early_hidden is None:
                continue

            sample_hidden = early_hidden[0:1]
            role_logits, place_logits, op_logits = model.encoder.expression_detector(sample_hidden)

            # Use GT ops as override
            det_ctx = extract_input_from_detector(
                role_logits.squeeze(0), place_logits.squeeze(0), op_logits.squeeze(0),
                op_override=gt_ops,
            )

            if det_ctx is None:
                gt_override_results.append({
                    "idx": idx, "label": label, "gt_ops": gt_ops,
                    "gt_override_val": -1, "expected_val": step1_results[idx]["expected_val"],
                    "fix_helps": False,
                })
                continue

            # Run the symbolic engine with GT ops
            dev = early_hidden.device
            ctx_input_positions = torch.tensor(det_ctx["input_positions"], dtype=torch.long, device=dev)
            ctx_input_abacus = torch.tensor(det_ctx["input_abacus"], dtype=torch.long, device=dev)
            ctx_expression_ops = torch.tensor(det_ctx["expression_ops"], dtype=torch.long, device=dev)
            ctx_pred_positions = torch.arange(OUT_WIDTH, dtype=torch.long, device=dev)

            _, _, out_digits, _ = original_run_program.__func__(
                model.encoder,
                early_hidden[0],
                ctx_input_positions,
                ctx_input_abacus,
                ctx_pred_positions,
                ctx_expression_ops,
                det_ctx["num_operands"],
                det_ctx["num_ops"],
            )

        gt_override_val = digits_to_number(out_digits) if out_digits else -1
        expected_val = step1_results[idx]["expected_val"]
        expected_digits = step1_results[idx]["expected_digits"]

        gt_override_results.append({
            "idx": idx,
            "label": label,
            "gt_ops": gt_ops,
            "gt_override_val": gt_override_val,
            "gt_override_digits": out_digits,
            "expected_val": expected_val,
            "expected_digits": expected_digits,
            "fix_helps": out_digits == expected_digits,
        })

    print(f"\n{'Idx':<4} {'Label':<25} {'GT Ops':<15} {'GT-Override Val':<16} {'Expected':<12} {'Fix Helps'}")
    print("-" * 95)
    for r in gt_override_results:
        gt_str = ",".join(OP_NAMES.get(o, "?") for o in r["gt_ops"])
        fix_str = "YES" if r["fix_helps"] else "NO"
        print(f"{r['idx']:<4} {r['label']:<25} {gt_str:<15} {r['gt_override_val']:<16} {r['expected_val']:<12} {fix_str}")

    fixes = sum(1 for r in gt_override_results if r["fix_helps"])
    print(f"\nGT-ops override fixes {fixes}/{len(gt_override_results)} failing samples")
    print(f"  -> Classification is the bottleneck" if fixes > len(gt_override_results) / 2
          else f"  -> Operand reading / computation is the bottleneck")


# ══════════════════════════════════════════════════════════════════════
# STEP 4: Check operand reading accuracy
# ══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 90)
print("STEP 4: Operand reading accuracy")
print("=" * 90)

operand_correct = 0
operand_total = 0

print(f"\n{'Idx':<4} {'Label':<25} {'GT Operands':<20} {'Read Operands':<20} {'Operand Match':<14} {'Computation Check'}")
print("-" * 120)

for i, r in enumerate(step1_results):
    gt = r["gt_operands"]
    read = r["read_operands"]
    gt_ops_list = r["gt_ops"]
    enc_val = r["encoder_val"]
    exp_val = r["expected_val"]

    n_check = min(len(gt), len(read))
    matches = sum(1 for a, b in zip(gt[:n_check], read[:n_check]) if a == b)
    total = max(len(gt), 1)
    operand_correct += matches
    operand_total += total

    match_str = "OK" if matches == total else f"{matches}/{total}"

    # Compute what result SHOULD be from read operands + GT ops
    comp_str = ""
    if read and gt_ops_list:
        from embedded_programs.data.arithmetic_wp import _build_multi_op_ast
        try:
            ast = _build_multi_op_ast(gt_ops_list, read)
            should_be = compile_and_run(ast)
            should_be = max(0, min(should_be, 10**OUT_WIDTH - 1))
            ops_applied_correctly = (should_be == enc_val)
            comp_str = f"read+gt_ops={should_be} enc={enc_val} {'OK' if ops_applied_correctly else 'WRONG'}"
        except Exception as e:
            comp_str = f"error: {e}"

    print(f"{i:<4} {r['label']:<25} {str(gt):<20} {str(read):<20} {match_str:<14} {comp_str}")

print(f"\nOperand reading accuracy: {operand_correct}/{operand_total} ({100*operand_correct/operand_total:.0f}%)")


# ══════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════
print("\n" + "=" * 90)
print("SUMMARY")
print("=" * 90)
print(f"Total samples:             {n}")
print(f"Encoder exact match:       {exact_matches}/{n} ({100*exact_matches/n:.0f}%)")
print(f"Partial-fwd ops match GT:  {partial_matches_gt}/{n} ({100*partial_matches_gt/n:.0f}%)")
print(f"Full-fwd ops match GT:     {full_matches_gt}/{n} ({100*full_matches_gt/n:.0f}%)")
print(f"Partial != Full-fwd:       {disagree}/{n} ({100*disagree/n:.0f}%)")
print(f"Mean cosine similarity:    {avg_cos:.6f}")
if gt_override_results:
    fixes = sum(1 for r in gt_override_results if r["fix_helps"])
    print(f"GT-ops override fixes:     {fixes}/{len(gt_override_results)} failing samples")
print()
# Analyze actual failure modes from data
classify_skipped = sum(1 for r in step1_results if not r["classify_called"])
det_found_ops = sum(1 for r in step1_results if r["n_operator_tokens"] > 0)
det_found_3_operands = sum(1 for r in step1_results if r["det_num_operands"] >= 3)
all_read_zero = sum(1 for r in step1_results if r["read_operands"] and all(v == 0 for v in r["read_operands"]))

print("DETAILED FAILURE ANALYSIS:")
print(f"  Classifier hook skipped (det found ops):  {classify_skipped}/{n}")
print(f"  Detector found operator tokens:            {det_found_ops}/{n}")
print(f"  Detector found >=3 operands:               {det_found_3_operands}/{n}")
print(f"  All read operands = 0:                     {all_read_zero}/{n}")
print()
print("ROOT CAUSES IDENTIFIED:")
print("1. DETECTOR FINDS FALSE-POSITIVE OPERATORS: The ExpressionDetector detects operator")
print("   tokens in word problem text (where there are none), so the _op_classifier_hook")
print("   is never called (it only fires when det_ctx['num_ops'] == 0). The detector")
print("   splits operand groups and finds fewer operands than expected.")
print("2. OPERAND READING FAILS: All read operand values are 0 — the digit classifier")
print("   cannot read operands from detector-identified positions. The detector's")
print("   DIGIT token positions and place-value predictions are unreliable for WP text.")
print("3. CLASSIFIER ALWAYS PREDICTS SUB: Both partial-fwd and full-fwd classifiers")
print("   predict SUB,SUB for nearly all samples, suggesting the multi-op classifier")
print("   head is poorly trained or the training data didn't include enough multi-op variety.")
print()
print("RECOMMENDED FIXES:")
print("- Train the ExpressionDetector to suppress false-positive OPERATOR detections on WP text")
print("- Ensure _op_classifier_hook is called for multi-op WPs (check num_ops threshold)")
print("- The multi-op OperationClassifier head needs more training with diverse op combinations")
print("- Digit reading at detector positions needs investigation (all zeros suggests wrong positions)")

# Restore original methods
model._classify_operation = original_classify
model.encoder._run_program = original_run_program

"""
Diagnose train vs inference gap in multi-op classifier.

Compares classifier predictions using:
1. Training path: full forward pass → layer 6 hidden states (what training loss sees)
2. Inference path: layer 4 hidden states → manual layers 5-6 (what _classify_operation does)

Also traces: does the detector find the right number of operands? Do the
expression_ops match expectations?
"""

import random
import sys
from collections import Counter
from pathlib import Path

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
    SYNTH_MULTI_TRAIN_TEMPLATES,
    build_multi_op_synthetic_sample,
    collate_word_arithmetic,
)
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
    ROLE_DIGIT, NUM_OP_TYPES,
    extract_input_from_detector,
)
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2
from embedded_programs.models.arithmetic.arithmetic_model import ArithmeticModel
from embedded_programs.runtime import setup_environment, load_tokenizer

OP_NAMES = {OP_ADD: "ADD", OP_SUB: "SUB", OP_MUL: "MUL", OP_DIV: "DIV", -1: "?"}


def main():
    setup_environment()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    encoder = GeneralArithmeticEncoder(tokenizer)
    rng = random.Random(42)

    base_model = ArithmeticHybridGPT2(early_layer=4, late_layer=10)
    ckpt_path = Path(MODELS_ROOT) / "word_arithmetic" / "best.pt"
    print(f"Loading: {ckpt_path}")
    model = ArithmeticModel(base_model).to(device)
    model.load_checkpoint(ckpt_path)
    model.set_digit_token_ids(
        [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
    )
    model.eval()

    classifier = model.operation_classifier

    N = 10
    print(f"\n{'='*80}")
    print("  TRAIN vs INFERENCE HIDDEN STATE COMPARISON")
    print(f"{'='*80}")

    train_correct = 0
    infer_correct = 0
    both_match = 0
    total = 0

    train_slot_correct = [0, 0]
    infer_slot_correct = [0, 0]

    for tmpl in SYNTH_MULTI_TRAIN_TEMPLATES:
        ops_list = tmpl[0]
        combo = "+".join(OP_NAMES[o] for o in ops_list)
        n_ops = len(ops_list)

        for _ in range(N):
            sample = build_multi_op_synthetic_sample(encoder, rng, templates=[tmpl], training=False)
            batch = collate_word_arithmetic([sample])
            batch = {k: v.to(device) for k, v in batch.items()}

            # --- TRAINING PATH: full forward pass ---
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                model(batch)

            early_hidden = model.state.early_hidden_states
            cls_hidden = model.state.classifier_hidden_states

            if early_hidden is None or cls_hidden is None:
                continue

            T = cls_hidden.shape[1]

            with torch.no_grad():
                role_logits, place_logits, op_logits = model.encoder.expression_detector(early_hidden)

            pred_roles = role_logits.argmax(-1)
            attn = batch["attention_mask"][:, :T].bool()
            non_digit_mask = (pred_roles[:, :T] != ROLE_DIGIT) & attn

            # Training-path prediction
            with torch.no_grad():
                train_logits = classifier(cls_hidden, non_digit_mask, multi_op=True)
            train_preds = train_logits[0, :n_ops].argmax(-1).tolist()

            # --- INFERENCE PATH: partial forward from layer 4 ---
            deeper = early_hidden[:, :T, :]
            for idx in range(model.base.early_layer + 1, model.classifier_layer + 1):
                layer_block = model.base.model.transformer.h[idx]
                out = layer_block(deeper)
                deeper = out[0] if isinstance(out, tuple) else out

            infer_non_digit = (pred_roles[:, :T] != ROLE_DIGIT) & attn
            with torch.no_grad():
                infer_logits = classifier(deeper.detach(), infer_non_digit, multi_op=True)
            infer_preds = infer_logits[0, :n_ops].argmax(-1).tolist()

            # Compare
            train_ok = (train_preds == ops_list)
            infer_ok = (infer_preds == ops_list)
            total += 1
            if train_ok:
                train_correct += 1
            if infer_ok:
                infer_correct += 1
            if train_preds == infer_preds:
                both_match += 1

            for s in range(min(n_ops, 2)):
                if train_preds[s] == ops_list[s]:
                    train_slot_correct[s] += 1
                if infer_preds[s] == ops_list[s]:
                    infer_slot_correct[s] += 1

            if train_preds != infer_preds:
                train_str = "+".join(OP_NAMES[p] for p in train_preds)
                infer_str = "+".join(OP_NAMES[p] for p in infer_preds)
                gt_str = combo
                print(f"  MISMATCH: GT={gt_str}  train={train_str}  infer={infer_str}")

    print(f"\n  Summary ({total} samples):")
    print(f"    Training path all-correct: {train_correct}/{total} = {100*train_correct/total:.1f}%")
    print(f"    Inference path all-correct: {infer_correct}/{total} = {100*infer_correct/total:.1f}%")
    print(f"    Train==Infer predictions:   {both_match}/{total} = {100*both_match/total:.1f}%")
    print(f"    Training slot0 correct:     {train_slot_correct[0]}/{total} = {100*train_slot_correct[0]/total:.1f}%")
    print(f"    Training slot1 correct:     {train_slot_correct[1]}/{total} = {100*train_slot_correct[1]/total:.1f}%")
    print(f"    Inference slot0 correct:    {infer_slot_correct[0]}/{total} = {100*infer_slot_correct[0]/total:.1f}%")
    print(f"    Inference slot1 correct:    {infer_slot_correct[1]}/{total} = {100*infer_slot_correct[1]/total:.1f}%")

    # --- TRACE FULL INFERENCE PIPELINE ---
    print(f"\n{'='*80}")
    print("  FULL INFERENCE PIPELINE TRACE (5 samples per template)")
    print(f"{'='*80}")

    for tmpl in SYNTH_MULTI_TRAIN_TEMPLATES[:6]:
        ops_list = tmpl[0]
        combo = "+".join(OP_NAMES[o] for o in ops_list)
        n_operands = len(ops_list) + 1
        print(f"\n  --- Template: {combo} ---")

        for si in range(3):
            sample = build_multi_op_synthetic_sample(encoder, rng, templates=[tmpl], training=False)
            gt_answer = sample["output_val"]
            gt_digits = [d for d in sample["output_digits"] if d >= 0]

            # Run full forward to get hidden states
            batch = collate_word_arithmetic([sample])
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                model(batch)

            early_hidden = model.state.early_hidden_states
            if early_hidden is None:
                continue

            with torch.no_grad():
                role_logits, place_logits, op_logits = model.encoder.expression_detector(early_hidden)

            # Try extract_input_from_detector WITHOUT op_override (as at first inference step)
            det_ctx_no_op = extract_input_from_detector(
                role_logits.squeeze(0), place_logits.squeeze(0), op_logits.squeeze(0),
                op_override=None,
            )

            # Run classifier
            T = early_hidden.shape[1]
            deeper = early_hidden
            for idx in range(model.base.early_layer + 1, model.classifier_layer + 1):
                layer_block = model.base.model.transformer.h[idx]
                out = layer_block(deeper)
                deeper = out[0] if isinstance(out, tuple) else out

            pred_roles = role_logits.argmax(-1)
            attn = batch["attention_mask"][:, :T].bool()
            non_digit_mask = (pred_roles != ROLE_DIGIT) & attn

            with torch.no_grad():
                logits = model.operation_classifier(deeper.detach(), non_digit_mask, multi_op=True)
            n_ops_needed = max(1, n_operands - 1)
            pred_ops = logits[0, :n_ops_needed].argmax(-1).tolist()

            # Try extract_input_from_detector WITH classifier prediction
            det_ctx_with_op = extract_input_from_detector(
                role_logits.squeeze(0), place_logits.squeeze(0), op_logits.squeeze(0),
                op_override=pred_ops,
            )

            n_det_operands = det_ctx_no_op["num_operands"] if det_ctx_no_op else 0
            n_det_ops = det_ctx_no_op["num_ops"] if det_ctx_no_op else 0

            print(f"    Sample {si}: GT ops={combo}  Pred ops={'+'.join(OP_NAMES[p] for p in pred_ops)}  "
                  f"GT answer={gt_answer}  "
                  f"Det operands={n_det_operands}(need {n_operands})  "
                  f"Det ops={n_det_ops}")

            if det_ctx_with_op:
                expr_ops = det_ctx_with_op.get("expression_ops", [])
                print(f"           expr_ops={expr_ops[:n_ops_needed]}")

                # Check digit reading
                inp_pos = det_ctx_with_op.get("input_positions", [])
                n_input_pos = sum(1 for p in inp_pos if p >= 0)
                print(f"           input_positions valid={n_input_pos}")

    # --- CHECK: what does the encoder actually produce during inference? ---
    print(f"\n{'='*80}")
    print("  ENCODER OUTPUT CHECK — what expression_ops does the encoder produce?")
    print(f"{'='*80}")

    for tmpl in SYNTH_MULTI_TRAIN_TEMPLATES[:6]:
        ops_list = tmpl[0]
        combo = "+".join(OP_NAMES[o] for o in ops_list)
        print(f"\n  --- {combo} ---")

        for si in range(3):
            sample = build_multi_op_synthetic_sample(encoder, rng, templates=[tmpl], training=False)

            # Build batch WITHOUT GT metadata (like eval does)
            max_len = SEQ_LEN
            first_result = next((p for p in sample["result_positions"] if p >= 0), len(sample["input_ids"]))
            seq = list(sample["input_ids"][:first_result])
            cur = len(seq)
            pad = max_len - cur

            gen_batch = {
                "input_ids": torch.tensor([seq + [tokenizer.pad_token_id] * pad], dtype=torch.long),
                "attention_mask": torch.tensor([[1] * cur + [0] * pad], dtype=torch.long),
                "labels": torch.tensor([[-100] * max_len], dtype=torch.long),
                "program_mask": torch.tensor([[0] * max_len], dtype=torch.long),
                "is_general_arithmetic": torch.ones(1, dtype=torch.bool),
                "input_positions": torch.full((1, MAX_OPERANDS * MAX_DIGITS_PER_OPERAND), -1, dtype=torch.long),
                "input_abacus": torch.zeros((1, MAX_OPERANDS * MAX_DIGITS_PER_OPERAND), dtype=torch.long),
                "prediction_positions": torch.full((1, OUT_WIDTH), -1, dtype=torch.long),
                "expression_ops": torch.full((1, MAX_OPS, 4), OP_NOP, dtype=torch.long),
                "num_operands": torch.zeros(1, dtype=torch.long),
                "num_ops": torch.zeros(1, dtype=torch.long),
                "operator_positions": torch.full((1, MAX_OPS), -1, dtype=torch.long),
                "operator_types": torch.full((1, MAX_OPS), -1, dtype=torch.long),
                "result_abacus": torch.zeros((1, OUT_WIDTH), dtype=torch.long),
                "synth_op": torch.full((1,), -1, dtype=torch.long),
                "synth_ops": torch.full((1, MAX_OPS), -1, dtype=torch.long),
            }
            gen_batch = {k: v.to(device) for k, v in gen_batch.items()}

            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                output = model(gen_batch)

            # Check what the encoder actually produced
            state = model.state
            expr_ops = state.expression_ops
            if expr_ops is not None:
                expr_ops_list = expr_ops[0].cpu().tolist()
                valid_ops = [(op, l, r, t) for op, l, r, t in expr_ops_list if op != OP_NOP]
                n_ops_produced = len(valid_ops)
            else:
                valid_ops = []
                n_ops_produced = 0

            n_operands_det = int(state.num_operands[0].item()) if state.num_operands is not None else 0
            gt_ops_str = combo
            print(f"    Sample {si}: GT={gt_ops_str}  "
                  f"encoder n_operands={n_operands_det}  n_ops={n_ops_produced}  "
                  f"expr_ops={valid_ops}")


if __name__ == "__main__":
    main()

"""
Diagnostic script to analyze SoftBCPEngine readout features by class label.

Runs a trained phase3 checkpoint on validation examples and reports per-class
statistics for scalar features that should discriminate Known from Unknown:
  - delta_norm: L2 norm of the delta vector (post - pre propagation)
  - max_activation: peak value in query-weighted truth table
  - init_max: peak value in initial query-weighted truth table
  - convergence_gap: total absolute change in truth table during propagation

Usage:
    uv run python scripts/diagnostics/soft_bcp_features.py [--checkpoint PATH] [--max-records N]
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F

from embedded_programs.runtime import setup_environment, load_tokenizer
from embedded_programs.data.proofwriter import (
    iter_proofwriter_records,
    parse_proofwriter_record,
)
from embedded_programs.data.nli import NLIDataEncoder, collate_nli_examples, move_nli_batch
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import SoftBCPInputs
from embedded_programs.models.reasoning.soft_bcp_model import SoftBCPHybridGPT2

LABELS = ("Yes", "No", "Unknown")
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(LABELS)}
EVAL_BATCH_SIZE = 64
DTYPE = torch.bfloat16
LAYER_INDEX = 6
MODELS_DIR = Path("/home/data/models/embedded_programs/soft_bcp")


def build_eval_batch(tokenizer, samples, problems):
    prompt_lengths = [sample["prediction_positions"][0] + 1 for sample in samples]
    max_len = max(prompt_lengths)
    input_rows, attention_rows, pred_positions = [], [], []
    for sample, prompt_len in zip(samples, prompt_lengths):
        prefix = sample["input_ids"][:prompt_len]
        pad = max_len - prompt_len
        input_rows.append(prefix + [tokenizer.pad_token_id] * pad)
        attention_rows.append([1] * prompt_len + [0] * pad)
        pred_positions.append([prompt_len - 1])
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attention_rows, dtype=torch.long),
        "labels": torch.full((len(samples), max_len), -100, dtype=torch.long),
        "program_mask": torch.zeros((len(samples), max_len), dtype=torch.long),
        "prediction_positions": torch.tensor(pred_positions, dtype=torch.long),
        "answer_token_ids": torch.full((len(samples), 1), -1, dtype=torch.long),
        "num_answer_tokens": torch.ones(len(samples), dtype=torch.long),
        "depth": torch.tensor([s["depth"] for s in samples], dtype=torch.long),
        "is_nli": torch.ones(len(samples), dtype=torch.bool),
        "truncated_context": torch.tensor([s["truncated_context"] for s in samples], dtype=torch.bool),
        "truncated_question": torch.tensor([s["truncated_question"] for s in samples], dtype=torch.bool),
        "_meta": {
            "dataset": [s["dataset"] for s in samples],
            "task_type": [s["task_type"] for s in samples],
            "answer_space": [s["answer_space"] for s in samples],
            "record_id": [s["record_id"] for s in samples],
        },
        "_problems": {i: p for i, p in enumerate(problems)},
        "_oracle_answers": {},
    }


@torch.no_grad()
def collect_features(model, tokenizer, device, max_records=2000):
    """Run model on validation split, collect per-example features and labels."""
    model.eval()
    encoder = NLIDataEncoder(tokenizer)
    program = model.ep_layer

    features_by_class = {label: {"delta_norm": [], "max_act": [], "init_max": [], "conv_gap": []}
                         for label in LABELS}
    pred_counts = {label: {pred: 0 for pred in LABELS} for label in LABELS}

    pending_samples, pending_problems, pending_labels = [], [], []
    total = 0

    def flush():
        nonlocal total
        if not pending_samples:
            return
        batch = build_eval_batch(tokenizer, pending_samples, pending_problems)
        batch = move_nli_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            model(batch)

        output = program.last_soft_output
        if output is None:
            pending_samples.clear()
            pending_problems.clear()
            pending_labels.clear()
            return

        # Re-extract scalar features from the engine's internals
        # We access the slot encoder and engine directly
        active_hidden = batch["input_ids"]  # dummy — we already ran forward
        # The features are already computed in the output; extract from the readout
        # by re-running just the readout portion
        bcp_inputs = program.slot_encoder(
            model.gpt2.transformer.h[LAYER_INDEX].block(
                model.gpt2.transformer.h[LAYER_INDEX - 1].block(
                    model.gpt2.transformer.wte(batch["input_ids"])
                )[0] if False else  # skip — too complex
                torch.zeros(1)  # placeholder
            )[0] if False else torch.zeros(1),
            batch["attention_mask"],
        ) if False else None

        # Simpler: use the cached slot encoder output by re-running engine forward
        # Actually, the simplest: just re-run the slot encoder + engine on the active hidden states
        is_nli = batch["is_nli"]
        active = torch.where(is_nli)[0]
        if len(active) == 0:
            pending_samples.clear()
            pending_problems.clear()
            pending_labels.clear()
            return

        # Get hidden states by running through transformer
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            # We need the hidden states at the program layer — run through GPT2
            h = model.gpt2.transformer.wte(batch["input_ids"])
            h = h + model.gpt2.transformer.wpe(torch.arange(h.size(1), device=device))
            for i, block_wrapper in enumerate(model.gpt2.transformer.h):
                block = block_wrapper.block if hasattr(block_wrapper, 'block') else block_wrapper
                h = block(h)[0] if not isinstance(block(h), torch.Tensor) else block(h)
                if i == LAYER_INDEX - 1:
                    break

            active_hidden = h[active]
            active_mask = batch["attention_mask"][active]
            bcp_inputs = program.slot_encoder(active_hidden, active_mask)

            engine = program.soft_engine
            truth_table_init = bcp_inputs.truth_table
            truth_table = truth_table_init
            for _ in range(engine.n_steps):
                truth_table = engine.soft_forward_step(
                    truth_table, bcp_inputs.W_rule, bcp_inputs.W_cons,
                    bcp_inputs.thresholds, beta=program.beta,
                )

            query_weighted_tt = torch.einsum("bk,bkp->bp", bcp_inputs.query_entity, truth_table)
            query_weighted_tt_init = torch.einsum("bk,bkp->bp", bcp_inputs.query_entity, truth_table_init)
            delta = query_weighted_tt - query_weighted_tt_init

            delta_norm = delta.norm(dim=-1).cpu()
            max_act = query_weighted_tt.max(dim=-1).values.cpu()
            init_max_val = query_weighted_tt_init.max(dim=-1).values.cpu()
            conv_gap = (truth_table - truth_table_init).abs().sum(dim=(1, 2)).cpu()

        pred_indices = output.answer_logits.argmax(dim=-1).cpu().tolist()

        for local_idx in range(len(pending_labels)):
            label = pending_labels[local_idx]
            pred = LABELS[pred_indices[local_idx]]
            features_by_class[label]["delta_norm"].append(float(delta_norm[local_idx]))
            features_by_class[label]["max_act"].append(float(max_act[local_idx]))
            features_by_class[label]["init_max"].append(float(init_max_val[local_idx]))
            features_by_class[label]["conv_gap"].append(float(conv_gap[local_idx]))
            pred_counts[label][pred] += 1

        total += len(pending_labels)
        pending_samples.clear()
        pending_problems.clear()
        pending_labels.clear()

    for record in iter_proofwriter_records("validation"):
        if total + len(pending_samples) >= max_records:
            break
        answer = record.get("answer")
        if answer not in LABEL_TO_INDEX:
            continue
        try:
            problem = parse_proofwriter_record(record)
        except ValueError:
            continue
        sample = encoder.build_sample(record)
        pending_samples.append(sample)
        pending_problems.append(problem)
        pending_labels.append(answer)
        if len(pending_samples) >= EVAL_BATCH_SIZE:
            flush()
    flush()

    return features_by_class, pred_counts, total


def print_report(features_by_class, pred_counts, total):
    print(f"\n{'='*70}")
    print(f"SoftBCP Feature Diagnostics — {total} validation examples")
    print(f"{'='*70}")

    for label in LABELS:
        feats = features_by_class[label]
        n = len(feats["delta_norm"])
        if n == 0:
            print(f"\n{label}: no examples")
            continue
        print(f"\n{label} ({n} examples):")
        for fname in ["delta_norm", "max_act", "init_max", "conv_gap"]:
            vals = torch.tensor(feats[fname])
            print(f"  {fname:12s}: mean={vals.mean():.4f}  std={vals.std():.4f}  "
                  f"min={vals.min():.4f}  max={vals.max():.4f}")
        preds = pred_counts[label]
        pred_str = ", ".join(f"{k}={v}" for k, v in preds.items())
        acc = preds[label] / max(n, 1)
        print(f"  predictions : {pred_str}  (accuracy={acc:.3f})")

    print(f"\n{'='*70}")
    print("Feature separability (Unknown vs Known means):")
    for fname in ["delta_norm", "max_act", "init_max", "conv_gap"]:
        known_vals = (features_by_class["True"][fname] + features_by_class["False"][fname])
        unk_vals = features_by_class["Unknown"][fname]
        if known_vals and unk_vals:
            known_mean = sum(known_vals) / len(known_vals)
            unk_mean = sum(unk_vals) / len(unk_vals)
            print(f"  {fname:12s}: Known={known_mean:.4f}  Unknown={unk_mean:.4f}  "
                  f"gap={abs(known_mean - unk_mean):.4f}")
    print(f"{'='*70}")


def main():
    parser = argparse.ArgumentParser(description="Analyze SoftBCP readout features by class.")
    parser.add_argument("--checkpoint", type=str, default=str(MODELS_DIR / "phase3_final.pt"))
    parser.add_argument("--max-records", type=int, default=2000)
    args = parser.parse_args()

    setup_environment()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"Checkpoint not found: {ckpt_path}")
        print("Run training first or specify --checkpoint.")
        sys.exit(1)

    print(f"Loading checkpoint: {ckpt_path}")
    model = SoftBCPHybridGPT2(layer_index=LAYER_INDEX)
    model.load_checkpoint(ckpt_path)
    model.to(device)

    features_by_class, pred_counts, total = collect_features(
        model, tokenizer, device, max_records=args.max_records,
    )
    print_report(features_by_class, pred_counts, total)


if __name__ == "__main__":
    main()

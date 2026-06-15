"""Diagnostic probe: per-component extraction accuracy for Horn clause pipeline.

Loads a Phase 4 checkpoint, runs inference on synthetic + real ProofWriter
samples, and reports which component of the FactClassifier pipeline is failing.

Components probed:
  1. Position finding (entity + predicate token positions)
  2. Known gate (is-fact-stated sigmoid)
  3. Polarity (True vs False given known)
  4. Query head (entity + predicate identification)
  5. Rule extraction (W_rule, W_cons cell accuracy)
  6. End-to-end attribution (which component caused each failure?)
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from transformers import AutoTokenizer

# Project imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from embedded_programs.constants import QWEN_MODEL_NAME
from embedded_programs.compiled_models.reasoning.horn_clause_engine import (
    HornClauseEngine,
    PREDICATES,
    PRED_INDEX,
    N_PRED,
    N_UNARY,
)
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import (
    MAX_ENTITY_SLOTS,
    MAX_PRED_SLOTS,
    MAX_RULES,
)
from embedded_programs.data.proofwriter import (
    PROOFWRITER_ROOT,
    PWProblem,
    parse_proofwriter_record,
)
from embedded_programs.data.proofwriter_curriculum import (
    build_eval_batch,
    build_oracle_targets,
    encode_pw_natural_language,
    find_positions_in_ids,
    JsonlRandomAccess,
)
from embedded_programs.data.synthetic_horn_clause import SyntheticHornClauseSource
from embedded_programs.models.reasoning.horn_clause_model_qwen import (
    HornClauseHybridQwen,
)

CHECKPOINT_DIR = Path("/home/data/models/embedded_programs/qwen_horn_clause")
DEFAULT_CHECKPOINT = "phase4_real_ramp.pt"
N_SYNTHETIC = 200
N_REAL = 200


def pick_device() -> str:
    if not torch.cuda.is_available():
        return "cpu"
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        if free > 4 * 1024**3:  # need ~4GB free
            return f"cuda:{i}"
    return "cpu"


DEVICE = pick_device()


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def generate_synthetic_samples(
    tokenizer, engine: HornClauseEngine, n: int, seed: int = 1234,
) -> tuple[list[dict], list[PWProblem]]:
    """Generate n synthetic samples with oracle targets."""
    rng = random.Random(seed)
    source = SyntheticHornClauseSource(seed=seed, max_depth=2, max_entities=6, max_rules=4)
    samples, problems = [], []
    for _ in range(n * 3):  # over-generate to handle failures
        if len(samples) >= n:
            break
        try:
            record = source.sample(rng)
            problem = record["_problem"]
            sample = encode_pw_natural_language(record, tokenizer, rng)
            sample["_problem"] = problem
            oracle = build_oracle_targets(problem, engine)
            sample.update(oracle)
            samples.append(sample)
            problems.append(problem)
        except Exception:
            continue
    return samples[:n], problems[:n]


def generate_real_samples(
    tokenizer, engine: HornClauseEngine, n: int, seed: int = 5678,
) -> tuple[list[dict], list[PWProblem]]:
    """Load n real ProofWriter samples with oracle targets."""
    rng = random.Random(seed)
    real_source = JsonlRandomAccess(PROOFWRITER_ROOT / "test.jsonl")
    samples, problems = [], []
    for _ in range(n * 3):
        if len(samples) >= n:
            break
        try:
            record = real_source.sample(rng)
            problem = parse_proofwriter_record(record)
            sample = encode_pw_natural_language(record, tokenizer, rng)
            sample["_problem"] = problem
            oracle = build_oracle_targets(problem, engine)
            sample.update(oracle)
            samples.append(sample)
            problems.append(problem)
        except Exception:
            continue
    return samples[:n], problems[:n]


# ---------------------------------------------------------------------------
# Position finding audit
# ---------------------------------------------------------------------------

def audit_positions(
    samples: list[dict],
    problems: list[PWProblem],
    tokenizer,
    engine: HornClauseEngine,
    label: str,
) -> dict[str, Any]:
    """Count how many entity/predicate positions are found."""
    ent_found, ent_total = 0, 0
    pred_found, pred_total = 0, 0

    for sample, problem in zip(samples, problems):
        input_ids = sample["input_ids"]
        seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
        entities = engine._collect_entities(problem)

        for ent_name in entities:
            ent_total += 1
            pos = find_positions_in_ids(input_ids, seq_len, ent_name.title(), tokenizer)
            if pos >= 0:
                ent_found += 1

        for pred_name in PREDICATES:
            # Only count predicates that appear in the problem
            context_text = sample.get("_text", "")
            # Count all predicates for consistency with build_eval_batch
            pred_total += 1
            pos = find_positions_in_ids(input_ids, seq_len, pred_name, tokenizer)
            if pos >= 0:
                pred_found += 1

    return {
        "label": label,
        "ent_found": ent_found,
        "ent_total": ent_total,
        "pred_found": pred_found,
        "pred_total": pred_total,
    }


# ---------------------------------------------------------------------------
# Run model and collect diagnostics
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_probe(
    model: HornClauseHybridQwen,
    samples: list[dict],
    problems: list[PWProblem],
    tokenizer,
    engine: HornClauseEngine,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Run model on samples and collect per-component diagnostics."""
    all_known_logits_true = []  # known_logit values for truly-known cells
    all_known_logits_false = []  # known_logit values for truly-unknown cells
    all_polarity_correct = []  # per-cell polarity correctness where known gate is correct
    all_query_ent_correct = []
    all_query_pred_correct = []
    all_rule_cell_correct = []
    all_cons_cell_correct = []
    all_attribution = {
        "correct": 0,
        "wrong_query_entity": 0,
        "wrong_query_pred": 0,
        "wrong_truth_table": 0,
        "wrong_rules": 0,
    }
    total_samples = 0

    for start in range(0, len(samples), batch_size):
        end = min(start + batch_size, len(samples))
        batch_samples = samples[start:end]
        batch_problems = problems[start:end]

        batch = build_eval_batch(tokenizer, batch_samples, batch_problems)
        # Move tensors to device
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[k] = v.to(DEVICE)

        # Forward pass
        model.ep_layer.fact_classifier._probe_data = {}
        _ = model(batch)

        # Access stored diagnostics
        fc = model.ep_layer.fact_classifier
        known_logits = fc.last_known_logits.cpu()  # (n_active, K, P)
        fact_logits = fc.last_fact_logits.cpu()  # (n_active, K, P)
        query_ent_logits = fc.last_query_entity_logits.cpu()  # (n_active, K)
        query_pred_logits = fc.last_query_pred_logits.cpu()  # (n_active, 2*P)
        rule_logits_pos = fc.last_rule_logits_pos.cpu()  # (n_active, P, n_rules)
        rule_logits_neg = fc.last_rule_logits_neg.cpu()
        cons_logits_pos = fc.last_cons_logits_pos.cpu()  # (n_active, P, n_rules)
        cons_logits_neg = fc.last_cons_logits_neg.cpu()
        entity_mask = fc.last_entity_mask.cpu()
        pred_mask = fc.last_pred_mask.cpu()

        bcp_inputs = model.ep_layer.last_bcp_inputs

        for local_idx in range(len(batch_samples)):
            sample = batch_samples[local_idx]
            problem = batch_problems[local_idx]

            # Oracle targets
            known_target = torch.from_numpy(sample["_oracle_known_target"])  # (K, P)
            polarity_target = torch.from_numpy(sample["_oracle_polarity_target"])  # (K, P)
            known_mask_oracle = torch.from_numpy(sample["_oracle_known_mask"])  # (K, P)
            q_ent_target = sample["_query_entity_target"]
            q_pred_target = sample["_query_pred_target"]

            # --- Known gate analysis ---
            kl = known_logits[local_idx]  # (K, P)
            em = entity_mask[local_idx]  # (K,)
            pm = pred_mask[local_idx]  # (P,)
            valid_mask = known_mask_oracle  # (K, P) - where we have oracle supervision

            for e in range(int(em.sum().item())):
                for p in range(N_PRED):
                    if valid_mask[e, p] > 0.5:
                        logit_val = kl[e, p].item()
                        if known_target[e, p] > 0.5:
                            all_known_logits_true.append(logit_val)
                        else:
                            all_known_logits_false.append(logit_val)

            # --- Polarity analysis (where known gate is correct) ---
            known_pred = (torch.sigmoid(kl) > 0.5).float()
            polarity_pred = (torch.sigmoid(fact_logits[local_idx]) > 0.5).float()

            for e in range(int(em.sum().item())):
                for p in range(N_PRED):
                    if valid_mask[e, p] > 0.5 and known_target[e, p] > 0.5:
                        # Only check polarity where fact IS stated and known gate agrees
                        if known_pred[e, p] > 0.5:
                            correct = (polarity_pred[e, p] > 0.5) == (polarity_target[e, p] > 0.5)
                            all_polarity_correct.append(1.0 if correct else 0.0)

            # --- Query head analysis ---
            if q_ent_target >= 0 and q_ent_target < entity_mask.shape[1]:
                ent_pred = query_ent_logits[local_idx].argmax().item()
                all_query_ent_correct.append(1.0 if ent_pred == q_ent_target else 0.0)

            if q_pred_target >= 0:
                pred_pred = query_pred_logits[local_idx].argmax().item()
                all_query_pred_correct.append(1.0 if pred_pred == q_pred_target else 0.0)

            # --- Rule extraction analysis ---
            rule_target_pos = torch.from_numpy(sample["_oracle_rule_target_pos"])  # (P, R)
            rule_target_neg = torch.from_numpy(sample["_oracle_rule_target_neg"])
            cons_target_pos = torch.from_numpy(sample["_oracle_cons_target_pos"])  # (R, P)
            cons_target_neg = torch.from_numpy(sample["_oracle_cons_target_neg"])
            rule_mask = torch.from_numpy(sample["_oracle_rule_mask"])  # (P, R)
            cons_mask = torch.from_numpy(sample["_oracle_cons_mask"])  # (R, P)

            rl_pos_pred = (torch.sigmoid(rule_logits_pos[local_idx]) > 0.5).float()
            rl_neg_pred = (torch.sigmoid(rule_logits_neg[local_idx]) > 0.5).float()
            cl_pos_pred = (torch.sigmoid(cons_logits_pos[local_idx].T) > 0.5).float()  # (R, P)
            cl_neg_pred = (torch.sigmoid(cons_logits_neg[local_idx].T) > 0.5).float()

            for p in range(N_PRED):
                for r in range(MAX_RULES):
                    if rule_mask[p, r] > 0.5:
                        all_rule_cell_correct.append(
                            1.0 if rl_pos_pred[p, r] == (rule_target_pos[p, r] > 0.5) else 0.0
                        )
                        all_rule_cell_correct.append(
                            1.0 if rl_neg_pred[p, r] == (rule_target_neg[p, r] > 0.5) else 0.0
                        )

            for r in range(MAX_RULES):
                for p in range(N_PRED):
                    if cons_mask[r, p] > 0.5:
                        all_cons_cell_correct.append(
                            1.0 if cl_pos_pred[r, p] == (cons_target_pos[r, p] > 0.5) else 0.0
                        )
                        all_cons_cell_correct.append(
                            1.0 if cl_neg_pred[r, p] == (cons_target_neg[r, p] > 0.5) else 0.0
                        )

            # --- End-to-end attribution ---
            # Check which component(s) are wrong for this sample
            query_ent_ok = (q_ent_target >= 0 and
                            query_ent_logits[local_idx].argmax().item() == q_ent_target)
            query_pred_ok = (q_pred_target >= 0 and
                             query_pred_logits[local_idx].argmax().item() == q_pred_target)

            # Truth table correctness: compare known + polarity
            tt_ok = True
            for e in range(int(em.sum().item())):
                for p in range(N_PRED):
                    if valid_mask[e, p] > 0.5 and known_target[e, p] > 0.5:
                        if known_pred[e, p] < 0.5 or (polarity_pred[e, p] > 0.5) != (polarity_target[e, p] > 0.5):
                            tt_ok = False
                            break
                if not tt_ok:
                    break

            # Rules: check if any rule cell is wrong (only if rules exist)
            has_rules = rule_mask.sum() > 0
            rules_ok = True
            if has_rules:
                for p in range(N_PRED):
                    for r in range(MAX_RULES):
                        if rule_mask[p, r] > 0.5:
                            if rl_pos_pred[p, r] != (rule_target_pos[p, r] > 0.5):
                                rules_ok = False
                                break
                    if not rules_ok:
                        break

            if query_ent_ok and query_pred_ok and tt_ok and rules_ok:
                all_attribution["correct"] += 1
            elif not query_ent_ok:
                all_attribution["wrong_query_entity"] += 1
            elif not query_pred_ok:
                all_attribution["wrong_query_pred"] += 1
            elif not tt_ok:
                all_attribution["wrong_truth_table"] += 1
            elif not rules_ok:
                all_attribution["wrong_rules"] += 1

            total_samples += 1

    # Compute AUC for known gate
    known_auc = float("nan")
    if all_known_logits_true and all_known_logits_false:
        labels = [1] * len(all_known_logits_true) + [0] * len(all_known_logits_false)
        scores = all_known_logits_true + all_known_logits_false
        try:
            known_auc = roc_auc_score(labels, scores)
        except ValueError:
            pass

    # Fraction of cells with known > 0.5
    all_known = all_known_logits_true + all_known_logits_false
    frac_known_active = (
        sum(1 for x in all_known if 1.0 / (1.0 + np.exp(-x)) > 0.5) / max(len(all_known), 1)
    )

    return {
        "known_logit_true_mean": np.mean(all_known_logits_true) if all_known_logits_true else float("nan"),
        "known_logit_true_sigmoid": np.mean([1.0 / (1.0 + np.exp(-x)) for x in all_known_logits_true]) if all_known_logits_true else float("nan"),
        "known_logit_false_mean": np.mean(all_known_logits_false) if all_known_logits_false else float("nan"),
        "known_logit_false_sigmoid": np.mean([1.0 / (1.0 + np.exp(-x)) for x in all_known_logits_false]) if all_known_logits_false else float("nan"),
        "known_auc": known_auc,
        "frac_known_active": frac_known_active,
        "n_known_true_cells": len(all_known_logits_true),
        "n_known_false_cells": len(all_known_logits_false),
        "polarity_accuracy": np.mean(all_polarity_correct) if all_polarity_correct else float("nan"),
        "n_polarity_cells": len(all_polarity_correct),
        "query_entity_accuracy": np.mean(all_query_ent_correct) if all_query_ent_correct else float("nan"),
        "query_pred_accuracy": np.mean(all_query_pred_correct) if all_query_pred_correct else float("nan"),
        "rule_cell_accuracy": np.mean(all_rule_cell_correct) if all_rule_cell_correct else float("nan"),
        "cons_cell_accuracy": np.mean(all_cons_cell_correct) if all_cons_cell_correct else float("nan"),
        "n_rule_cells": len(all_rule_cell_correct),
        "n_cons_cells": len(all_cons_cell_correct),
        "attribution": all_attribution,
        "total_samples": total_samples,
    }


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------

def print_section(title: str, results: dict[str, Any], label: str, pos_audit: dict) -> None:
    n = results["total_samples"]
    print(f"\n--- Position Finding ({label}, N={n}) ---")
    print(f"  Entities:   {pos_audit['ent_found']}/{pos_audit['ent_total']}"
          f" ({100*pos_audit['ent_found']/max(pos_audit['ent_total'],1):.1f}%)")
    print(f"  Predicates: {pos_audit['pred_found']}/{pos_audit['pred_total']}"
          f" ({100*pos_audit['pred_found']/max(pos_audit['pred_total'],1):.1f}%)")

    print(f"\n--- Known Gate ({label}, N={n}) ---")
    print(f"  Mean known_logit (truly known cells):   {results['known_logit_true_mean']:.2f}"
          f"  (sigmoid: {results['known_logit_true_sigmoid']:.3f})"
          f"  [{results['n_known_true_cells']} cells]")
    print(f"  Mean known_logit (truly unknown cells): {results['known_logit_false_mean']:.2f}"
          f"  (sigmoid: {results['known_logit_false_sigmoid']:.3f})"
          f"  [{results['n_known_false_cells']} cells]")
    print(f"  Known gate AUC: {results['known_auc']:.3f}")
    print(f"  Fraction cells with known>0.5: {100*results['frac_known_active']:.1f}%")

    print(f"\n--- Polarity ({label}, N={n}) ---")
    print(f"  Polarity accuracy (where known gate correct): {100*results['polarity_accuracy']:.1f}%"
          f"  [{results['n_polarity_cells']} cells]")

    print(f"\n--- Query Head ({label}, N={n}) ---")
    print(f"  Query entity accuracy: {100*results['query_entity_accuracy']:.1f}%")
    print(f"  Query predicate accuracy: {100*results['query_pred_accuracy']:.1f}%")

    print(f"\n--- Rule Extraction ({label}, N={n}) ---")
    print(f"  W_rule cell accuracy: {100*results['rule_cell_accuracy']:.1f}%"
          f"  [{results['n_rule_cells']} cells]")
    print(f"  W_cons cell accuracy: {100*results['cons_cell_accuracy']:.1f}%"
          f"  [{results['n_cons_cells']} cells]")

    attr = results["attribution"]
    total = max(sum(attr.values()), 1)
    print(f"\n--- End-to-End Attribution ({label}, N={n}) ---")
    print(f"  Correct extraction:    {100*attr['correct']/total:.1f}%  ({attr['correct']}/{total})")
    print(f"  Wrong query entity:    {100*attr['wrong_query_entity']/total:.1f}%  ({attr['wrong_query_entity']}/{total})")
    print(f"  Wrong query pred:      {100*attr['wrong_query_pred']/total:.1f}%  ({attr['wrong_query_pred']}/{total})")
    print(f"  Wrong truth table:     {100*attr['wrong_truth_table']/total:.1f}%  ({attr['wrong_truth_table']}/{total})")
    print(f"  Wrong rules:           {100*attr['wrong_rules']/total:.1f}%  ({attr['wrong_rules']}/{total})")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Probe extraction pipeline components")
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT,
                        help="Checkpoint filename in qwen_horn_clause dir")
    parser.add_argument("--n-synthetic", type=int, default=N_SYNTHETIC)
    parser.add_argument("--n-real", type=int, default=N_REAL)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--save-json", type=str, default=None,
                        help="Path to save detailed JSON results")
    args = parser.parse_args()

    ckpt_path = CHECKPOINT_DIR / args.checkpoint
    print(f"=== Extraction Pipeline Diagnostic ===")
    print(f"Checkpoint: {ckpt_path}")
    print(f"Device: {DEVICE}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_NAME)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    engine = HornClauseEngine()

    # Load model (bfloat16 to save memory)
    print(f"\nLoading model (device={DEVICE})...")
    model = HornClauseHybridQwen()
    model.load_checkpoint(ckpt_path)
    if DEVICE != "cpu":
        model = model.to(dtype=torch.bfloat16).to(DEVICE)
    else:
        model = model.to(dtype=torch.float32)
    model.eval()

    # Set label tokens for logit boosting
    label_token_ids = {}
    for label in ("True", "False", "Unknown"):
        tids = tokenizer.encode(f" {label}", add_special_tokens=False)
        label_token_ids[label] = tids[0]
    model.set_label_tokens(label_token_ids)

    # Generate data
    print(f"\nGenerating {args.n_synthetic} synthetic samples...")
    synth_samples, synth_problems = generate_synthetic_samples(
        tokenizer, engine, args.n_synthetic,
    )
    print(f"  Got {len(synth_samples)} synthetic samples")

    print(f"Generating {args.n_real} real ProofWriter samples...")
    real_samples, real_problems = generate_real_samples(
        tokenizer, engine, args.n_real,
    )
    print(f"  Got {len(real_samples)} real samples")

    # Position finding audit (no model needed)
    synth_pos = audit_positions(synth_samples, synth_problems, tokenizer, engine, "Synthetic")
    real_pos = audit_positions(real_samples, real_problems, tokenizer, engine, "Real PW")

    # Run model probes
    print("\nRunning synthetic probe...")
    synth_results = run_probe(model, synth_samples, synth_problems, tokenizer, engine, args.batch_size)

    print("Running real PW probe...")
    real_results = run_probe(model, real_samples, real_problems, tokenizer, engine, args.batch_size)

    # Print results
    print("\n" + "=" * 60)
    print("=== Extraction Pipeline Diagnostic Results ===")
    print(f"Checkpoint: {ckpt_path.name}")
    print("=" * 60)

    print_section("Synthetic", synth_results, "Synthetic", synth_pos)
    print("\n" + "-" * 60)
    print_section("Real PW", real_results, "Real PW", real_pos)

    # Save JSON if requested
    if args.save_json:
        out = {
            "checkpoint": str(ckpt_path),
            "synthetic": {
                "positions": synth_pos,
                "results": {k: v if not isinstance(v, float) or not np.isnan(v) else None
                           for k, v in synth_results.items()},
            },
            "real": {
                "positions": real_pos,
                "results": {k: v if not isinstance(v, float) or not np.isnan(v) else None
                           for k, v in real_results.items()},
            },
        }
        with open(args.save_json, "w") as f:
            json.dump(out, f, indent=2, default=str)
        print(f"\nDetailed results saved to {args.save_json}")


if __name__ == "__main__":
    main()

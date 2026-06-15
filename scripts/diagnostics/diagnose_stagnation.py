"""Diagnose training stagnation after extraction plateau fix.

Walks the causal chain: TT accuracy → query identification → hard engine
answer → soft engine output → gradient flow, to find the first failure
point explaining why extract ≈ 0.35 and soft_loss ≈ 1.15 (random chance).

Usage:
    uv run python scripts/diagnostics/diagnose_stagnation.py
"""
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast

from embedded_programs.runtime import setup_environment, load_tokenizer
from embedded_programs.data.proofwriter import (
    iter_proofwriter_records,
    parse_proofwriter_record,
    PWProblem,
)
from embedded_programs.data.nli import NLIDataEncoder, move_nli_batch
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
)
from embedded_programs.compiled_models.reasoning.hard_matrix_engine import HardMatrixEngine
from embedded_programs.compiled_models.reasoning.horn_clause_program import LABELS
from embedded_programs.models.reasoning.horn_clause_model import HornClauseHybridGPT2
from scripts.train.gpt2_horn_clause.train_gpt2_horn_clause import (
    build_eval_batch,
    _find_positions_in_ids,
    HC_LABEL_TO_INDEX,
    DTYPE,
)

CHECKPOINT = Path("/home/data/models/embedded_programs/horn_clause/phase3_final.pt")
if not CHECKPOINT.exists():
    CHECKPOINT = Path("/home/data/models/embedded_programs/horn_clause/phase2_final.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
N_EXAMPLES = 200
LABEL_NAMES = {0: "True", 1: "False", 2: "Unknown"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _header(label: str) -> None:
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")


def load_model(tokenizer):
    if not CHECKPOINT.exists():
        print(f"ERROR: No checkpoint at {CHECKPOINT}")
        sys.exit(1)
    model = HornClauseHybridGPT2()
    label_token_ids = {
        label: tokenizer.encode(f" {label}", add_special_tokens=False)[0]
        for label in LABELS
    }
    model.set_label_tokens(label_token_ids)
    model.load_checkpoint(CHECKPOINT)
    model.to(DEVICE)
    return model


def collect_examples(tokenizer, n=N_EXAMPLES):
    """Collect validation ProofWriter examples with oracle targets."""
    encoder = NLIDataEncoder(tokenizer)
    engine = HornClauseEngine()
    examples = []
    for record in iter_proofwriter_records("validation"):
        if len(examples) >= n:
            break
        try:
            problem = parse_proofwriter_record(record)
            sample = encoder.build_sample(record)
            sample["_problem"] = problem
            oracle_label = engine.solve(problem)
            sample["_oracle_answer"] = HC_LABEL_TO_INDEX[oracle_label]
            text_answer = record.get("answer")
            if text_answer in HC_LABEL_TO_INDEX:
                sample["_text_answer"] = HC_LABEL_TO_INDEX[text_answer]

            input_ids = sample["input_ids"]
            seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
            entities = engine._collect_entities(problem)

            sample["_entity_positions"] = [
                _find_positions_in_ids(input_ids, seq_len, ent.title(), tokenizer)
                for ent in entities
            ]
            sample["_predicate_positions"] = [
                _find_positions_in_ids(input_ids, seq_len, pred, tokenizer)
                for pred in PREDICATES
            ]

            # Oracle truth table
            ent_idx = {name: i for i, name in enumerate(entities)}
            n_ent = len(entities)
            oracle_tt = np.zeros((n_ent, N_UNARY))
            engine._encode_facts(oracle_tt, problem.facts, ent_idx)
            target_tt = np.zeros((MAX_ENTITY_SLOTS, 2 * MAX_PRED_SLOTS), dtype=np.float32)
            target_tt[:n_ent, :N_PRED] = oracle_tt[:, :N_PRED]
            tt_mask = np.zeros((MAX_ENTITY_SLOTS, 2 * MAX_PRED_SLOTS), dtype=np.float32)
            tt_mask[:n_ent, :N_PRED] = 1.0
            sample["_oracle_tt"] = target_tt
            sample["_oracle_tt_mask"] = tt_mask

            q_ent_target = ent_idx.get(problem.query.subject, -1)
            q_pred_target = PRED_INDEX.get(problem.query.relation, -1)
            if q_pred_target >= 0 and problem.query.negated:
                q_pred_target += MAX_PRED_SLOTS
            sample["_query_entity_target"] = q_ent_target
            sample["_query_pred_target"] = q_pred_target
            sample["_entities"] = entities
            examples.append(sample)
        except (ValueError, KeyError):
            continue
    return examples


def run_model_batches(model, tokenizer, examples):
    """Run model on all examples, collect per-example predictions.

    Returns list of dicts with keys:
        pred_tt, query_entity, query_pred, oracle_tt, oracle_tt_mask,
        oracle_answer, query_entity_target, query_pred_target, soft_output
    """
    model.eval()
    results = []

    for start in range(0, len(examples), BATCH_SIZE):
        chunk = examples[start:start + BATCH_SIZE]
        if not chunk:
            break

        problems = [ex["_problem"] for ex in chunk]
        batch = build_eval_batch(tokenizer, chunk, problems)
        oracle_tt_targets = {}
        for idx, ex in enumerate(chunk):
            oracle_tt_targets[idx] = (
                torch.from_numpy(ex["_oracle_tt"]),
                torch.from_numpy(ex["_oracle_tt_mask"]),
            )
        batch["_oracle_tt_targets"] = oracle_tt_targets
        batch = move_nli_batch(batch, DEVICE)

        old_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                _ = model(batch)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = old_tf32

        bcp_inputs = model.ep_layer.last_bcp_inputs
        soft_output = model.ep_layer.last_soft_output
        if bcp_inputs is None:
            continue

        pred_tt = bcp_inputs.truth_table.float().detach().cpu().numpy()
        q_ent = bcp_inputs.query_entity.float().detach().cpu().numpy()
        q_pred = bcp_inputs.query_pred.float().detach().cpu().numpy()
        soft_answer = soft_output.answer_logits.float().detach().cpu().numpy() if soft_output else None
        soft_known = soft_output.known_logits.float().detach().cpu().numpy() if soft_output else None
        soft_polarity = soft_output.polarity_logits.float().detach().cpu().numpy() if soft_output else None

        for idx, ex in enumerate(chunk):
            if idx >= pred_tt.shape[0]:
                break
            results.append({
                "pred_tt": pred_tt[idx],
                "query_entity": q_ent[idx],
                "query_pred": q_pred[idx],
                "oracle_tt": ex["_oracle_tt"],
                "oracle_tt_mask": ex["_oracle_tt_mask"],
                "oracle_answer": ex["_oracle_answer"],
                "query_entity_target": ex["_query_entity_target"],
                "query_pred_target": ex["_query_pred_target"],
                "entities": ex["_entities"],
                "problem": ex["_problem"],
                "soft_answer": soft_answer[idx] if soft_answer is not None else None,
                "soft_known": soft_known[idx] if soft_known is not None else None,
                "soft_polarity": soft_polarity[idx] if soft_polarity is not None else None,
            })

    return results


# ---------------------------------------------------------------------------
# Q1: Per-cell truth table accuracy breakdown
# ---------------------------------------------------------------------------

def q1_truth_table_accuracy(results):
    _header("Q1: Per-cell truth table accuracy breakdown")

    all_pred = []
    all_oracle = []
    query_cell_correct = 0
    query_cell_total = 0
    per_pred_correct = Counter()
    per_pred_total = Counter()

    for r in results:
        mask = r["oracle_tt_mask"]
        oracle = r["oracle_tt"]
        pred = r["pred_tt"]

        # Supervised cells
        m = mask > 0.5
        oracle_flat = oracle[m]
        pred_flat = pred[m]
        all_pred.append(pred_flat)
        all_oracle.append(oracle_flat)

        # Per-predicate breakdown
        n_ent = int(mask[:, 0].sum())
        for p_i in range(N_PRED):
            for e_i in range(n_ent):
                if mask[e_i, p_i] > 0.5:
                    correct = ((pred[e_i, p_i] > 0.5) == (oracle[e_i, p_i] > 0.5))
                    per_pred_correct[PREDICATES[p_i]] += int(correct)
                    per_pred_total[PREDICATES[p_i]] += 1

        # Query cell accuracy
        q_ent = r["query_entity_target"]
        q_pred = r["query_pred_target"]
        if q_ent >= 0 and q_pred >= 0:
            # Map query_pred to the supervised column (positive half only for now)
            col = q_pred if q_pred < MAX_PRED_SLOTS else q_pred - MAX_PRED_SLOTS
            if col < N_PRED and q_ent < MAX_ENTITY_SLOTS and mask[q_ent, col] > 0.5:
                query_cell_total += 1
                pred_val = pred[q_ent, col]
                oracle_val = oracle[q_ent, col]
                if (pred_val > 0.5) == (oracle_val > 0.5):
                    query_cell_correct += 1

    pred_flat = np.concatenate(all_pred)
    oracle_flat = np.concatenate(all_oracle)

    # Overall accuracy
    pred_binary = (pred_flat > 0.5).astype(float)
    accuracy = (pred_binary == (oracle_flat > 0.5)).mean()

    # Split by oracle value
    pos_mask = oracle_flat > 0.5
    neg_mask = ~pos_mask
    pos_acc = (pred_flat[pos_mask] > 0.5).mean() if pos_mask.any() else float('nan')
    neg_acc = (pred_flat[neg_mask] < 0.5).mean() if neg_mask.any() else float('nan')

    print(f"  Overall per-cell accuracy:    {accuracy:.4f} ({len(pred_flat)} cells)")
    print(f"  Oracle=1 cells: recall        {pos_acc:.4f} (pred>0.5 when oracle=1)")
    print(f"  Oracle=0 cells: specificity   {neg_acc:.4f} (pred<0.5 when oracle=0)")
    print(f"  Predicted value stats:        mean={pred_flat.mean():.4f}, std={pred_flat.std():.4f}")
    print(f"  Where oracle=1: pred mean     {pred_flat[pos_mask].mean():.4f}" if pos_mask.any() else "")
    print(f"  Where oracle=0: pred mean     {pred_flat[neg_mask].mean():.4f}" if neg_mask.any() else "")

    print(f"\n  Query cell accuracy:          {query_cell_correct}/{query_cell_total} "
          f"({100*query_cell_correct/max(query_cell_total,1):.1f}%)")

    # Per-predicate accuracy (sorted worst to best)
    print(f"\n  Per-predicate accuracy:")
    pred_accs = []
    for pred_name in PREDICATES:
        total = per_pred_total[pred_name]
        if total > 0:
            acc = per_pred_correct[pred_name] / total
            pred_accs.append((pred_name, acc, total))
    pred_accs.sort(key=lambda x: x[1])
    for name, acc, total in pred_accs:
        marker = " **" if acc < 0.7 else ""
        print(f"    {name:10s}: {acc:.3f} ({total} cells){marker}")

    if accuracy > 0.85 and query_cell_correct / max(query_cell_total, 1) < 0.7:
        print("\n  ** KEY FINDING: Overall TT accuracy is good but query cell accuracy is poor.")
        print("     Errors may be concentrated on the specific cells the engine looks up.")


# ---------------------------------------------------------------------------
# Q2: Query identification accuracy
# ---------------------------------------------------------------------------

def q2_query_identification(results):
    _header("Q2: Query identification accuracy")

    ent_correct = 0
    pred_correct = 0
    both_correct = 0
    total = 0
    ent_confusion = Counter()  # (predicted, target) pairs
    pred_confusion = Counter()

    for r in results:
        q_ent_target = r["query_entity_target"]
        q_pred_target = r["query_pred_target"]
        if q_ent_target < 0 or q_pred_target < 0:
            continue

        total += 1
        q_ent_pred = int(r["query_entity"].argmax())
        q_pred_pred = int(r["query_pred"].argmax())

        ent_ok = (q_ent_pred == q_ent_target)
        pred_ok = (q_pred_pred == q_pred_target)

        if ent_ok:
            ent_correct += 1
        else:
            ent_confusion[(q_ent_pred, q_ent_target)] += 1
        if pred_ok:
            pred_correct += 1
        else:
            pred_confusion[(q_pred_pred, q_pred_target)] += 1
        if ent_ok and pred_ok:
            both_correct += 1

    print(f"  Total examples with valid query targets: {total}")
    print(f"  Entity correct:    {ent_correct}/{total} ({100*ent_correct/max(total,1):.1f}%)")
    print(f"  Predicate correct: {pred_correct}/{total} ({100*pred_correct/max(total,1):.1f}%)")
    print(f"  Both correct:      {both_correct}/{total} ({100*both_correct/max(total,1):.1f}%)")

    if ent_correct < total:
        print(f"\n  Top entity mismatches (pred→target): ", end="")
        top_ent = ent_confusion.most_common(5)
        print(", ".join(f"{p}→{t} ({c}x)" for (p, t), c in top_ent))

    if pred_correct < total:
        print(f"  Top predicate mismatches (pred→target): ", end="")
        top_pred = pred_confusion.most_common(5)
        items = []
        for (p, t), c in top_pred:
            p_name = PREDICATES[p] if p < N_PRED else f"neg_{PREDICATES[p - MAX_PRED_SLOTS]}" if p < 2 * MAX_PRED_SLOTS and (p - MAX_PRED_SLOTS) < N_PRED else f"slot_{p}"
            t_name = PREDICATES[t] if t < N_PRED else f"neg_{PREDICATES[t - MAX_PRED_SLOTS]}" if t < 2 * MAX_PRED_SLOTS and (t - MAX_PRED_SLOTS) < N_PRED else f"slot_{t}"
            items.append(f"{p_name}→{t_name} ({c}x)")
        print(", ".join(items))

    # Entropy of query distributions (is model confident or uncertain?)
    ent_entropies = []
    pred_entropies = []
    for r in results:
        q_ent = r["query_entity"]
        q_pred = r["query_pred"]
        # Entropy
        q_ent_p = q_ent[q_ent > 1e-8]
        ent_entropies.append(-(q_ent_p * np.log(q_ent_p)).sum())
        q_pred_p = q_pred[q_pred > 1e-8]
        pred_entropies.append(-(q_pred_p * np.log(q_pred_p)).sum())

    print(f"\n  Query entity entropy:  mean={np.mean(ent_entropies):.3f} (0=certain, high=uncertain)")
    print(f"  Query pred entropy:    mean={np.mean(pred_entropies):.3f}")

    if ent_correct / max(total, 1) < 0.7:
        print("\n  ** KEY FINDING: Entity identification is poor — hard engine looks up wrong row.")
    if pred_correct / max(total, 1) < 0.7:
        print("  ** KEY FINDING: Predicate identification is poor — hard engine looks up wrong column.")


# ---------------------------------------------------------------------------
# Q3: Hard engine answer conditioned on TT and query correctness
# ---------------------------------------------------------------------------

def q3_conditioned_accuracy(results):
    _header("Q3: Hard engine answer vs oracle, conditioned on TT and query correctness")

    hard_engine = HardMatrixEngine()
    n_preds = MAX_PRED_SLOTS

    groups = {
        "TT_ok+Q_ok": {"correct": 0, "total": 0},
        "TT_ok+Q_wrong": {"correct": 0, "total": 0},
        "TT_wrong+Q_ok": {"correct": 0, "total": 0},
        "TT_wrong+Q_wrong": {"correct": 0, "total": 0},
    }

    for r in results:
        q_ent_target = r["query_entity_target"]
        q_pred_target = r["query_pred_target"]
        if q_ent_target < 0 or q_pred_target < 0:
            continue

        oracle_answer = r["oracle_answer"]

        # Check query correctness
        q_ent_pred = int(r["query_entity"].argmax())
        q_pred_pred = int(r["query_pred"].argmax())
        query_ok = (q_ent_pred == q_ent_target) and (q_pred_pred == q_pred_target)

        # Check TT query cell correctness
        col = q_pred_target if q_pred_target < MAX_PRED_SLOTS else q_pred_target - MAX_PRED_SLOTS
        if col < N_PRED and q_ent_target < MAX_ENTITY_SLOTS:
            pred_val = r["pred_tt"][q_ent_target, col]
            oracle_val = r["oracle_tt"][q_ent_target, col]
            tt_ok = (pred_val > 0.5) == (oracle_val > 0.5)
        else:
            tt_ok = False

        # Hard engine answer using predicted TT and predicted query
        pred_tt_binary = (r["pred_tt"] > 0.5).astype(float)
        zero_W = np.zeros((2 * n_preds, 1))
        zero_C = np.zeros((1, 2 * n_preds))
        zero_T = np.array([1.0])
        hard_answer = hard_engine.solve(
            pred_tt_binary, zero_W, zero_C, zero_T,
            q_ent_pred, q_pred_pred, n_steps=0,
        )

        group_key = f"TT_{'ok' if tt_ok else 'wrong'}+Q_{'ok' if query_ok else 'wrong'}"
        groups[group_key]["total"] += 1
        if hard_answer == oracle_answer:
            groups[group_key]["correct"] += 1

    print(f"  {'Group':<20s} {'Correct':>8s} {'Total':>6s} {'Accuracy':>9s}")
    print(f"  {'-'*45}")
    for key, g in groups.items():
        if g["total"] > 0:
            acc = g["correct"] / g["total"]
            print(f"  {key:<20s} {g['correct']:>8d} {g['total']:>6d} {acc:>8.1%}")
        else:
            print(f"  {key:<20s} {'—':>8s} {0:>6d} {'—':>9s}")

    # Overall hard engine accuracy
    total = sum(g["total"] for g in groups.values())
    correct = sum(g["correct"] for g in groups.values())
    print(f"\n  Overall hard engine accuracy: {correct}/{total} ({100*correct/max(total,1):.1f}%)")

    tt_ok_q_ok = groups["TT_ok+Q_ok"]
    if tt_ok_q_ok["total"] > 0 and tt_ok_q_ok["correct"] / tt_ok_q_ok["total"] < 0.9:
        print("  ** KEY FINDING: Even when TT and query are both correct, accuracy is low.")
        print("     This suggests the complementary sigmoid or hard engine logic has a bug.")


# ---------------------------------------------------------------------------
# Q4: Complementary sigmoid analysis
# ---------------------------------------------------------------------------

def q4_complementary_sigmoid(results):
    _header("Q4: Complementary sigmoid analysis")

    # The truth table has columns [0..P-1] = sigmoid(logits) and [P..2P-1] = sigmoid(-logits)
    # For a cell with logit=x: positive = sigmoid(x), negative = sigmoid(-x) = 1 - sigmoid(x)
    # After discretization at 0.5: they're always complementary (one is 1, the other is 0)
    # UNLESS the logit is exactly 0, in which case both are 0.5 -> both round to... depends on >0.5 check

    n_preds = MAX_PRED_SLOTS
    logit_like_values = []  # estimated logits from sigmoid values
    borderline_count = 0
    total_supervised = 0

    # Check answer bias from complementary structure
    always_true = 0
    always_false = 0
    always_unknown = 0
    total_checked = 0

    for r in results:
        mask = r["oracle_tt_mask"]
        pred_tt = r["pred_tt"]
        n_ent = int(mask[:, 0].sum())

        for e_i in range(n_ent):
            for p_i in range(N_PRED):
                if mask[e_i, p_i] > 0.5:
                    total_supervised += 1
                    pos_val = pred_tt[e_i, p_i]           # sigmoid(logit)
                    neg_val = pred_tt[e_i, p_i + n_preds]  # sigmoid(-logit)

                    # Check complementarity
                    if abs(pos_val + neg_val - 1.0) > 0.01:
                        # Not complementary — something unexpected
                        pass

                    # Check borderline
                    if 0.4 <= pos_val <= 0.6:
                        borderline_count += 1

                    # Estimate logit
                    if 0.001 < pos_val < 0.999:
                        logit = np.log(pos_val / (1 - pos_val))
                        logit_like_values.append(logit)

        # What does the hard engine see for this example?
        q_ent = int(r["query_entity"].argmax())
        q_pred = int(r["query_pred"].argmax())
        pred_tt_binary = (pred_tt > 0.5).astype(float)

        if q_pred < n_preds:
            true_idx = q_pred
            false_idx = q_pred + n_preds
        else:
            true_idx = q_pred
            false_idx = q_pred - n_preds

        if q_ent < pred_tt_binary.shape[0]:
            total_checked += 1
            pos_set = pred_tt_binary[q_ent, true_idx] > 0.5
            neg_set = pred_tt_binary[q_ent, false_idx] > 0.5
            if pos_set:
                always_true += 1
            elif neg_set:
                always_false += 1
            else:
                always_unknown += 1

    print(f"  Supervised cells analyzed: {total_supervised}")
    print(f"  Borderline cells [0.4, 0.6]: {borderline_count} ({100*borderline_count/max(total_supervised,1):.1f}%)")

    if logit_like_values:
        logits = np.array(logit_like_values)
        print(f"  Estimated logit distribution: mean={logits.mean():.3f}, std={logits.std():.3f}")
        print(f"    |logit| < 0.5: {(np.abs(logits) < 0.5).mean():.1%} (these are near-uncertain)")
        print(f"    logit < -1:    {(logits < -1).mean():.1%} (confident negative)")
        print(f"    logit > 1:     {(logits > 1).mean():.1%} (confident positive)")

    print(f"\n  Hard engine answer distribution (from predicted TT + predicted query):")
    print(f"    True:    {always_true}/{total_checked} ({100*always_true/max(total_checked,1):.1f}%)")
    print(f"    False:   {always_false}/{total_checked} ({100*always_false/max(total_checked,1):.1f}%)")
    print(f"    Unknown: {always_unknown}/{total_checked} ({100*always_unknown/max(total_checked,1):.1f}%)")

    if always_unknown / max(total_checked, 1) > 0.8:
        print("  ** KEY FINDING: Hard engine returns Unknown for most examples.")
        print("     If logits are near-negative (sigmoid ≈ 0), both positive and negative")
        print("     columns are 0 after discretization → always Unknown.")
    elif always_true / max(total_checked, 1) > 0.8:
        print("  ** KEY FINDING: Hard engine returns True for most examples — all-positive bias.")


# ---------------------------------------------------------------------------
# Q5: SoftBCPEngine output analysis
# ---------------------------------------------------------------------------

def q5_soft_engine_output(results):
    _header("Q5: SoftBCPEngine output analysis")

    soft_answers = []
    known_logits_list = []
    polarity_logits_list = []

    for r in results:
        if r["soft_answer"] is not None:
            soft_answers.append(r["soft_answer"])
        if r["soft_known"] is not None:
            known_logits_list.append(r["soft_known"])
        if r["soft_polarity"] is not None:
            polarity_logits_list.append(r["soft_polarity"])

    if not soft_answers:
        print("  No soft engine outputs collected!")
        return

    soft_answers = np.array(soft_answers)
    known_logits = np.array(known_logits_list)
    polarity_logits = np.array(polarity_logits_list)

    # Answer distribution from soft engine
    soft_preds = soft_answers.argmax(axis=1)
    soft_dist = Counter(soft_preds.tolist())
    print(f"  Soft engine answer distribution:")
    for label_idx in range(3):
        count = soft_dist.get(label_idx, 0)
        print(f"    {LABEL_NAMES[label_idx]:8s}: {count} ({100*count/len(soft_preds):.1f}%)")

    # Known/Unknown head analysis
    known_probs = 1 / (1 + np.exp(-(known_logits[:, 0] - known_logits[:, 1])))
    print(f"\n  Known head P(Known): mean={known_probs.mean():.4f}, std={known_probs.std():.4f}")
    print(f"    P(Known) > 0.5: {(known_probs > 0.5).mean():.1%}")

    # Polarity head analysis
    polarity_probs = 1 / (1 + np.exp(-(polarity_logits[:, 0] - polarity_logits[:, 1])))
    print(f"  Polarity head P(True): mean={polarity_probs.mean():.4f}, std={polarity_probs.std():.4f}")
    print(f"    P(True) > 0.5: {(polarity_probs > 0.5).mean():.1%}")

    # Answer logits statistics
    print(f"\n  Answer logits (log-probs) stats:")
    for i, name in LABEL_NAMES.items():
        vals = soft_answers[:, i]
        print(f"    {name:8s}: mean={vals.mean():.4f}, std={vals.std():.4f}")

    # Accuracy of soft engine vs oracle
    oracle_answers = np.array([r["oracle_answer"] for r in results if r["soft_answer"] is not None])
    soft_correct = (soft_preds == oracle_answers).mean()
    print(f"\n  Soft engine accuracy vs oracle: {soft_correct:.4f}")
    random_chance = 1.0 / 3.0
    print(f"  Random chance: {random_chance:.4f}")

    if abs(soft_correct - random_chance) < 0.05:
        print("  ** KEY FINDING: Soft engine accuracy is at random chance.")
        print("     The soft path (10 propagation steps) is not learning.")

    # Cross-entropy of soft engine predictions vs oracle
    soft_ce = -np.mean([soft_answers[i, oracle_answers[i]] for i in range(len(oracle_answers))])
    print(f"  Soft engine cross-entropy: {soft_ce:.4f} (random chance = {-np.log(1/3):.4f})")


# ---------------------------------------------------------------------------
# Q6: Hard engine answer distribution
# ---------------------------------------------------------------------------

def q6_hard_engine_distribution(results):
    _header("Q6: Hard engine answer distribution vs oracle")

    hard_engine = HardMatrixEngine()
    n_preds = MAX_PRED_SLOTS

    hard_answers = []
    oracle_answers = []

    for r in results:
        q_ent = int(r["query_entity"].argmax())
        q_pred = int(r["query_pred"].argmax())
        pred_tt_binary = (r["pred_tt"] > 0.5).astype(float)
        zero_W = np.zeros((2 * n_preds, 1))
        zero_C = np.zeros((1, 2 * n_preds))
        zero_T = np.array([1.0])
        answer = hard_engine.solve(
            pred_tt_binary, zero_W, zero_C, zero_T,
            q_ent, q_pred, n_steps=0,
        )
        hard_answers.append(answer)
        oracle_answers.append(r["oracle_answer"])

    hard_answers = np.array(hard_answers)
    oracle_answers = np.array(oracle_answers)

    print(f"  Hard engine answer distribution:")
    for label_idx in range(3):
        h_count = (hard_answers == label_idx).sum()
        o_count = (oracle_answers == label_idx).sum()
        print(f"    {LABEL_NAMES[label_idx]:8s}: hard={h_count} ({100*h_count/len(hard_answers):.1f}%), "
              f"oracle={o_count} ({100*o_count/len(oracle_answers):.1f}%)")

    hard_acc = (hard_answers == oracle_answers).mean()
    print(f"\n  Hard engine accuracy: {hard_acc:.4f}")

    # Confusion matrix
    print(f"\n  Confusion matrix (rows=oracle, cols=hard):")
    print(f"  {'':12s} {'True':>8s} {'False':>8s} {'Unknown':>8s}")
    for o_idx in range(3):
        row = []
        for h_idx in range(3):
            count = ((oracle_answers == o_idx) & (hard_answers == h_idx)).sum()
            row.append(count)
        print(f"  {LABEL_NAMES[o_idx]:12s} {row[0]:>8d} {row[1]:>8d} {row[2]:>8d}")

    # Check if one class dominates
    dominant = Counter(hard_answers.tolist()).most_common(1)[0]
    if dominant[1] / len(hard_answers) > 0.7:
        print(f"\n  ** KEY FINDING: Hard engine outputs '{LABEL_NAMES[dominant[0]]}' for "
              f"{100*dominant[1]/len(hard_answers):.0f}% of examples — structural bias.")


# ---------------------------------------------------------------------------
# Q7: Gradient flow from soft_loss
# ---------------------------------------------------------------------------

def q7_gradient_flow(model, tokenizer, examples):
    _header("Q7: Gradient flow from soft_loss → FactClassifier")
    model.train()

    chunk = examples[:BATCH_SIZE]
    problems = [ex["_problem"] for ex in chunk]
    batch = build_eval_batch(tokenizer, chunk, problems)
    oracle_tt_targets = {}
    oracle_answers = {}
    for idx, ex in enumerate(chunk):
        oracle_tt_targets[idx] = (
            torch.from_numpy(ex["_oracle_tt"]),
            torch.from_numpy(ex["_oracle_tt_mask"]),
        )
        oracle_answers[idx] = ex["_oracle_answer"]
    batch["_oracle_tt_targets"] = oracle_tt_targets
    batch = move_nli_batch(batch, DEVICE)

    model.zero_grad()

    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            _ = model(batch)

        soft_loss = model.ep_layer.soft_answer_loss(oracle_answers)
        fact_loss = model.ep_layer.fact_classification_loss(oracle_tt_targets)
        print(f"  soft_loss: {soft_loss.item():.4f}")
        print(f"  fact_loss: {fact_loss.item():.4f}")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32

    if soft_loss.item() == 0.0:
        print("  ** soft_loss is exactly 0 — no oracle targets matched. Cannot check gradients.")
        model.eval()
        return

    soft_loss.backward()

    groups = {
        "fact_bilinear": [],
        "known_bilinear": [],
        "entity_proj": [],
        "pred_proj": [],
        "query_entity_head": [],
        "query_pred_head": [],
        "rule_head": [],
        "cons_head": [],
        "soft_engine.known_head": [],
        "soft_engine.polarity_head": [],
    }

    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        for group_name in groups:
            if group_name.replace(".", "/") in name.replace(".", "/") or group_name in name:
                groups[group_name].append(param.grad.norm().item())

    print(f"\n  Gradient norms from soft_loss backward:")
    for group_name, norms in groups.items():
        if norms:
            total_norm = np.sqrt(sum(n**2 for n in norms))
            print(f"    {group_name:30s}: {total_norm:.6f} ({len(norms)} params)")
        else:
            print(f"    {group_name:30s}: NO GRADIENTS")

    # Check if gradients reach the fact classifier
    fc_groups = ["fact_bilinear", "entity_proj", "pred_proj"]
    fc_has_grad = any(groups[g] and sum(groups[g]) > 0 for g in fc_groups)
    engine_groups = ["soft_engine.known_head", "soft_engine.polarity_head"]
    engine_has_grad = any(groups[g] and sum(groups[g]) > 0 for g in engine_groups)

    if engine_has_grad and not fc_has_grad:
        print("\n  ** KEY FINDING: Gradients from soft_loss reach the soft engine heads")
        print("     but NOT the FactClassifier (fact_bilinear, entity_proj, pred_proj).")
        print("     The soft path cannot improve the truth table — it only trains readout heads.")
    elif not engine_has_grad:
        print("\n  ** KEY FINDING: No gradients from soft_loss reach even the engine heads.")
    else:
        print("\n  OK: Gradients flow from soft_loss through to FactClassifier.")

    model.eval()


# ---------------------------------------------------------------------------
# Q8: Known gate statistics
# ---------------------------------------------------------------------------

def q8_known_gate(results):
    _header("Q8: Known gate statistics")

    # Reconstruct known gate values from truth table:
    # known * polarity = tt[:, :P] and known * (1-polarity) = tt[:, P:]
    # So known = tt[:, :P] + tt[:, P:] (approximately, before discretization)
    n_preds = MAX_PRED_SLOTS

    known_vals = []
    oracle_known = []
    total_cells = 0
    known_gt_half = 0

    for r in results:
        mask = r["oracle_tt_mask"]
        oracle = r["oracle_tt"]
        pred_tt = r["pred_tt"]
        n_ent = int(mask[:, 0].sum())

        for e_i in range(n_ent):
            for p_i in range(N_PRED):
                if mask[e_i, p_i] > 0.5:
                    total_cells += 1
                    # Approximate known = pos_col + neg_col
                    k = pred_tt[e_i, p_i] + pred_tt[e_i, p_i + n_preds]
                    known_vals.append(k)
                    if k > 0.5:
                        known_gt_half += 1
                    # Oracle: is fact stated?
                    pos_stated = oracle[e_i, p_i] > 0.5
                    # Check neg column if available
                    neg_col = MAX_PRED_SLOTS + p_i
                    neg_stated = (neg_col < oracle.shape[1] and oracle[e_i, neg_col] > 0.5)
                    oracle_known.append(1.0 if (pos_stated or neg_stated) else 0.0)

    if not known_vals:
        print("  No cells to analyze.")
        return

    known_vals = np.array(known_vals)
    oracle_known = np.array(oracle_known)

    print(f"  Total supervised cells: {total_cells}")
    print(f"  Known gate (pos+neg col) > 0.5: {known_gt_half}/{total_cells} "
          f"({100*known_gt_half/total_cells:.1f}%)")
    print(f"  Known gate value stats: mean={known_vals.mean():.4f}, std={known_vals.std():.4f}")
    print(f"  Oracle known fraction: {oracle_known.mean():.4f}")

    # Correlation with oracle
    if known_vals.std() > 1e-6 and oracle_known.std() > 1e-6:
        corr = np.corrcoef(known_vals, oracle_known)[0, 1]
        print(f"  Correlation(known_gate, oracle_known): {corr:.4f}")
    else:
        print(f"  Correlation: undefined (one side is constant)")

    # Hard engine Unknown rate from discretized TT
    from collections import Counter
    hard_engine = HardMatrixEngine()
    hard_answers = Counter()
    for r in results:
        q_ent = int(r["query_entity"].argmax())
        q_pred = int(r["query_pred"].argmax())
        pred_tt_binary = (r["pred_tt"] > 0.5).astype(float)
        zero_W = np.zeros((2 * n_preds, 1))
        zero_C = np.zeros((1, 2 * n_preds))
        zero_T = np.array([1.0])
        answer = hard_engine.solve(
            pred_tt_binary, zero_W, zero_C, zero_T,
            q_ent, q_pred, n_steps=0,
        )
        hard_answers[answer] += 1

    print(f"\n  Hard engine answer distribution (post known-gate):")
    for idx in range(3):
        count = hard_answers[idx]
        print(f"    {LABEL_NAMES[idx]:8s}: {count} ({100*count/max(len(results),1):.1f}%)")

    if hard_answers[2] == 0:
        print("  ** WARNING: Hard engine still NEVER returns Unknown.")
        print("     Known gate may not be trained yet, or values are still near-complementary.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    setup_environment()
    tokenizer = load_tokenizer()

    print(f"Checkpoint: {CHECKPOINT}")
    print("Collecting validation examples...")
    examples = collect_examples(tokenizer, n=N_EXAMPLES)
    print(f"Collected {len(examples)} examples.\n")

    print("Loading model...")
    model = load_model(tokenizer)
    print("Model loaded.\n")

    print("Running model on all examples...")
    results = run_model_batches(model, tokenizer, examples)
    print(f"Collected predictions for {len(results)} examples.\n")

    q1_truth_table_accuracy(results)
    q2_query_identification(results)
    q3_conditioned_accuracy(results)
    q4_complementary_sigmoid(results)
    q5_soft_engine_output(results)
    q6_hard_engine_distribution(results)
    q7_gradient_flow(model, tokenizer, examples)
    q8_known_gate(results)

    print(f"\n{'='*70}")
    print("  Diagnostic complete. Review KEY FINDINGs above for root cause.")
    print(f"{'='*70}")

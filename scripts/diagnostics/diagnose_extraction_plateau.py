"""Diagnose the FactClassifier extraction accuracy plateau.

Walks the causal chain from data → positions → hidden states → predictions →
loss → gradients to find the first failure point.  Each Q section prints a
self-contained diagnostic report.

Usage:
    uv run python scripts/diagnostics/diagnose_extraction_plateau.py
"""
import sys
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
from embedded_programs.compiled_models.reasoning.horn_clause_program import LABELS
from embedded_programs.models.reasoning.horn_clause_model import HornClauseHybridGPT2
from scripts.train.gpt2_horn_clause.train_gpt2_horn_clause import (
    build_eval_batch,
    _find_positions_in_ids,
    MixedBatchGenerator,
    collate_pw_examples,
    HC_LABEL_TO_INDEX,
    DTYPE,
)

CHECKPOINT = Path("/home/data/models/embedded_programs/horn_clause/phase2_final.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _header(label: str) -> None:
    print(f"\n{'='*70}")
    print(f"  {label}")
    print(f"{'='*70}")


def load_model():
    """Load hybrid model with latest phase2 checkpoint."""
    if not CHECKPOINT.exists():
        print(f"ERROR: No phase2 checkpoint at {CHECKPOINT}")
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


def collect_examples(tokenizer, n=200):
    """Collect validation ProofWriter examples with entity/predicate positions and oracle targets."""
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

            # Oracle truth table targets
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


# ---------------------------------------------------------------------------
# Q1: Position finding
# ---------------------------------------------------------------------------

def q1_position_finding(examples):
    _header("Q1: Position finding — are entity/predicate positions found?")
    ent_total = 0
    ent_found = 0
    ent_counts = []  # entities per example
    pred_total = 0
    pred_found = 0
    pred_counts = []  # found predicates per example

    for ex in examples:
        ent_pos = ex["_entity_positions"]
        ent_counts.append(len(ent_pos))
        for p in ent_pos:
            ent_total += 1
            if p >= 0:
                ent_found += 1

        pred_pos = ex["_predicate_positions"]
        n_found = sum(1 for p in pred_pos if p >= 0)
        pred_counts.append(n_found)
        pred_total += len(pred_pos)
        pred_found += n_found

    print(f"  Entity positions:    {ent_found}/{ent_total} found ({100*ent_found/max(ent_total,1):.1f}%)")
    print(f"  Predicate positions: {pred_found}/{pred_total} found ({100*pred_found/max(pred_total,1):.1f}%)")
    print(f"  Entities/example:    mean={np.mean(ent_counts):.1f}, min={min(ent_counts)}, max={max(ent_counts)}")
    print(f"  Found preds/example: mean={np.mean(pred_counts):.1f}, min={min(pred_counts)}, max={max(pred_counts)}")

    # Distribution of entity counts
    from collections import Counter
    ent_dist = Counter(ent_counts)
    print(f"  Entity count distribution: {dict(sorted(ent_dist.items()))}")

    if ent_found / max(ent_total, 1) < 0.5:
        print("  ** FAILURE: Most entity positions are -1. Model has no signal to learn from.")
    elif pred_found / max(pred_total, 1) < 0.3:
        print("  ** FAILURE: Most predicate positions are -1.")
    else:
        print("  OK: Positions mostly found.")


# ---------------------------------------------------------------------------
# Q2: Oracle truth table statistics
# ---------------------------------------------------------------------------

def q2_oracle_stats(examples):
    _header("Q2: Oracle truth table statistics")
    all_supervised = []
    all_positive = []
    ents_per_ex = []
    pos_facts_per_entity = []

    for ex in examples:
        tt = ex["_oracle_tt"]
        mask = ex["_oracle_tt_mask"]
        supervised = mask.sum()
        positive = (tt * mask).sum()
        all_supervised.append(supervised)
        all_positive.append(positive)

        n_ent = int(mask[:, 0].sum())
        ents_per_ex.append(n_ent)
        if n_ent > 0:
            pos_per_ent = (tt[:n_ent, :N_PRED]).sum(axis=1)
            pos_facts_per_entity.extend(pos_per_ent.tolist())

    total_supervised = sum(all_supervised)
    total_positive = sum(all_positive)
    sparsity = total_positive / max(total_supervised, 1)

    print(f"  Total supervised cells: {total_supervised:.0f}")
    print(f"  Total positive (=1):    {total_positive:.0f}")
    print(f"  Sparsity (frac=1):      {sparsity:.4f}  ({100*sparsity:.1f}%)")
    print(f"  Entities/example:       mean={np.mean(ents_per_ex):.1f}")
    print(f"  Positive facts/entity:  mean={np.mean(pos_facts_per_entity):.2f}, "
          f"median={np.median(pos_facts_per_entity):.1f}")

    # Check if pos_weight=8 is appropriate
    ideal_pw = (1 - sparsity) / max(sparsity, 1e-6)
    print(f"  Ideal pos_weight for balance: {ideal_pw:.1f}")
    print(f"  Current pos_weight: 8.0")
    if abs(ideal_pw - 8.0) / max(ideal_pw, 1) > 0.5:
        print(f"  ** WARNING: pos_weight=8 may be far from ideal ({ideal_pw:.1f})")
    else:
        print(f"  OK: pos_weight=8 is reasonable.")


# ---------------------------------------------------------------------------
# Q3: Oracle extraction accuracy (engine sanity check)
# ---------------------------------------------------------------------------

def q3_oracle_engine(examples):
    _header("Q3: Oracle extraction accuracy (engine sanity check)")
    engine = HornClauseEngine()
    correct = 0
    total = 0
    label_dist = {0: 0, 1: 0, 2: 0}

    for ex in examples:
        problem = ex["_problem"]
        oracle_label = engine.solve(problem)
        oracle_idx = HC_LABEL_TO_INDEX[oracle_label]
        text_answer = ex.get("_text_answer")
        label_dist[oracle_idx] = label_dist.get(oracle_idx, 0) + 1
        if text_answer is not None:
            total += 1
            if oracle_idx == text_answer:
                correct += 1

    print(f"  Oracle vs text-label agreement: {correct}/{total} ({100*correct/max(total,1):.1f}%)")
    print(f"  Oracle label distribution: True={label_dist[0]}, False={label_dist[1]}, Unknown={label_dist[2]}")

    if total > 0 and correct / total < 0.9:
        print("  ** WARNING: Oracle engine disagrees with dataset labels on >10% of examples.")
        print("  This could mean the engine has bugs, or the dataset labels are noisy.")
    else:
        print("  OK: Oracle engine agrees well with dataset labels.")


# ---------------------------------------------------------------------------
# Q4: Predicted truth table distribution
# ---------------------------------------------------------------------------

def q4_predicted_distribution(model, tokenizer, examples):
    _header("Q4: Predicted truth table distribution")
    model.eval()
    encoder = NLIDataEncoder(tokenizer)
    engine = HornClauseEngine()

    all_pred_vals = []
    all_oracle_vals = []
    all_pred_masked = []
    all_oracle_masked = []
    n_batches = 0
    batch_size = 32
    max_batches = 50

    for start in range(0, len(examples), batch_size):
        if n_batches >= max_batches:
            break
        chunk = examples[start:start + batch_size]
        if not chunk:
            break

        # Build batch
        problems = [ex["_problem"] for ex in chunk]
        samples = chunk
        batch = build_eval_batch(tokenizer, samples, problems)

        # Add oracle targets
        oracle_tt_targets = {}
        for idx, ex in enumerate(chunk):
            oracle_tt_targets[idx] = (
                torch.from_numpy(ex["_oracle_tt"]),
                torch.from_numpy(ex["_oracle_tt_mask"]),
            )
        batch["_oracle_tt_targets"] = oracle_tt_targets

        batch = move_nli_batch(batch, DEVICE)

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            _ = model(batch)

        bcp_inputs = model.ep_layer.last_bcp_inputs
        if bcp_inputs is None:
            continue

        pred_tt = bcp_inputs.truth_table.float().cpu().numpy()

        for idx, ex in enumerate(chunk):
            mask = ex["_oracle_tt_mask"]
            oracle = ex["_oracle_tt"]
            if idx < pred_tt.shape[0]:
                pred_vals = pred_tt[idx]
                all_pred_vals.append(pred_vals.flatten())
                all_oracle_vals.append(oracle.flatten())
                # Masked (supervised) cells only
                m = mask.flatten() > 0.5
                all_pred_masked.append(pred_vals.flatten()[m])
                all_oracle_masked.append(oracle.flatten()[m])

        n_batches += 1

    if not all_pred_masked:
        print("  No predictions collected!")
        return

    pred_flat = np.concatenate(all_pred_masked)
    oracle_flat = np.concatenate(all_oracle_masked)

    print(f"  Supervised cells analyzed: {len(pred_flat)}")
    print(f"  Predicted values:  mean={pred_flat.mean():.4f}, std={pred_flat.std():.4f}")
    print(f"    fraction > 0.5:  {(pred_flat > 0.5).mean():.4f}")
    print(f"    fraction < 0.1:  {(pred_flat < 0.1).mean():.4f}")
    print(f"    fraction in [0.4, 0.6]: {((pred_flat >= 0.4) & (pred_flat <= 0.6)).mean():.4f}")

    # Split by oracle target
    pos_mask = oracle_flat > 0.5
    neg_mask = oracle_flat < 0.5
    if pos_mask.any():
        print(f"  Where oracle=1: predicted mean={pred_flat[pos_mask].mean():.4f}, "
              f"std={pred_flat[pos_mask].std():.4f}")
    if neg_mask.any():
        print(f"  Where oracle=0: predicted mean={pred_flat[neg_mask].mean():.4f}, "
              f"std={pred_flat[neg_mask].std():.4f}")

    # Per-cell accuracy
    pred_binary = (pred_flat > 0.5).astype(float)
    accuracy = (pred_binary == oracle_flat).mean()
    print(f"  Per-cell accuracy (threshold 0.5): {accuracy:.4f}")

    mid_frac = ((pred_flat >= 0.4) & (pred_flat <= 0.6)).mean()
    if mid_frac > 0.5:
        print(f"  ** FAILURE: {100*mid_frac:.0f}% of predictions are in [0.4, 0.6] — "
              "fact_head hasn't learned to separate.")
    elif pos_mask.any() and pred_flat[pos_mask].mean() < 0.6:
        print("  ** WARNING: Predicted mean for positive cells is below 0.6 — weak signal.")
    else:
        print("  OK: Predictions show some separation.")


# ---------------------------------------------------------------------------
# Q5: Hidden state discriminability at entity positions
# ---------------------------------------------------------------------------

def q5_hidden_discriminability(model, tokenizer, examples):
    _header("Q5: Hidden state discriminability at entity positions")
    model.eval()
    engine = HornClauseEngine()

    # Collect hidden states at entity positions, labeled by which predicates are true
    entity_hiddens = []  # list of (hidden_vec, set_of_true_preds)

    batch_size = 32
    max_batches = 10

    for start in range(0, min(len(examples), batch_size * max_batches), batch_size):
        chunk = examples[start:start + batch_size]
        if not chunk:
            break

        problems = [ex["_problem"] for ex in chunk]
        batch = build_eval_batch(tokenizer, chunk, problems)
        batch = move_nli_batch(batch, DEVICE)

        # Enable probe data capture on the FactClassifier
        model.ep_layer.fact_classifier._probe_data = {}

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            _ = model(batch)

        probe = model.ep_layer.fact_classifier._probe_data
        model.ep_layer.fact_classifier._probe_data = None

        if "entity_ctx" not in probe:
            continue

        entity_ctx = probe["entity_ctx"].float().cpu().numpy()  # (B, K, context_dim)

        for idx, ex in enumerate(chunk):
            if idx >= entity_ctx.shape[0]:
                break
            oracle_tt = ex["_oracle_tt"]
            entities = ex["_entities"]
            for ent_i, ent_name in enumerate(entities):
                if ent_i >= MAX_ENTITY_SLOTS:
                    break
                pos = ex["_entity_positions"][ent_i] if ent_i < len(ex["_entity_positions"]) else -1
                if pos < 0:
                    continue
                hidden = entity_ctx[idx, ent_i]
                true_preds = set()
                for p_i in range(N_PRED):
                    if oracle_tt[ent_i, p_i] > 0.5:
                        true_preds.add(PREDICATES[p_i])
                entity_hiddens.append((hidden, frozenset(true_preds)))

    if len(entity_hiddens) < 10:
        print("  Not enough entity hidden states collected.")
        return

    # For the 3 most common predicates, check if entities with/without that predicate
    # have distinguishable hidden states
    from collections import Counter
    pred_counts = Counter()
    for _, preds in entity_hiddens:
        for p in preds:
            pred_counts[p] += 1

    top_preds = [p for p, _ in pred_counts.most_common(3)]
    print(f"  Collected {len(entity_hiddens)} entity hidden states")
    print(f"  Top 3 predicates: {top_preds}")

    for pred in top_preds:
        has_pred = [h for h, ps in entity_hiddens if pred in ps]
        no_pred = [h for h, ps in entity_hiddens if pred not in ps]
        if len(has_pred) < 3 or len(no_pred) < 3:
            print(f"  {pred}: too few examples (has={len(has_pred)}, hasn't={len(no_pred)})")
            continue

        has_arr = np.stack(has_pred)
        no_arr = np.stack(no_pred)

        # Mean cosine similarity within same-pred group vs cross-group
        def mean_cosine(A, B):
            # Mean cosine between all pairs from A and B
            A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
            B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
            sims = A_norm @ B_norm.T
            return sims.mean()

        within_sim = mean_cosine(has_arr, has_arr)
        cross_sim = mean_cosine(has_arr, no_arr)
        print(f"  {pred}: within-group cosine={within_sim:.4f}, cross-group cosine={cross_sim:.4f}, "
              f"gap={within_sim - cross_sim:.4f} (has={len(has_pred)}, no={len(no_pred)})")

    gaps = []
    for pred in top_preds:
        has_pred = [h for h, ps in entity_hiddens if pred in ps]
        no_pred = [h for h, ps in entity_hiddens if pred not in ps]
        if len(has_pred) >= 3 and len(no_pred) >= 3:
            has_arr = np.stack(has_pred)
            no_arr = np.stack(no_pred)
            A_n = has_arr / (np.linalg.norm(has_arr, axis=1, keepdims=True) + 1e-8)
            B_n = no_arr / (np.linalg.norm(no_arr, axis=1, keepdims=True) + 1e-8)
            within = (A_n @ A_n.T).mean()
            cross = (A_n @ B_n.T).mean()
            gaps.append(within - cross)

    if gaps and max(gaps) < 0.01:
        print("  ** FAILURE: Entity hidden states don't differentiate by predicate — "
              "hidden states at layer 4 may not carry the needed info.")
    elif gaps and max(gaps) < 0.05:
        print("  ** WARNING: Weak discriminability — gap is small.")
    else:
        print("  OK: Some discriminability present in hidden states.")


# ---------------------------------------------------------------------------
# Q6: Gradient flow check
# ---------------------------------------------------------------------------

def q6_gradient_flow(model, tokenizer, examples):
    _header("Q6: Gradient flow check (fact_loss only)")
    model.train()

    # Build one batch
    chunk = examples[:32]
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

    model.zero_grad()

    # Disable TF32 for program execution (per memory feedback)
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            _ = model(batch)

        fact_loss = model.ep_layer.fact_classification_loss(oracle_tt_targets)
        print(f"  fact_loss value: {fact_loss.item():.4f}")
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32

    if fact_loss.item() == 0.0:
        print("  ** FAILURE: fact_loss is exactly 0 — no oracle targets matched active examples.")
        model.eval()
        return

    fact_loss.backward()

    # Check gradient norms for key components
    groups = {
        "context_proj": [],
        "context_layers[0].self_attn": [],
        "context_layers[1].self_attn": [],
        "fact_head": [],
        "query_entity_head": [],
        "query_pred_head": [],
    }

    for name, param in model.named_parameters():
        if param.grad is None:
            continue
        for group_name in groups:
            # Match the parameter name to the group
            if group_name.replace("[", ".").replace("]", "") in name.replace("[", ".").replace("]", ""):
                groups[group_name].append(param.grad.norm().item())

    for group_name, norms in groups.items():
        if norms:
            total_norm = np.sqrt(sum(n**2 for n in norms))
            print(f"  {group_name}: grad_norm={total_norm:.6f} ({len(norms)} params)")
        else:
            print(f"  {group_name}: NO GRADIENTS")

    zero_groups = [g for g, n in groups.items() if not n or sum(n) == 0]
    if zero_groups:
        print(f"  ** FAILURE: Zero gradients in: {zero_groups}")
    else:
        print("  OK: All groups have nonzero gradients.")

    model.eval()


# ---------------------------------------------------------------------------
# Q7: Ablation — random positions vs real positions
# ---------------------------------------------------------------------------

def q7_position_ablation(model, tokenizer, examples):
    _header("Q7: Ablation — random positions vs real positions")
    model.eval()
    import random as stdlib_random
    rng = stdlib_random.Random(42)

    chunk = examples[:64]
    problems = [ex["_problem"] for ex in chunk]

    # Real positions
    batch_real = build_eval_batch(tokenizer, chunk, problems)
    oracle_tt_targets = {}
    for idx, ex in enumerate(chunk):
        oracle_tt_targets[idx] = (
            torch.from_numpy(ex["_oracle_tt"]),
            torch.from_numpy(ex["_oracle_tt_mask"]),
        )
    batch_real["_oracle_tt_targets"] = oracle_tt_targets
    batch_real = move_nli_batch(batch_real, DEVICE)

    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            _ = model(batch_real)
        real_loss = model.ep_layer.fact_classification_loss(oracle_tt_targets).item()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32

    # Shuffled positions: for each example, randomly reassign entity positions
    batch_shuffled = build_eval_batch(tokenizer, chunk, problems)

    for idx in list(batch_shuffled["_entity_positions"].keys()):
        positions = list(batch_shuffled["_entity_positions"][idx])
        valid = [p for p in positions if p >= 0]
        if len(valid) > 1:
            rng.shuffle(valid)
            vi = 0
            new_positions = []
            for p in positions:
                if p >= 0:
                    new_positions.append(valid[vi])
                    vi += 1
                else:
                    new_positions.append(-1)
            batch_shuffled["_entity_positions"][idx] = new_positions

    batch_shuffled["_oracle_tt_targets"] = oracle_tt_targets
    batch_shuffled = move_nli_batch(batch_shuffled, DEVICE)

    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            _ = model(batch_shuffled)
        shuffled_loss = model.ep_layer.fact_classification_loss(oracle_tt_targets).item()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32

    print(f"  Real positions:     fact_loss = {real_loss:.4f}")
    print(f"  Shuffled positions: fact_loss = {shuffled_loss:.4f}")
    print(f"  Difference:         {abs(real_loss - shuffled_loss):.4f}")

    if abs(real_loss - shuffled_loss) < 0.02:
        print("  ** FAILURE: Loss is nearly identical with shuffled positions — "
              "model isn't using positional info.")
    elif abs(real_loss - shuffled_loss) < 0.05:
        print("  ** WARNING: Only small loss difference — weak positional signal.")
    else:
        print("  OK: Model uses position information (loss differs with shuffled positions).")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    setup_environment()
    tokenizer = load_tokenizer()

    print("Collecting validation examples...")
    examples = collect_examples(tokenizer, n=200)
    print(f"Collected {len(examples)} examples.\n")

    # Q1-Q3: data-only checks, no model needed
    q1_position_finding(examples)
    q2_oracle_stats(examples)
    q3_oracle_engine(examples)

    # Q4-Q7: need the model
    print("\nLoading model from checkpoint...")
    model = load_model()
    print("Model loaded.\n")

    q4_predicted_distribution(model, tokenizer, examples)
    q5_hidden_discriminability(model, tokenizer, examples)
    q6_gradient_flow(model, tokenizer, examples)
    q7_position_ablation(model, tokenizer, examples)

    print(f"\n{'='*70}")
    print("  Diagnostic complete. Review the first FAILURE above for root cause.")
    print(f"{'='*70}")

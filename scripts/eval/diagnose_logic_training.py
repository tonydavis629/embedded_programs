"""Diagnose logic training pipeline issues.

Checks:
1. Oracle target self-consistency (facts in truth table match the problem's facts)
2. Predicate position finding (do we find predicates at correct positions?)
3. Solver accuracy on synthetic vs real data
4. Distribution of labels in generated data
5. Whether the per-problem vocab oracle targets work correctly with the SoftBCP model
"""
import random
import sys
import torch
import numpy as np
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from transformers import AutoTokenizer

from embedded_programs.compiled_models.reasoning.logic_engine import LogicEngine
from embedded_programs.compiled_models.reasoning.horn_clause_engine import HornClauseEngine
from embedded_programs.compiled_models.reasoning.horn_clause_program import (
    LABEL_TO_INDEX,
)
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import MAX_PRED_SLOTS, MAX_ENTITY_SLOTS
from embedded_programs.data.synthetic_logic import SyntheticLogicSource
from embedded_programs.data.proofwriter import parse_proofwriter_record, iter_proofwriter_records
from embedded_programs.data.logic_parser import parse_logic_record
from embedded_programs.data.proofwriter_curriculum import (
    encode_pw_natural_language,
    find_positions_in_ids,
    collate_pw_examples,
    build_eval_batch,
)
from embedded_programs.data.logic_curriculum import CurriculumLogicBatchGenerator
from embedded_programs.data.nli import build_nli_language_example


def diagnose_oracle_targets():
    """Check oracle target self-consistency."""
    print("=" * 60)
    print("1. Oracle Target Self-Consistency Check")
    print("=" * 60)

    engine = LogicEngine()
    source = SyntheticLogicSource(seed=42, max_depth=2, max_entities=6, max_rules=8)
    rng = random.Random(42)

    n_ok = 0
    n_fail = 0
    issues = []

    for i in range(200):
        record = source.sample(rng)
        problem = record["_problem"]
        vocab = engine.build_vocab(problem)
        targets = engine.build_oracle_targets(problem)

        tt = targets["_oracle_tt"]
        known = targets["_oracle_known_target"]
        polarity = targets["_oracle_polarity_target"]
        known_mask = targets["_oracle_known_mask"]

        n_pred = len(vocab.predicates)
        n_ent = len(vocab.entities)

        # Check: for each fact in the problem, the truth table should have a 1
        fact_match = True
        for fact in problem.facts:
            if fact.obj is not None:
                continue  # skip binary
            if fact.subject not in vocab.ent_index:
                continue
            if fact.relation not in vocab.pred_index:
                continue
            ei = vocab.ent_index[fact.subject]
            pi = vocab.pred_index[fact.relation]
            if fact.negated:
                val = tt[ei, MAX_PRED_SLOTS + pi]
            else:
                val = tt[ei, pi]
            if val < 0.5:
                fact_match = False
                issues.append(f"  Record {i}: fact {fact} not found in tt. ei={ei}, pi={pi}, val={val}")
                break

        # Check: known_target matches truth table
        known_match = True
        for e in range(n_ent):
            for p in range(n_pred):
                pos_stated = tt[e, p] > 0.5
                neg_stated = tt[e, MAX_PRED_SLOTS + p] > 0.5
                expected_known = 1.0 if (pos_stated or neg_stated) else 0.0
                if abs(known[e, p] - expected_known) > 0.01:
                    known_match = False
                    issues.append(f"  Record {i}: known mismatch at ({e},{p}): known={known[e,p]}, expected={expected_known}")
                    break
            if not known_match:
                break

        # Check: query target
        q_ent = targets["_query_entity_target"]
        q_pred = targets["_query_pred_target"]
        q_ent_expected = vocab.ent_index.get(problem.query.subject, -1)
        q_pred_expected = vocab.pred_index.get(problem.query.relation, -1)
        if q_pred_expected >= 0 and problem.query.negated:
            q_pred_expected += MAX_PRED_SLOTS

        query_match = (q_ent == q_ent_expected) and (q_pred == q_pred_expected)

        if fact_match and known_match and query_match:
            n_ok += 1
        else:
            n_fail += 1
            if not query_match:
                issues.append(f"  Record {i}: query mismatch: got ({q_ent},{q_pred}), expected ({q_ent_expected},{q_pred_expected})")

    print(f"  OK: {n_ok}/200, Failed: {n_fail}/200")
    if issues:
        for iss in issues[:10]:
            print(iss)
    print()


def diagnose_predicate_positions():
    """Check predicate position finding."""
    print("=" * 60)
    print("2. Predicate Position Finding Check")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    engine = LogicEngine()
    source = SyntheticLogicSource(seed=42, max_depth=1, max_entities=4, max_rules=4)
    rng = random.Random(42)

    found_counts = Counter()
    not_found_counts = Counter()
    position_issues = []

    for i in range(100):
        record = source.sample(rng)
        problem = record["_problem"]
        vocab = engine.build_vocab(problem)

        sample = encode_pw_natural_language(record, tokenizer, rng)
        input_ids = sample["input_ids"]
        seq_len = sum(1 for x in sample["attention_mask"] if x == 1)

        # Find predicate positions the same way logic_curriculum does
        pred_positions = []
        for pred_name in vocab.predicates:
            pos = find_positions_in_ids(input_ids, seq_len, pred_name, tokenizer)
            pred_positions.append(pos)

        n_found = sum(1 for p in pred_positions if p >= 0)
        n_missing = sum(1 for p in pred_positions if p < 0)
        found_counts[n_found] += 1

        if n_missing > 0:
            missing_preds = [vocab.predicates[j] for j, p in enumerate(pred_positions) if p < 0]
            not_found_counts[tuple(sorted(missing_preds))] += 1
            if i < 5:
                text = tokenizer.decode(input_ids[:seq_len])
                position_issues.append(f"  Record {i}: Missing predicates: {missing_preds}")
                position_issues.append(f"    Text snippet: {text[:200]}...")

        # Check: do entity positions also work?
        for ent in vocab.entities:
            ent_pos = find_positions_in_ids(input_ids, seq_len, ent, tokenizer)
            if ent_pos < 0:
                position_issues.append(f"  Record {i}: Entity '{ent}' not found in tokens")

    print(f"  Predicate found count distribution: {dict(sorted(found_counts.items()))}")
    print(f"  Most commonly not-found predicates:")
    for preds, cnt in not_found_counts.most_common(10):
        print(f"    {preds}: {cnt}")
    if position_issues:
        print(f"  Sample issues ({min(len(position_issues), 10)} shown):")
        for iss in position_issues[:10]:
            print(iss)
    print()


def diagnose_solver_accuracy():
    """Check solver accuracy on ProofWriter validation data."""
    print("=" * 60)
    print("3. Solver Accuracy Check")
    print("=" * 60)

    engine = LogicEngine()
    hc_engine = HornClauseEngine()

    correct = 0
    total = 0
    mismatch = 0
    by_label = Counter()
    by_label_correct = Counter()

    for record in iter_proofwriter_records("validation"):
        if total >= 500:
            break
        try:
            problem = parse_logic_record(record)
        except (ValueError, KeyError):
            continue
        if problem is None:
            continue

        answer = engine.solve(problem)
        true_label = {"True": "Yes", "False": "No"}.get(record["answer"], record["answer"])

        by_label[true_label] += 1
        if answer == true_label:
            correct += 1
            by_label_correct[true_label] += 1
        total += 1

        # Also check vs HornClauseEngine
        try:
            hc_answer = hc_engine.solve(problem)
            if hc_answer != answer:
                mismatch += 1
        except Exception:
            pass

    print(f"  LogicEngine accuracy on PW validation: {correct}/{total} ({correct/max(total,1):.3f})")
    print(f"  LogicEngine vs HornClauseEngine mismatches: {mismatch}")
    for label in ["Yes", "No", "Unknown"]:
        c = by_label_correct[label]
        t = by_label[label]
        print(f"    {label}: {c}/{t} ({c/max(t,1):.3f})")
    print()


def diagnose_synthetic_label_distribution():
    """Check label distribution and diversity of synthetic data."""
    print("=" * 60)
    print("4. Synthetic Data Label Distribution")
    print("=" * 60)

    source = SyntheticLogicSource(seed=42, max_depth=0, max_entities=4, max_rules=4)
    rng = random.Random(42)
    engine = LogicEngine()

    label_counts = Counter()
    solver_mismatches = 0

    for i in range(500):
        record = source.sample(rng)
        label = record["answer"]
        label_counts[label] += 1

        problem = record["_problem"]
        solver_answer = engine.solve(problem)
        if solver_answer != label:
            solver_mismatches += 1

    print(f"  Label distribution (500 samples, depth=0):")
    for label, count in sorted(label_counts.items()):
        print(f"    {label}: {count} ({count/500:.3f})")
    print(f"  Solver mismatches: {solver_mismatches}")

    # Also check at higher depth
    source2 = SyntheticLogicSource(seed=42, max_depth=2, max_entities=6, max_rules=8)
    rng2 = random.Random(42)
    label_counts2 = Counter()
    for i in range(500):
        record = source2.sample(rng2)
        label_counts2[record["answer"]] += 1

    print(f"  Label distribution (500 samples, depth=2):")
    for label, count in sorted(label_counts2.items()):
        print(f"    {label}: {count} ({count/500:.3f})")
    print()


def diagnose_batch_content():
    """Check what the training batches actually contain."""
    print("=" * 60)
    print("5. Training Batch Content Check")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")

    # Load language data
    from embedded_programs.data.language import load_wikitext_chunks
    chunks = load_wikitext_chunks(tokenizer, seq_len=256, split="train")

    gen = CurriculumLogicBatchGenerator(
        tokenizer=tokenizer,
        language_chunks=chunks[:100],
        seed=42,
        folio_fraction=0.10,
    )
    gen.set_synthetic_fraction(1.0)
    gen.set_target_fraction(0.50)

    batch = gen.next_batch(12)

    # Check what keys are in the batch
    print(f"  Batch keys: {sorted(batch.keys())}")

    # Check NLI sample count
    is_nli = batch.get("is_nli")
    if is_nli is not None:
        n_nli = is_nli.sum().item()
        print(f"  NLI samples: {n_nli}/{len(is_nli)}")

    # Check oracle targets
    tt_targets = batch.get("_oracle_tt_targets", {})
    print(f"  Oracle TT targets present for: {sorted(tt_targets.keys())}")

    fact_targets = batch.get("_oracle_fact_targets", {})
    print(f"  Fact targets present for: {sorted(fact_targets.keys())}")

    query_targets = batch.get("_query_targets", {})
    print(f"  Query targets present for: {sorted(query_targets.keys())}")

    pred_positions = batch.get("_predicate_positions", {})
    print(f"  Predicate positions present for: {sorted(pred_positions.keys())}")

    # For each NLI sample, check if oracle targets exist
    if is_nli is not None:
        nli_with_oracle = 0
        nli_without_oracle = 0
        for i in range(len(is_nli)):
            if is_nli[i]:
                if i in tt_targets:
                    nli_with_oracle += 1
                else:
                    nli_without_oracle += 1
        print(f"  NLI with oracle: {nli_with_oracle}, NLI without oracle: {nli_without_oracle}")

    # Check predicate positions for NLI samples
    n_preds_found = []
    for idx, positions in pred_positions.items():
        if isinstance(positions, list):
            n_found = sum(1 for p in positions if p >= 0)
            n_preds_found.append(n_found)
    if n_preds_found:
        print(f"  Predicates found per sample: min={min(n_preds_found)}, max={max(n_preds_found)}, mean={np.mean(n_preds_found):.1f}")

    # Check a specific sample in detail
    for idx in sorted(tt_targets.keys())[:1]:
        tt, mask = tt_targets[idx]
        known, polarity, known_m, polarity_m = fact_targets[idx]
        positions = pred_positions.get(idx, [])

        print(f"\n  Sample {idx} detail:")
        print(f"    TT shape: {tt.shape}, nonzero: {(tt > 0.5).sum().item()}")
        print(f"    Mask shape: {mask.shape}, active: {(mask > 0.5).sum().item()}")
        print(f"    Known target: {known.sum().item():.0f} known facts")
        print(f"    Predicate positions: {positions[:10]}")

        # How many active entity-predicate cells?
        n_active = (known_m > 0.5).sum().item()
        n_known = (known > 0.5).sum().item()
        print(f"    Active cells in mask: {n_active}, Known cells: {n_known}")

    print()


def diagnose_model_input_format():
    """Check if the model receives the right inputs from the batch."""
    print("=" * 60)
    print("6. Model Input Format Check")
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
    engine = LogicEngine()
    rng = random.Random(42)
    source = SyntheticLogicSource(seed=42, max_depth=1, max_entities=4, max_rules=4)

    # Generate a sample and build eval batch
    record = source.sample(rng)
    problem = record["_problem"]
    vocab = engine.build_vocab(problem)

    sample = encode_pw_natural_language(record, tokenizer, rng)
    sample["_problem"] = problem

    oracle_label = engine.solve(problem)
    sample["_oracle_answer"] = LABEL_TO_INDEX[oracle_label]

    text_answer = record.get("answer", "")
    if text_answer in LABEL_TO_INDEX:
        sample["_text_answer"] = LABEL_TO_INDEX[text_answer]

    oracle_targets = engine.build_oracle_targets(problem)
    for key, val in oracle_targets.items():
        sample[key] = val

    # Predicate positions
    input_ids = sample["input_ids"]
    seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
    pred_positions = []
    for pred_name in vocab.predicates:
        pos = find_positions_in_ids(input_ids, seq_len, pred_name, tokenizer)
        pred_positions.append(pos)
    while len(pred_positions) < MAX_PRED_SLOTS:
        pred_positions.append(-1)
    sample["_predicate_positions"] = pred_positions[:MAX_PRED_SLOTS]

    # Entity positions
    entity_positions = []
    for ent in vocab.entities:
        pos = find_positions_in_ids(input_ids, seq_len, ent, tokenizer)
        entity_positions.append(pos)
    sample["_entity_positions"] = entity_positions

    print(f"  Problem: {problem.name}")
    print(f"  Facts: {len(problem.facts)}, Rules: {len(problem.rules)}")
    print(f"  Query: {problem.query}")
    print(f"  Label: {record['answer']}, Solver: {oracle_label}")
    print(f"  Vocab: {len(vocab.predicates)} predicates, {len(vocab.entities)} entities")
    print(f"  Predicate names: {vocab.predicates}")
    print(f"  Entity names: {vocab.entities}")
    print(f"  Predicate positions: {pred_positions[:len(vocab.predicates)]}")
    print(f"  Entity positions: {entity_positions}")

    # Check: do positions point to the right tokens?
    for j, (pred_name, pos) in enumerate(zip(vocab.predicates, pred_positions)):
        if pos >= 0 and pos < len(input_ids):
            token = tokenizer.decode([input_ids[pos]])
            print(f"    Pred '{pred_name}' at pos {pos} -> token '{token}'")
        elif pos < 0:
            print(f"    Pred '{pred_name}' NOT FOUND in tokens")

    for j, (ent_name, pos) in enumerate(zip(vocab.entities, entity_positions)):
        if pos >= 0 and pos < len(input_ids):
            token = tokenizer.decode([input_ids[pos]])
            print(f"    Entity '{ent_name}' at pos {pos} -> token '{token}'")
        elif pos < 0:
            print(f"    Entity '{ent_name}' NOT FOUND in tokens")

    # Check query target
    q_ent = oracle_targets["_query_entity_target"]
    q_pred = oracle_targets["_query_pred_target"]
    print(f"  Query entity target: {q_ent} (expected entity: {problem.query.subject})")
    print(f"  Query pred target: {q_pred} (expected pred: {problem.query.relation}, negated: {problem.query.negated})")

    # Build eval batch and check
    eval_batch = build_eval_batch(tokenizer, [sample], [problem])
    print(f"\n  Eval batch keys: {sorted(eval_batch.keys())}")
    print(f"  prediction_positions: {eval_batch.get('prediction_positions')}")
    print()


if __name__ == "__main__":
    diagnose_oracle_targets()
    diagnose_predicate_positions()
    diagnose_solver_accuracy()
    diagnose_synthetic_label_distribution()
    diagnose_batch_content()
    diagnose_model_input_format()

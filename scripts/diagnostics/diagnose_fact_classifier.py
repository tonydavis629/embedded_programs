"""Diagnostic script for FactClassifier cross-attention readout.

Loads the phase2 checkpoint and runs a few examples to inspect:
1. Truth table value distribution (are values near 0.5?)
2. Cross-attention patterns (uniform vs focused)
3. Per-entity slot similarity (are slots collapsing?)
4. Comparison of predicted vs oracle truth tables
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import random
import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast

from embedded_programs.runtime import setup_environment, load_tokenizer
from embedded_programs.data.proofwriter import (
    iter_proofwriter_records, parse_proofwriter_record,
)
from embedded_programs.data.nli import NLIDataEncoder, collate_nli_examples, move_nli_batch
from embedded_programs.compiled_models.reasoning.horn_clause_engine import (
    HornClauseEngine, PREDICATES, PRED_INDEX, N_PRED, N_UNARY,
)
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import MAX_ENTITY_SLOTS, MAX_PRED_SLOTS
from embedded_programs.compiled_models.reasoning.horn_clause_program import LABELS
from embedded_programs.models.reasoning.horn_clause_model import HornClauseHybridGPT2

import math

CHECKPOINT = Path("/home/data/models/embedded_programs/horn_clause/phase2_final.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DTYPE = torch.bfloat16
N_EXAMPLES = 16


def build_eval_sample(encoder, record, problem, engine):
    sample = encoder.build_sample(record)
    sample["_problem"] = problem

    # Entity positions
    input_ids = sample["input_ids"]
    seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
    entities = engine._collect_entities(problem)
    entity_positions = []
    for entity in entities:
        ent_name = entity.title()
        ent_tokens = encoder.tokenizer.encode(ent_name, add_special_tokens=False)
        found = -1
        if ent_tokens:
            for i in range(seq_len - len(ent_tokens) + 1):
                if input_ids[i:i + len(ent_tokens)] == ent_tokens:
                    found = i + len(ent_tokens) - 1
        entity_positions.append(found)
    sample["_entity_positions"] = entity_positions

    # Predicate positions
    pred_positions = []
    for pred_name in PREDICATES:
        pred_tokens = encoder.tokenizer.encode(f" {pred_name}", add_special_tokens=False)
        found = -1
        if pred_tokens:
            for i in range(seq_len - len(pred_tokens) + 1):
                if input_ids[i:i + len(pred_tokens)] == pred_tokens:
                    found = i + len(pred_tokens) - 1
        pred_positions.append(found)
    sample["_predicate_positions"] = pred_positions

    # Oracle truth table
    ent_idx = {name: i for i, name in enumerate(entities)}
    n_ent = len(entities)
    oracle_tt = np.zeros((n_ent, N_UNARY))
    engine._encode_facts(oracle_tt, problem.facts, ent_idx)
    sample["_oracle_tt"] = oracle_tt
    sample["_entities"] = entities
    sample["_n_ent"] = n_ent

    return sample


def collate_pw_batch(tokenizer, samples, problems):
    """Minimal collation for eval."""
    from embedded_programs.data.nli import collate_nli_examples, build_nli_language_example
    from embedded_programs.data.language import load_or_prepare_language_chunks, LanguageBatchSource

    # Use collate_nli_examples for tensor collation
    batch = collate_nli_examples(samples)

    # Add entity/pred positions and problem metadata
    entity_pos_dict = {}
    pred_pos_dict = {}
    problems_dict = {}
    for i, s in enumerate(samples):
        if "_entity_positions" in s:
            entity_pos_dict[i] = s["_entity_positions"]
            pred_pos_dict[i] = s.get("_predicate_positions", [])
            problems_dict[i] = s.get("_problem")

    batch["_entity_positions"] = entity_pos_dict
    batch["_predicate_positions"] = pred_pos_dict
    batch["_problems"] = problems_dict

    return batch


def main():
    setup_environment()
    tokenizer = load_tokenizer()
    encoder = NLIDataEncoder(tokenizer)
    engine = HornClauseEngine()

    print("Loading model and checkpoint...")
    model = HornClauseHybridGPT2(layer_index=10)
    label_token_ids = {label: tokenizer.encode(f" {label}", add_special_tokens=False)[0] for label in LABELS}
    model.set_label_tokens(label_token_ids)
    model.load_checkpoint(CHECKPOINT)
    model.to(DEVICE)
    model.eval()

    ep_layer = model.ep_layer
    fact_clf = ep_layer.fact_classifier

    # Collect examples
    print(f"Collecting {N_EXAMPLES} ProofWriter examples...")
    samples = []
    problems = []
    for record in iter_proofwriter_records("validation"):
        if len(samples) >= N_EXAMPLES:
            break
        try:
            problem = parse_proofwriter_record(record)
            sample = build_eval_sample(encoder, record, problem, engine)
            samples.append(sample)
            problems.append(problem)
        except ValueError:
            continue

    batch = collate_pw_batch(tokenizer, samples, problems)
    batch = move_nli_batch(batch, DEVICE)

    # Hook into cross-attention to capture weights
    attn_weights_captured = []
    orig_forward = fact_clf.forward

    def hooked_forward(hidden_states, attention_mask, entity_positions, pred_positions):
        B = hidden_states.shape[0]
        K = fact_clf.n_entity_slots

        keys = fact_clf.h_to_key(hidden_states)
        values = fact_clf.h_to_value(hidden_states)

        entity_slots = torch.zeros(B, K, fact_clf.slot_dim, device=hidden_states.device, dtype=hidden_states.dtype)
        entity_hiddens = torch.zeros(B, K, fact_clf.hidden_dim, device=hidden_states.device, dtype=hidden_states.dtype)
        entity_mask = torch.zeros(B, K, device=hidden_states.device, dtype=hidden_states.dtype)

        for b in range(B):
            positions = entity_positions[b] if b < len(entity_positions) else []
            for i, pos in enumerate(positions):
                if i >= K or pos < 0 or pos >= hidden_states.shape[1]:
                    continue
                entity_slots[b, i] = fact_clf.h_to_slot(hidden_states[b, pos])
                entity_hiddens[b, i] = hidden_states[b, pos]
                entity_mask[b, i] = 1.0

        attn_mask_expanded = attention_mask.unsqueeze(1).float()
        scale = math.sqrt(fact_clf.slot_dim)
        all_weights = []
        for _ in range(fact_clf.n_slot_iters):
            queries = fact_clf.slot_to_query(entity_slots)
            attn_logits = torch.bmm(queries, keys.transpose(1, 2)) / scale
            attn_logits = attn_logits.masked_fill(attn_mask_expanded == 0, float("-inf"))
            weights = F.softmax(attn_logits, dim=-1)
            all_weights.append(weights.detach().cpu())
            updates = torch.bmm(weights, values)
            flat = entity_slots.reshape(B * K, fact_clf.slot_dim)
            flat_upd = updates.reshape(B * K, fact_clf.slot_dim)
            entity_slots = fact_clf.slot_gru(flat_upd, flat).reshape(B, K, fact_clf.slot_dim)

        attn_weights_captured.append(all_weights)

        # Now call the original forward for the rest
        return orig_forward(hidden_states, attention_mask, entity_positions, pred_positions)

    fact_clf.forward = hooked_forward

    # ===== DIAGNOSTIC 0: Entity position coverage =====
    print("\n" + "=" * 70)
    print("DIAGNOSTIC 0: Entity Position Coverage & Text")
    print("=" * 70)
    total_ents = 0
    found_ents = 0
    for i, sample in enumerate(samples):
        entities = sample["_entities"]
        positions = sample["_entity_positions"]
        n_ent = sample["_n_ent"]
        text = tokenizer.decode(sample["input_ids"][:sum(1 for x in sample["attention_mask"] if x == 1)])
        print(f"\n  Example {i}: entities={entities}, positions={positions}")
        print(f"  Text (first 200 chars): {text[:200]!r}")
        for j, (ent, pos) in enumerate(zip(entities, positions)):
            total_ents += 1
            if pos >= 0:
                found_ents += 1
            else:
                # Try to find why
                ent_title = ent.title()
                ent_tokens = tokenizer.encode(ent_title, add_special_tokens=False)
                ent_space = tokenizer.encode(f" {ent_title}", add_special_tokens=False)
                print(f"    MISSING: '{ent}' -> title='{ent_title}' tokens={ent_tokens} space_tokens={ent_space}")
                # Search in text
                if ent_title.lower() in text.lower():
                    idx = text.lower().index(ent_title.lower())
                    print(f"    Found in text at char {idx}: ...{text[max(0,idx-20):idx+30]}...")
    print(f"\n  Entity position coverage: {found_ents}/{total_ents} = {found_ents/max(total_ents,1):.3f}")

    print("\nRunning forward pass...")
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        outputs = model(batch)

    bcp_inputs = ep_layer.last_bcp_inputs

    # ===== DIAGNOSTIC 1: Truth table value distribution =====
    print("\n" + "=" * 70)
    print("DIAGNOSTIC 1: Truth Table Value Distribution")
    print("=" * 70)
    tt = bcp_inputs.truth_table.detach().float().cpu()  # (B, K, 2*M)
    is_nli = batch["is_nli"]
    active = torch.where(is_nli)[0]

    all_pos_values = []
    for local_idx, batch_idx in enumerate(active.tolist()):
        sample = samples[batch_idx]
        n_ent = sample["_n_ent"]
        pos_half = tt[local_idx, :n_ent, :N_PRED]
        all_pos_values.append(pos_half.reshape(-1))

    all_vals = torch.cat(all_pos_values)
    print(f"  Total supervised cells: {len(all_vals)}")
    print(f"  Mean: {all_vals.mean():.4f}")
    print(f"  Std:  {all_vals.std():.4f}")
    print(f"  Min:  {all_vals.min():.4f}")
    print(f"  Max:  {all_vals.max():.4f}")

    # Histogram
    bins = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    hist = torch.histogram(all_vals, bins=torch.tensor(bins))
    print("  Histogram of predicted truth values:")
    for i in range(len(bins) - 1):
        bar = "#" * int(hist.hist[i].item() / max(1, len(all_vals)) * 100)
        print(f"    [{bins[i]:.1f}-{bins[i+1]:.1f}): {int(hist.hist[i].item()):5d}  {bar}")

    # ===== DIAGNOSTIC 2: Per-example truth table comparison =====
    print("\n" + "=" * 70)
    print("DIAGNOSTIC 2: Predicted vs Oracle Truth Tables (first 4 examples)")
    print("=" * 70)
    for local_idx in range(min(4, len(active))):
        batch_idx = active[local_idx].item()
        sample = samples[batch_idx]
        n_ent = sample["_n_ent"]
        entities = sample["_entities"]
        oracle = sample["_oracle_tt"]  # (n_ent, N_UNARY)

        pred = tt[local_idx, :n_ent, :N_PRED].numpy()
        oracle_slice = oracle[:, :N_PRED]

        print(f"\n  Example {batch_idx}: {n_ent} entities: {entities}")
        print(f"  {'Entity':<12} {'Pred':<12} {'Predicted':>10} {'Oracle':>8} {'Match':>6}")
        for e in range(n_ent):
            for p in range(N_PRED):
                if oracle_slice[e, p] > 0 or pred[e, p] > 0.3:
                    match = "OK" if (pred[e, p] > 0.5) == (oracle_slice[e, p] > 0.5) else "MISS"
                    print(f"  {entities[e]:<12} {PREDICATES[p]:<12} {pred[e, p]:>10.4f} {oracle_slice[e, p]:>8.1f} {match:>6}")

    # ===== DIAGNOSTIC 3: Entity slot similarity =====
    print("\n" + "=" * 70)
    print("DIAGNOSTIC 3: Entity Slot Cosine Similarity (collapse check)")
    print("=" * 70)
    # We can get slot values from the truth table pattern — but better to check
    # if all entities produce the same fact predictions
    for local_idx in range(min(4, len(active))):
        batch_idx = active[local_idx].item()
        sample = samples[batch_idx]
        n_ent = sample["_n_ent"]
        entities = sample["_entities"]
        if n_ent < 2:
            continue

        pred_vecs = tt[local_idx, :n_ent, :N_PRED]  # (n_ent, N_PRED)
        # Cosine similarity between all pairs
        norms = pred_vecs.norm(dim=-1, keepdim=True).clamp(min=1e-8)
        normed = pred_vecs / norms
        cos_sim = normed @ normed.T

        print(f"\n  Example {batch_idx}: entities={entities}")
        print(f"  Cosine similarity matrix of fact predictions:")
        header = "  " + " " * 12 + "".join(f"{e[:8]:<10}" for e in entities)
        print(header)
        for i, e in enumerate(entities):
            row = f"  {e:<12}" + "".join(f"{cos_sim[i, j]:.4f}    " for j in range(n_ent))
            print(row)

    # ===== DIAGNOSTIC 4: Attention pattern analysis =====
    print("\n" + "=" * 70)
    print("DIAGNOSTIC 4: Cross-Attention Patterns")
    print("=" * 70)
    if attn_weights_captured:
        for iter_idx, weights in enumerate(attn_weights_captured[0]):
            # weights: (B_active, K, S)
            print(f"\n  Iteration {iter_idx}:")
            for local_idx in range(min(4, weights.shape[0])):
                batch_idx = active[local_idx].item()
                sample = samples[batch_idx]
                n_ent = sample["_n_ent"]
                entities = sample["_entities"]
                seq_len = int(batch["attention_mask"][batch_idx].sum().item())

                for e_idx in range(n_ent):
                    w = weights[local_idx, e_idx, :seq_len]
                    entropy = -(w * (w + 1e-10).log()).sum().item()
                    max_entropy = math.log(seq_len)
                    top5_positions = w.topk(min(5, seq_len)).indices.tolist()
                    top5_weights = w.topk(min(5, seq_len)).values.tolist()

                    # Decode what tokens are at top positions
                    input_ids = batch["input_ids"][batch_idx].cpu().tolist()
                    top_tokens = []
                    for pos, wt in zip(top5_positions, top5_weights):
                        tok = tokenizer.decode([input_ids[pos]])
                        top_tokens.append(f"'{tok}'@{pos}({wt:.3f})")

                    ent_pos = sample["_entity_positions"][e_idx] if e_idx < len(sample["_entity_positions"]) else -1
                    print(f"    Ex{batch_idx} {entities[e_idx]:<10} (pos={ent_pos}): "
                          f"entropy={entropy:.2f}/{max_entropy:.2f} "
                          f"top={', '.join(top_tokens[:3])}")

    # ===== DIAGNOSTIC 5: Overall extraction accuracy breakdown =====
    print("\n" + "=" * 70)
    print("DIAGNOSTIC 5: Extraction Accuracy Breakdown")
    print("=" * 70)
    total_cells = 0
    correct_cells = 0
    false_pos = 0
    false_neg = 0
    for local_idx, batch_idx in enumerate(active.tolist()):
        sample = samples[batch_idx]
        n_ent = sample["_n_ent"]
        oracle = sample["_oracle_tt"][:, :N_PRED]
        pred = (tt[local_idx, :n_ent, :N_PRED] > 0.5).numpy().astype(float)

        total_cells += n_ent * N_PRED
        correct_cells += (pred == oracle).sum()
        false_pos += ((pred == 1) & (oracle == 0)).sum()
        false_neg += ((pred == 0) & (oracle == 1)).sum()

    print(f"  Cell accuracy: {correct_cells}/{total_cells} = {correct_cells/max(total_cells,1):.4f}")
    print(f"  False positives: {false_pos} (predicted true, should be false)")
    print(f"  False negatives: {false_neg} (predicted false, should be true)")
    oracle_ones = sum((samples[b.item()]["_oracle_tt"][:samples[b.item()]["_n_ent"], :N_PRED] > 0).sum()
                       for b in active)
    oracle_zeros = total_cells - oracle_ones
    print(f"  Oracle 1s: {oracle_ones}, Oracle 0s: {oracle_zeros}")
    print(f"  Baseline (all-zero) accuracy: {oracle_zeros/max(total_cells,1):.4f}")


if __name__ == "__main__":
    main()

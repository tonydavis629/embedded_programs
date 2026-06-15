"""Probe every GPT-2 layer for entity-predicate discriminability.

For each of the 12 GPT-2 layers, collects hidden states at entity positions
and measures cosine-similarity gap between entities that DO vs DON'T have
each of the top predicates. Reports which layer(s), if any, carry enough
signal for the FactClassifier to extract facts.

Usage:
    uv run python scripts/diagnostics/probe_layer_discriminability.py
"""
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from transformers import GPT2LMHeadModel

from embedded_programs.runtime import setup_environment, load_tokenizer
from embedded_programs.data.proofwriter import iter_proofwriter_records, parse_proofwriter_record
from embedded_programs.data.nli import NLIDataEncoder, collate_nli_examples, move_nli_batch
from embedded_programs.compiled_models.reasoning.horn_clause_engine import (
    HornClauseEngine, PREDICATES, PRED_INDEX, N_PRED, N_UNARY,
)
from scripts.train.gpt2_horn_clause.train_gpt2_horn_clause import _find_positions_in_ids, HC_LABEL_TO_INDEX, DTYPE

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_LAYERS = 12
N_EXAMPLES = 200
BATCH_SIZE = 32


def collect_examples(tokenizer, n=N_EXAMPLES):
    encoder = NLIDataEncoder(tokenizer)
    engine = HornClauseEngine()
    examples = []
    for record in iter_proofwriter_records("validation"):
        if len(examples) >= n:
            break
        try:
            problem = parse_proofwriter_record(record)
            sample = encoder.build_sample(record)
            input_ids = sample["input_ids"]
            seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
            entities = engine._collect_entities(problem)

            ent_positions = [
                _find_positions_in_ids(input_ids, seq_len, ent.title(), tokenizer)
                for ent in entities
            ]
            # Only keep examples where at least 1 entity is found
            if not any(p >= 0 for p in ent_positions):
                continue

            # Oracle truth: which predicates are true for each entity
            ent_idx = {name: i for i, name in enumerate(entities)}
            oracle_tt = np.zeros((len(entities), N_UNARY))
            engine._encode_facts(oracle_tt, problem.facts, ent_idx)

            sample["_entity_positions"] = ent_positions
            sample["_oracle_tt"] = oracle_tt[:, :N_PRED]  # (n_ent, N_PRED) positive preds only
            sample["_entities"] = entities
            examples.append(sample)
        except (ValueError, KeyError):
            continue
    return examples


def build_simple_batch(examples):
    """Collate examples into a batch with just what GPT-2 needs."""
    return collate_nli_examples(examples)


def mean_cosine(A, B):
    """Mean cosine similarity between rows of A and rows of B."""
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + 1e-8)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-8)
    return (A_norm @ B_norm.T).mean()


def main():
    setup_environment()
    tokenizer = load_tokenizer()

    print("Collecting validation examples...")
    examples = collect_examples(tokenizer)
    print(f"Collected {len(examples)} examples.\n")

    # Find the top predicates across examples
    pred_counter = Counter()
    for ex in examples:
        oracle = ex["_oracle_tt"]
        for ent_i in range(oracle.shape[0]):
            for p_i in range(N_PRED):
                if oracle[ent_i, p_i] > 0.5:
                    pred_counter[PREDICATES[p_i]] += 1
    top_preds = [p for p, _ in pred_counter.most_common(5)]
    print(f"Top 5 predicates: {top_preds} (counts: {[pred_counter[p] for p in top_preds]})\n")

    # Load plain GPT-2 (no hybrid wrapper — we want raw layer outputs)
    print("Loading GPT-2...")
    model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
    model.config.use_cache = False
    model.eval()
    model.to(DEVICE)

    # Also load the phase2 fine-tuned weights to compare
    phase2_path = Path("/home/data/models/embedded_programs/horn_clause/phase2_final.pt")
    has_phase2 = phase2_path.exists()

    models_to_test = [("pretrained_gpt2", model)]

    if has_phase2:
        print("Loading phase2 fine-tuned GPT-2...")
        from embedded_programs.models.reasoning.horn_clause_model import HornClauseHybridGPT2
        hybrid = HornClauseHybridGPT2()
        hybrid.load_checkpoint(phase2_path)
        hybrid.eval()
        hybrid.to(DEVICE)
        # Extract the underlying GPT-2 for raw hidden states
        ft_model = hybrid.model
        models_to_test.append(("phase2_finetuned", ft_model))

    for model_name, gpt2_model in models_to_test:
        print(f"\n{'='*70}")
        print(f"  Model: {model_name}")
        print(f"{'='*70}")

        # Collect hidden states at every layer for all entity positions
        # layer_entity_data[layer] = list of (hidden_vec, set_of_true_preds)
        layer_entity_data = {l: [] for l in range(N_LAYERS + 1)}  # +1 for embeddings

        for start in range(0, len(examples), BATCH_SIZE):
            chunk = examples[start:start + BATCH_SIZE]
            batch = build_simple_batch(chunk)
            batch = move_nli_batch(batch, DEVICE)

            with torch.no_grad():
                outputs = gpt2_model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    output_hidden_states=True,
                    use_cache=False,
                )

            # outputs.hidden_states: tuple of (B, S, 768) for embedding + 12 layers
            all_hidden = outputs.hidden_states  # length 13

            for b_idx, ex in enumerate(chunk):
                ent_positions = ex["_entity_positions"]
                oracle = ex["_oracle_tt"]

                for ent_i, pos in enumerate(ent_positions):
                    if pos < 0 or ent_i >= oracle.shape[0]:
                        continue
                    true_preds = frozenset(
                        PREDICATES[p_i] for p_i in range(N_PRED)
                        if oracle[ent_i, p_i] > 0.5
                    )
                    for layer_idx in range(N_LAYERS + 1):
                        h = all_hidden[layer_idx][b_idx, pos].float().cpu().numpy()
                        layer_entity_data[layer_idx].append((h, true_preds))

        n_entities = len(layer_entity_data[0])
        print(f"\n  Total entity hidden states: {n_entities}")

        # For each layer, compute discriminability for each top predicate
        print(f"\n  {'Layer':<12} ", end="")
        for pred in top_preds:
            print(f"  {pred:>8}", end="")
        print(f"  {'MEAN GAP':>10}")
        print(f"  {'-'*12} ", end="")
        for _ in top_preds:
            print(f"  {'--------':>8}", end="")
        print(f"  {'----------':>10}")

        best_layer = -1
        best_gap = -1.0
        layer_gaps = {}

        for layer_idx in range(N_LAYERS + 1):
            data = layer_entity_data[layer_idx]
            label = f"{'embed' if layer_idx == 0 else f'layer {layer_idx-1}':>12}"
            print(f"  {label} ", end="")

            gaps = []
            for pred in top_preds:
                has_pred = np.array([h for h, ps in data if pred in ps])
                no_pred = np.array([h for h, ps in data if pred not in ps])

                if len(has_pred) < 3 or len(no_pred) < 3:
                    print(f"  {'n/a':>8}", end="")
                    continue

                within = mean_cosine(has_pred, has_pred)
                cross = mean_cosine(has_pred, no_pred)
                gap = within - cross
                gaps.append(gap)
                print(f"  {gap:>8.4f}", end="")

            mean_gap = np.mean(gaps) if gaps else 0.0
            layer_gaps[layer_idx] = mean_gap
            print(f"  {mean_gap:>10.4f}")

            if mean_gap > best_gap:
                best_gap = mean_gap
                best_layer = layer_idx

        best_name = "embed" if best_layer == 0 else f"layer {best_layer - 1}"
        print(f"\n  Best layer: {best_name} (mean gap = {best_gap:.4f})")

        if best_gap < 0.005:
            print("  ** CONCLUSION: No layer has meaningful discriminability.")
            print("     GPT-2 hidden states may not encode predicate membership in a way")
            print("     that's linearly separable at entity positions.")
        elif best_gap < 0.02:
            print("  ** CONCLUSION: Weak discriminability. Signal exists but is faint.")
            print(f"     Consider using {best_name} for extraction, but may need")
            print("     stronger supervision or a different extraction strategy.")
        else:
            print(f"  ** CONCLUSION: Reasonable discriminability at {best_name}.")
            print(f"     Current extract_layer=4 vs best={best_name}.")

        # Also report L2 distance (not just cosine) — cosine can miss magnitude differences
        print(f"\n  L2 distance analysis (best layer: {best_name}):")
        data = layer_entity_data[best_layer]
        for pred in top_preds:
            has_pred = np.array([h for h, ps in data if pred in ps])
            no_pred = np.array([h for h, ps in data if pred not in ps])
            if len(has_pred) < 3 or len(no_pred) < 3:
                continue
            # Mean pairwise L2 within vs across
            within_dists = []
            for i in range(min(50, len(has_pred))):
                for j in range(i + 1, min(50, len(has_pred))):
                    within_dists.append(np.linalg.norm(has_pred[i] - has_pred[j]))
            cross_dists = []
            for i in range(min(50, len(has_pred))):
                for j in range(min(50, len(no_pred))):
                    cross_dists.append(np.linalg.norm(has_pred[i] - no_pred[j]))
            print(f"    {pred}: within_L2={np.mean(within_dists):.2f}, "
                  f"cross_L2={np.mean(cross_dists):.2f}, "
                  f"ratio={np.mean(cross_dists)/max(np.mean(within_dists), 1e-8):.3f}")

        # Linear probe: train a tiny logistic regression per predicate at each layer
        print(f"\n  Linear probe accuracy (logistic regression per predicate per layer):")
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import cross_val_score

        print(f"  {'Layer':<12} ", end="")
        for pred in top_preds:
            print(f"  {pred:>8}", end="")
        print(f"  {'MEAN ACC':>10}")
        print(f"  {'-'*12} ", end="")
        for _ in top_preds:
            print(f"  {'--------':>8}", end="")
        print(f"  {'----------':>10}")

        best_probe_layer = -1
        best_probe_acc = 0.0

        for layer_idx in range(N_LAYERS + 1):
            data = layer_entity_data[layer_idx]
            label = f"{'embed' if layer_idx == 0 else f'layer {layer_idx-1}':>12}"
            print(f"  {label} ", end="")

            accs = []
            for pred in top_preds:
                X = np.array([h for h, _ in data])
                y = np.array([1 if pred in ps else 0 for _, ps in data])
                if y.sum() < 5 or (1 - y).sum() < 5:
                    print(f"  {'n/a':>8}", end="")
                    continue
                clf = LogisticRegression(max_iter=500, C=1.0, solver='lbfgs')
                try:
                    scores = cross_val_score(clf, X, y, cv=5, scoring='accuracy')
                    acc = scores.mean()
                except Exception:
                    acc = 0.0
                accs.append(acc)
                print(f"  {acc:>8.3f}", end="")

            mean_acc = np.mean(accs) if accs else 0.0
            print(f"  {mean_acc:>10.3f}")

            if mean_acc > best_probe_acc:
                best_probe_acc = mean_acc
                best_probe_layer = layer_idx

        best_probe_name = "embed" if best_probe_layer == 0 else f"layer {best_probe_layer - 1}"
        print(f"\n  Best linear probe layer: {best_probe_name} (mean accuracy = {best_probe_acc:.3f})")

        # Baseline: majority class accuracy
        for pred in top_preds:
            y = np.array([1 if pred in ps else 0 for _, ps in layer_entity_data[0]])
            majority = max(y.mean(), 1 - y.mean())
            print(f"    {pred}: majority baseline = {majority:.3f}")

    print(f"\n{'='*70}")
    print("  Done.")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()

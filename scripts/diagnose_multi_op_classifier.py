"""
Diagnose multi-op classifier failures.

Measures:
1. Confusion matrix per slot (slot 0 vs slot 1)
2. Whether the classifier defaults to the most common op
3. Softmax entropy / confidence per slot
4. Non-digit mask quality — what tokens the classifier actually sees
5. Pooled vector similarity across different op combinations
6. Whether classifier can distinguish ops when given GT hidden states
"""

import random
import sys
from collections import defaultdict, Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
import numpy as np
from transformers import GPT2TokenizerFast

from embedded_programs.constants import MODELS_ROOT, SEQ_LEN, DTYPE, GPT2_DIM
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
    collate_word_arithmetic,
)
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
    ROLE_DIGIT, ROLE_NONE, ROLE_OPERATOR, NUM_OP_TYPES,
)
from embedded_programs.compiled_models.arithmetic.gpt2_operation_classifier import GPT2OperationClassifier
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2
from embedded_programs.models.arithmetic.arithmetic_model import ArithmeticModel
from embedded_programs.runtime import setup_environment, load_tokenizer

OP_NAMES = {OP_ADD: "ADD", OP_SUB: "SUB", OP_MUL: "MUL", OP_DIV: "DIV"}


def main():
    setup_environment()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    encoder = GeneralArithmeticEncoder(tokenizer)
    rng = random.Random(42)

    early_layer = 4
    late_layer = 10
    base_model = ArithmeticHybridGPT2(early_layer=early_layer, late_layer=late_layer)
    ckpt_path = Path(MODELS_ROOT) / "word_arithmetic" / "best.pt"
    print(f"Loading: {ckpt_path}")
    model = ArithmeticModel(base_model).to(device)
    model.load_checkpoint(ckpt_path)
    model.set_digit_token_ids(
        [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
    )
    model.eval()

    classifier = model.operation_classifier
    classifier_layer = model.classifier_layer

    # ─── Generate samples ──────────────────────────────────────────────
    N_PER_TEMPLATE = 30
    samples = []
    for tmpl in SYNTH_MULTI_TRAIN_TEMPLATES:
        for _ in range(N_PER_TEMPLATE):
            s = build_multi_op_synthetic_sample(encoder, rng, templates=[tmpl], training=False)
            s["_ops_list"] = tmpl[0]
            samples.append(s)

    print(f"Generated {len(samples)} multi-op samples\n")

    # ─── 1. Run classifier on each sample, collect predictions ──────
    slot0_confusion = np.zeros((NUM_OP_TYPES, NUM_OP_TYPES), dtype=int)  # [gt][pred]
    slot1_confusion = np.zeros((NUM_OP_TYPES, NUM_OP_TYPES), dtype=int)
    per_combo = defaultdict(lambda: {"total": 0, "slot0_correct": 0, "slot1_correct": 0, "both_correct": 0})
    all_entropies_slot0 = []
    all_entropies_slot1 = []
    all_confidences_slot0 = []
    all_confidences_slot1 = []
    all_pooled_vecs = []
    all_combo_labels = []
    mask_stats = []
    slot0_pred_counts = Counter()
    slot1_pred_counts = Counter()

    for si, sample in enumerate(samples):
        ops_list = sample["_ops_list"]
        gt_ops = ops_list[:2]
        combo_key = f"{OP_NAMES[gt_ops[0]]}+{OP_NAMES[gt_ops[1]]}"

        batch = collate_word_arithmetic([sample])
        batch = {k: v.to(device) for k, v in batch.items()}

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            model(batch)

        early_hidden = model.state.early_hidden_states  # (1, T, D)
        cls_hidden = model.state.classifier_hidden_states  # (1, T, D)

        if early_hidden is None or cls_hidden is None:
            continue

        # Role detection from early layer
        with torch.no_grad():
            role_logits, _, _ = model.encoder.expression_detector(early_hidden)

        pred_roles = role_logits.argmax(-1)  # (1, T)
        attn = batch["attention_mask"].bool()  # (1, T)
        T = cls_hidden.shape[1]
        attn = attn[:, :T]
        pred_roles = pred_roles[:, :T]
        non_digit_mask = (pred_roles != ROLE_DIGIT) & attn

        # Mask statistics
        n_total = int(attn.sum().item())
        n_non_digit = int(non_digit_mask.sum().item())
        n_digit = n_total - n_non_digit
        mask_stats.append({"total": n_total, "non_digit": n_non_digit, "digit": n_digit})

        # Run classifier
        with torch.no_grad():
            logits = classifier(cls_hidden, non_digit_mask, multi_op=True)  # (1, MAX_OPS, NUM_OP_TYPES)

        probs = F.softmax(logits[0].float(), dim=-1)  # (MAX_OPS, NUM_OP_TYPES)
        pred_ops = logits[0, :2].argmax(-1).tolist()

        # Confusion matrices
        slot0_confusion[gt_ops[0]][pred_ops[0]] += 1
        slot1_confusion[gt_ops[1]][pred_ops[1]] += 1

        slot0_pred_counts[OP_NAMES.get(pred_ops[0], "?")] += 1
        slot1_pred_counts[OP_NAMES.get(pred_ops[1], "?")] += 1

        # Per-combo stats
        stats = per_combo[combo_key]
        stats["total"] += 1
        if pred_ops[0] == gt_ops[0]:
            stats["slot0_correct"] += 1
        if pred_ops[1] == gt_ops[1]:
            stats["slot1_correct"] += 1
        if pred_ops[0] == gt_ops[0] and pred_ops[1] == gt_ops[1]:
            stats["both_correct"] += 1

        # Entropy and confidence per slot
        for slot_i, slot_probs in enumerate(probs[:2]):
            entropy = -float((slot_probs * torch.log(slot_probs + 1e-8)).sum())
            confidence = float(slot_probs.max())
            if slot_i == 0:
                all_entropies_slot0.append(entropy)
                all_confidences_slot0.append(confidence)
            else:
                all_entropies_slot1.append(entropy)
                all_confidences_slot1.append(confidence)

        # Capture pooled vector for similarity analysis
        with torch.no_grad():
            x = classifier.proj(cls_hidden)
            positions = torch.arange(T, device=device)
            x = x + classifier.pos_embed(positions).unsqueeze(0)
            kpm = ~non_digit_mask
            for layer in classifier.layers:
                attn_out, _ = layer['self_attn'](x, x, x, key_padding_mask=kpm)
                x = layer['norm1'](x + attn_out)
                x = layer['norm2'](x + layer['ffn'](x))
            query = classifier.pool_query.expand(1, -1, -1)
            pooled, _ = classifier.pool_attn(query, x, x, key_padding_mask=kpm)
            pooled_vec = pooled.squeeze(1).squeeze(0).float().cpu()
        all_pooled_vecs.append(pooled_vec)
        all_combo_labels.append(combo_key)

    # ─── Print results ──────────────────────────────────────────────

    print("=" * 70)
    print("  SLOT 0 CONFUSION MATRIX (rows=GT, cols=predicted)")
    print("=" * 70)
    op_names_list = ["ADD", "SUB", "MUL", "DIV"]
    print(f"{'':>8s}", end="")
    for name in op_names_list:
        print(f" {name:>6s}", end="")
    print()
    for gi in range(NUM_OP_TYPES):
        row_total = slot0_confusion[gi].sum()
        print(f"{op_names_list[gi]:>8s}", end="")
        for pi in range(NUM_OP_TYPES):
            cnt = slot0_confusion[gi][pi]
            pct = 100 * cnt / max(row_total, 1)
            print(f" {cnt:4d}({pct:2.0f})", end="")
        print()

    print(f"\n{'=' * 70}")
    print("  SLOT 1 CONFUSION MATRIX (rows=GT, cols=predicted)")
    print("=" * 70)
    print(f"{'':>8s}", end="")
    for name in op_names_list:
        print(f" {name:>6s}", end="")
    print()
    for gi in range(NUM_OP_TYPES):
        row_total = slot1_confusion[gi].sum()
        print(f"{op_names_list[gi]:>8s}", end="")
        for pi in range(NUM_OP_TYPES):
            cnt = slot1_confusion[gi][pi]
            pct = 100 * cnt / max(row_total, 1)
            print(f" {cnt:4d}({pct:2.0f})", end="")
        print()

    print(f"\n{'=' * 70}")
    print("  PREDICTION DISTRIBUTION")
    print("=" * 70)
    print(f"  Slot 0 pred counts: {dict(slot0_pred_counts)}")
    print(f"  Slot 1 pred counts: {dict(slot1_pred_counts)}")

    print(f"\n{'=' * 70}")
    print("  PER OP-COMBO ACCURACY")
    print("=" * 70)
    print(f"  {'Combo':>14s} {'N':>5s} {'Slot0':>7s} {'Slot1':>7s} {'Both':>7s}")
    print(f"  {'-'*14} {'-'*5} {'-'*7} {'-'*7} {'-'*7}")
    for combo in sorted(per_combo.keys()):
        s = per_combo[combo]
        n = s["total"]
        s0 = 100 * s["slot0_correct"] / n
        s1 = 100 * s["slot1_correct"] / n
        both = 100 * s["both_correct"] / n
        print(f"  {combo:>14s} {n:5d} {s0:6.1f}% {s1:6.1f}% {both:6.1f}%")

    print(f"\n{'=' * 70}")
    print("  CONFIDENCE & ENTROPY")
    print("=" * 70)
    print(f"  Slot 0: entropy={np.mean(all_entropies_slot0):.3f}  confidence={np.mean(all_confidences_slot0):.3f}")
    print(f"  Slot 1: entropy={np.mean(all_entropies_slot1):.3f}  confidence={np.mean(all_confidences_slot1):.3f}")

    print(f"\n{'=' * 70}")
    print("  NON-DIGIT MASK STATISTICS")
    print("=" * 70)
    avg_total = np.mean([m["total"] for m in mask_stats])
    avg_nd = np.mean([m["non_digit"] for m in mask_stats])
    avg_d = np.mean([m["digit"] for m in mask_stats])
    print(f"  Avg tokens: {avg_total:.0f}  non-digit: {avg_nd:.0f} ({100*avg_nd/avg_total:.0f}%)  digit: {avg_d:.0f}")

    # ─── Pooled vector similarity analysis ──────────────────────────
    print(f"\n{'=' * 70}")
    print("  POOLED VECTOR SIMILARITY (cosine) BETWEEN OP COMBOS")
    print("=" * 70)

    combo_vecs = defaultdict(list)
    for vec, label in zip(all_pooled_vecs, all_combo_labels):
        combo_vecs[label].append(vec)

    combo_means = {}
    for combo, vecs in combo_vecs.items():
        combo_means[combo] = torch.stack(vecs).mean(dim=0)

    combos_sorted = sorted(combo_means.keys())
    print(f"  {'':>14s}", end="")
    for c in combos_sorted:
        print(f" {c:>10s}", end="")
    print()
    for c1 in combos_sorted:
        print(f"  {c1:>14s}", end="")
        for c2 in combos_sorted:
            sim = float(F.cosine_similarity(combo_means[c1].unsqueeze(0), combo_means[c2].unsqueeze(0)))
            print(f" {sim:10.3f}", end="")
        print()

    # Intra-combo vs inter-combo variance
    print(f"\n  Intra-combo cosine sim (within same combo):")
    for combo, vecs in sorted(combo_vecs.items()):
        if len(vecs) < 2:
            continue
        stacked = torch.stack(vecs)
        normed = F.normalize(stacked, dim=1)
        sims = (normed @ normed.T)
        mask = torch.triu(torch.ones_like(sims, dtype=torch.bool), diagonal=1)
        mean_sim = float(sims[mask].mean())
        print(f"    {combo:>14s}: {mean_sim:.3f}")

    # ─── Single-op classifier comparison ────────────────────────────
    print(f"\n{'=' * 70}")
    print("  SINGLE-OP HEAD vs MULTI-OP HEAD (same pooled vector)")
    print("=" * 70)
    print("  For each multi-op sample, does the single-op head predict slot0's GT op?")
    single_correct = 0
    single_total = 0
    for si, sample in enumerate(samples):
        ops_list = sample["_ops_list"]
        gt_op0 = ops_list[0]
        batch = collate_word_arithmetic([sample])
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            model(batch)
        cls_hidden = model.state.classifier_hidden_states
        early_hidden = model.state.early_hidden_states
        if cls_hidden is None or early_hidden is None:
            continue
        with torch.no_grad():
            role_logits, _, _ = model.encoder.expression_detector(early_hidden)
        pred_roles = role_logits.argmax(-1)
        attn = batch["attention_mask"][:, :cls_hidden.shape[1]].bool()
        non_digit_mask = (pred_roles[:, :cls_hidden.shape[1]] != ROLE_DIGIT) & attn
        with torch.no_grad():
            single_logits = classifier(cls_hidden, non_digit_mask, multi_op=False)
        pred = int(single_logits[0].argmax(-1).item())
        if pred == gt_op0:
            single_correct += 1
        single_total += 1
    print(f"  Single-op head accuracy on slot0: {single_correct}/{single_total} = {100*single_correct/max(single_total,1):.1f}%")

    # ─── Check: does multi-op head output vary with the text? ───────
    print(f"\n{'=' * 70}")
    print("  DOES MULTI-OP HEAD OUTPUT DEPEND ON TEXT OR JUST DEFAULT?")
    print("=" * 70)
    # Generate samples with ADD+ADD vs MUL+SUB and compare predictions
    aa_preds = []
    ms_preds = []
    for tmpl in SYNTH_MULTI_TRAIN_TEMPLATES:
        ops = tmpl[0]
        key = f"{OP_NAMES[ops[0]]}+{OP_NAMES[ops[1]]}"
        for _ in range(10):
            s = build_multi_op_synthetic_sample(encoder, rng, templates=[tmpl], training=False)
            batch = collate_word_arithmetic([s])
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                model(batch)
            cls_hidden = model.state.classifier_hidden_states
            early_hidden = model.state.early_hidden_states
            if cls_hidden is None or early_hidden is None:
                continue
            with torch.no_grad():
                role_logits, _, _ = model.encoder.expression_detector(early_hidden)
            pr = role_logits.argmax(-1)
            attn = batch["attention_mask"][:, :cls_hidden.shape[1]].bool()
            ndm = (pr[:, :cls_hidden.shape[1]] != ROLE_DIGIT) & attn
            with torch.no_grad():
                logits = classifier(cls_hidden, ndm, multi_op=True)
            pred = logits[0, :2].argmax(-1).tolist()
            if key == "ADD+ADD":
                aa_preds.append(pred)
            elif key == "MUL+SUB":
                ms_preds.append(pred)

    if aa_preds:
        aa_c = Counter(tuple(p) for p in aa_preds)
        print(f"  ADD+ADD predictions: {dict(aa_c)}")
    if ms_preds:
        ms_c = Counter(tuple(p) for p in ms_preds)
        print(f"  MUL+SUB predictions: {dict(ms_c)}")


if __name__ == "__main__":
    main()

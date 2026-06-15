"""Probe why FactClassifier truth table predictions plateau.

Loads the latest phase2 checkpoint, runs ~100 validation examples through the
hybrid model, and prints 6 diagnostic reports:
  Q1: Truth table calibration (predicted values split by oracle target)
  Q2: Entity slot differentiation (pairwise cosine similarity)
  Q3: Cross-attention patterns (top attended tokens per entity slot)
  Q4: Per-entity predictions vs oracle (side-by-side)
  Q5: Gradient norms for cross-attention parameter groups
  Q6: SoftBCPEngine input regime (truth table distribution, rule activations)
"""
import math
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
)
from embedded_programs.data.nli import NLIDataEncoder, move_nli_batch
from embedded_programs.compiled_models.reasoning.horn_clause_engine import (
    HornClauseEngine,
    PREDICATES,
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
N_EXAMPLES = 100
BATCH_SIZE = 32


def load_model_and_tokenizer():
    """Load hybrid model with phase2 checkpoint."""
    if not CHECKPOINT.exists():
        print(f"ERROR: No phase2 checkpoint at {CHECKPOINT}")
        print("Train phase2 first: uv run python scripts/train/gpt2_horn_clause/train_gpt2_horn_clause.py --phase 2")
        sys.exit(1)

    setup_environment()
    tokenizer = load_tokenizer()
    model = HornClauseHybridGPT2(layer_index=10)
    label_token_ids = {
        label: tokenizer.encode(f" {label}", add_special_tokens=False)[0]
        for label in LABELS
    }
    model.set_label_tokens(label_token_ids)
    model.load_checkpoint(CHECKPOINT)
    model.to(DEVICE)
    model.eval()
    return model, tokenizer


def collect_validation_data(tokenizer, n_examples=N_EXAMPLES):
    """Collect validation examples with oracle truth tables."""
    encoder = NLIDataEncoder(tokenizer)
    engine = HornClauseEngine()

    samples = []
    problems = []
    records = []
    for record in iter_proofwriter_records("validation"):
        if len(samples) >= n_examples:
            break
        try:
            problem = parse_proofwriter_record(record)
            sample = encoder.build_sample(record)
            sample["_problem"] = problem

            # Entity positions
            input_ids = sample["input_ids"]
            seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
            entities = engine._collect_entities(problem)
            sample["_entity_positions"] = [
                _find_positions_in_ids(input_ids, seq_len, ent.title(), tokenizer)
                for ent in entities
            ]
            # Predicate positions
            sample["_predicate_positions"] = [
                _find_positions_in_ids(input_ids, seq_len, pred_name, tokenizer)
                for pred_name in PREDICATES
            ]

            # Oracle truth table
            ent_idx = {name: i for i, name in enumerate(entities)}
            n_ent = len(entities)
            oracle_tt = np.zeros((n_ent, N_UNARY))
            engine._encode_facts(oracle_tt, problem.facts, ent_idx)
            # Map into FactClassifier coordinates
            target_tt = np.zeros((MAX_ENTITY_SLOTS, 2 * MAX_PRED_SLOTS), dtype=np.float32)
            target_tt[:n_ent, :N_PRED] = oracle_tt[:, :N_PRED]
            tt_mask = np.zeros((MAX_ENTITY_SLOTS, 2 * MAX_PRED_SLOTS), dtype=np.float32)
            tt_mask[:n_ent, :N_PRED] = 1.0

            sample["_oracle_tt"] = target_tt
            sample["_oracle_tt_mask"] = tt_mask
            sample["_entities"] = entities
            sample["_n_ent"] = n_ent
            sample["_oracle_answer"] = HC_LABEL_TO_INDEX[engine.solve(problem)]

            samples.append(sample)
            problems.append(problem)
            records.append(record)
        except ValueError:
            continue

    print(f"Collected {len(samples)} validation examples")
    return samples, problems, records


def run_batched_forward(model, tokenizer, samples, problems):
    """Run model forward on all samples, collecting probe data and BCP outputs."""
    ep_layer = model.ep_layer
    fact_clf = ep_layer.fact_classifier

    all_probe_data = []
    all_bcp_inputs = []
    all_soft_outputs = []
    all_truth_tables = []

    for start in range(0, len(samples), BATCH_SIZE):
        end = min(start + BATCH_SIZE, len(samples))
        batch_samples = samples[start:end]
        batch_problems = problems[start:end]

        batch = build_eval_batch(tokenizer, batch_samples, batch_problems)
        batch = move_nli_batch(batch, DEVICE)

        # Enable probe capture
        fact_clf._probe_data = {}

        with torch.no_grad(), torch.autocast(
            device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()
        ):
            model(batch)

        # Collect results
        probe = fact_clf._probe_data
        all_probe_data.append({k: [t.cpu() for t in v] if isinstance(v, list) else v.cpu()
                               for k, v in probe.items()})
        if ep_layer.last_bcp_inputs is not None:
            bcp = ep_layer.last_bcp_inputs
            all_bcp_inputs.append({
                "truth_table": bcp.truth_table.detach().cpu().float(),
                "W_rule": bcp.W_rule.detach().cpu().float(),
                "W_cons": bcp.W_cons.detach().cpu().float(),
                "thresholds": bcp.thresholds.detach().cpu().float(),
                "query_entity": bcp.query_entity.detach().cpu().float(),
                "query_pred": bcp.query_pred.detach().cpu().float(),
            })
        if ep_layer.last_soft_output is not None:
            out = ep_layer.last_soft_output
            all_soft_outputs.append({
                "answer_logits": out.answer_logits.detach().cpu().float(),
                "known_logits": out.known_logits.detach().cpu().float(),
                "polarity_logits": out.polarity_logits.detach().cpu().float(),
            })

        # Disable probe
        fact_clf._probe_data = None

    return all_probe_data, all_bcp_inputs, all_soft_outputs


def report_q1(samples, all_bcp_inputs):
    """Q1: Are truth table predictions calibrated?"""
    print("\n" + "=" * 70)
    print("Q1: TRUTH TABLE CALIBRATION")
    print("=" * 70)

    pos_target_values = []  # predicted values where oracle=1
    neg_target_values = []  # predicted values where oracle=0

    offset = 0
    for bcp in all_bcp_inputs:
        tt = bcp["truth_table"]  # (B, K, 2*M)
        B = tt.shape[0]
        for local_idx in range(B):
            sample = samples[offset + local_idx]
            n_ent = sample["_n_ent"]
            oracle = torch.from_numpy(sample["_oracle_tt"][:n_ent, :N_PRED])
            pred = tt[local_idx, :n_ent, :N_PRED]

            pos_mask = oracle > 0.5
            neg_mask = oracle < 0.5

            if pos_mask.any():
                pos_target_values.append(pred[pos_mask])
            if neg_mask.any():
                neg_target_values.append(pred[neg_mask])
        offset += B

    pos_vals = torch.cat(pos_target_values) if pos_target_values else torch.tensor([])
    neg_vals = torch.cat(neg_target_values) if neg_target_values else torch.tensor([])

    print(f"\n  Oracle=1 cells ({len(pos_vals)} total):")
    if len(pos_vals) > 0:
        print(f"    Mean: {pos_vals.mean():.4f}  Std: {pos_vals.std():.4f}")
        print(f"    Min:  {pos_vals.min():.4f}  Max: {pos_vals.max():.4f}")
        print(f"    Fraction > 0.5: {(pos_vals > 0.5).float().mean():.4f}")
        print(f"    Fraction > 0.3: {(pos_vals > 0.3).float().mean():.4f}")

    print(f"\n  Oracle=0 cells ({len(neg_vals)} total):")
    if len(neg_vals) > 0:
        print(f"    Mean: {neg_vals.mean():.4f}  Std: {neg_vals.std():.4f}")
        print(f"    Min:  {neg_vals.min():.4f}  Max: {neg_vals.max():.4f}")
        print(f"    Fraction > 0.5: {(neg_vals > 0.5).float().mean():.4f}")
        print(f"    Fraction > 0.3: {(neg_vals > 0.3).float().mean():.4f}")

    # Histogram
    all_vals = torch.cat([pos_vals, neg_vals]) if len(pos_vals) > 0 else neg_vals
    bins = torch.linspace(0.0, 1.0, 11)
    print(f"\n  Histogram (positive target | negative target):")
    pos_hist = torch.histogram(pos_vals, bins=bins).hist if len(pos_vals) > 0 else torch.zeros(10)
    neg_hist = torch.histogram(neg_vals, bins=bins).hist if len(neg_vals) > 0 else torch.zeros(10)
    for i in range(10):
        p = int(pos_hist[i].item())
        n = int(neg_hist[i].item())
        p_bar = "#" * min(p * 40 // max(int(pos_hist.max().item()), 1), 40)
        n_bar = "-" * min(n * 40 // max(int(neg_hist.max().item()), 1), 40)
        print(f"    [{bins[i]:.1f}-{bins[i+1]:.1f}): pos={p:5d} {p_bar}")
        print(f"             neg={n:5d} {n_bar}")

    # Separation diagnostic
    if len(pos_vals) > 0 and len(neg_vals) > 0:
        sep = pos_vals.mean() - neg_vals.mean()
        print(f"\n  Mean separation (pos - neg): {sep:.4f}")
        if sep < 0.1:
            print("  WARNING: Very low separation — model cannot distinguish positive from negative cells")
        elif sep < 0.3:
            print("  WARNING: Low separation — model differentiates weakly")


def report_q2(samples, all_probe_data):
    """Q2: Are entity slots differentiating across entities?"""
    print("\n" + "=" * 70)
    print("Q2: ENTITY SLOT DIFFERENTIATION")
    print("=" * 70)

    init_cosines = []
    final_cosines = []

    offset = 0
    for probe in all_probe_data:
        entity_slots_list = probe["entity_slots"]  # list of (B, K, D) per iteration
        init_slots = entity_slots_list[0]   # before cross-attention
        final_slots = entity_slots_list[-1]  # after final iteration
        B = init_slots.shape[0]

        for local_idx in range(B):
            sample = samples[offset + local_idx]
            n_ent = sample["_n_ent"]
            if n_ent < 2:
                continue

            # Initial slots
            init_s = init_slots[local_idx, :n_ent].float()  # (n_ent, D)
            init_normed = F.normalize(init_s, dim=-1)
            init_cos = init_normed @ init_normed.T
            # Extract upper triangle
            mask = torch.triu(torch.ones(n_ent, n_ent, dtype=torch.bool), diagonal=1)
            init_cosines.append(init_cos[mask])

            # Final slots
            final_s = final_slots[local_idx, :n_ent].float()
            final_normed = F.normalize(final_s, dim=-1)
            final_cos = final_normed @ final_normed.T
            final_cosines.append(final_cos[mask])

        offset += B

    if init_cosines:
        init_all = torch.cat(init_cosines)
        final_all = torch.cat(final_cosines)
        print(f"\n  Pairwise cosine similarity ({len(init_all)} pairs):")
        print(f"  {'':>20} {'Mean':>8} {'Std':>8} {'Min':>8} {'Max':>8}")
        print(f"  {'Initial (pre-xattn)':>20} {init_all.mean():>8.4f} {init_all.std():>8.4f} "
              f"{init_all.min():>8.4f} {init_all.max():>8.4f}")
        print(f"  {'Final (post-xattn)':>20} {final_all.mean():>8.4f} {final_all.std():>8.4f} "
              f"{final_all.min():>8.4f} {final_all.max():>8.4f}")
        delta = final_all.mean() - init_all.mean()
        print(f"\n  Change in mean cosine sim: {delta:+.4f}")
        if final_all.mean() > 0.95:
            print("  WARNING: Slots nearly identical — cross-attention not differentiating entities")
        elif final_all.mean() > 0.8:
            print("  WARNING: Slots moderately similar — differentiation is weak")
        else:
            print("  OK: Slots are reasonably diverse")
    else:
        print("  No multi-entity examples found")


def report_q3(samples, all_probe_data, tokenizer, n_show=8):
    """Q3: Where is cross-attention looking?"""
    print("\n" + "=" * 70)
    print("Q3: CROSS-ATTENTION PATTERNS")
    print("=" * 70)

    shown = 0
    offset = 0
    for probe in all_probe_data:
        attn_list = probe["attn_weights"]  # list of (B, K, S) per iteration
        if not attn_list:
            continue
        B = attn_list[0].shape[0]

        for local_idx in range(B):
            if shown >= n_show:
                break
            sample = samples[offset + local_idx]
            n_ent = sample["_n_ent"]
            entities = sample["_entities"]
            input_ids = sample["input_ids"]
            seq_len = sum(1 for x in sample["attention_mask"] if x == 1)

            print(f"\n  Example {offset + local_idx}: entities={entities}")
            for iter_idx, attn_w in enumerate(attn_list):
                print(f"    Iteration {iter_idx}:")
                top_positions_per_entity = []
                for e_idx in range(n_ent):
                    w = attn_w[local_idx, e_idx, :seq_len].float()
                    entropy = -(w * (w + 1e-10).log()).sum().item()
                    max_entropy = math.log(seq_len)
                    top5 = w.topk(min(5, seq_len))
                    tokens_str = []
                    for pos, wt in zip(top5.indices.tolist(), top5.values.tolist()):
                        tok = tokenizer.decode([input_ids[pos]])
                        tokens_str.append(f"'{tok}'@{pos}({wt:.3f})")
                    top_positions_per_entity.append(set(top5.indices[:3].tolist()))
                    ent_pos = sample["_entity_positions"][e_idx] if e_idx < len(sample["_entity_positions"]) else -1
                    print(f"      {entities[e_idx]:<12} (pos={ent_pos:>3d}) "
                          f"H={entropy:.1f}/{max_entropy:.1f} "
                          f"| {', '.join(tokens_str)}")

                # Check overlap
                if len(top_positions_per_entity) >= 2:
                    all_tops = top_positions_per_entity[0]
                    for s in top_positions_per_entity[1:]:
                        all_tops = all_tops & s
                    if all_tops:
                        print(f"      ** All entities share top positions: {all_tops}")
            shown += 1
        offset += B


def report_q4(samples, all_probe_data, all_bcp_inputs, n_show=8):
    """Q4: Per-entity predictions vs oracle."""
    print("\n" + "=" * 70)
    print("Q4: PER-ENTITY PREDICTIONS VS ORACLE")
    print("=" * 70)

    shown = 0
    offset = 0
    bcp_offset = 0
    for probe_idx, probe in enumerate(all_probe_data):
        fact_logits = probe["fact_logits"].float()  # (B, K, n_pred_slots)
        bcp = all_bcp_inputs[probe_idx]
        tt = bcp["truth_table"]
        B = fact_logits.shape[0]

        for local_idx in range(B):
            if shown >= n_show:
                break
            sample = samples[offset + local_idx]
            n_ent = sample["_n_ent"]
            entities = sample["_entities"]
            oracle = sample["_oracle_tt"][:n_ent, :N_PRED]

            logits = fact_logits[local_idx, :n_ent, :N_PRED]
            predicted = tt[local_idx, :n_ent, :N_PRED]

            print(f"\n  Example {offset + local_idx}: {entities}")
            print(f"  {'Entity':<12} {'Predicate':<14} {'Oracle':>7} {'Pred':>7} {'Logit':>7} {'Match':>6}")
            for e in range(n_ent):
                for p in range(N_PRED):
                    o = oracle[e, p]
                    pr = predicted[e, p].item()
                    lg = logits[e, p].item()
                    if o > 0 or pr > 0.3:
                        match = "OK" if (pr > 0.5) == (o > 0.5) else "MISS"
                        print(f"  {entities[e]:<12} {PREDICATES[p]:<14} {o:>7.1f} {pr:>7.4f} {lg:>7.3f} {match:>6}")
            shown += 1
        offset += B


def report_q5(model, tokenizer, samples, problems):
    """Q5: Gradient norms for cross-attention parameter groups."""
    print("\n" + "=" * 70)
    print("Q5: GRADIENT NORMS")
    print("=" * 70)

    # Use a single small batch
    batch_samples = samples[:min(8, len(samples))]
    batch_problems = problems[:min(8, len(problems))]
    batch = build_eval_batch(tokenizer, batch_samples, batch_problems)
    batch = move_nli_batch(batch, DEVICE)

    ep_layer = model.ep_layer
    fact_clf = ep_layer.fact_classifier
    engine = HornClauseEngine()

    # Zero grads
    model.zero_grad()

    # Forward with gradients
    with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        model(batch)

    # Compute fact_loss on this batch
    bcp_inputs = ep_layer.last_bcp_inputs
    if bcp_inputs is None:
        print("  No BCP inputs — skipping gradient check")
        return

    # Build oracle targets for these samples
    oracle_tt_list = []
    oracle_mask_list = []
    for s in batch_samples:
        oracle_tt_list.append(torch.from_numpy(s["_oracle_tt"]).to(DEVICE))
        oracle_mask_list.append(torch.from_numpy(s["_oracle_tt_mask"]).to(DEVICE))

    oracle_tt = torch.stack(oracle_tt_list)
    oracle_mask = torch.stack(oracle_mask_list)

    # Compute fact loss (BCE with pos_weight)
    pred_tt = bcp_inputs.truth_table
    pos_weight = torch.tensor(8.0, device=DEVICE)
    fact_loss = F.binary_cross_entropy(
        pred_tt[oracle_mask > 0],
        oracle_tt[oracle_mask > 0].to(pred_tt.dtype),
        reduction="mean",
    )
    # Also add soft answer loss
    oracle_answers = {}
    for i, s in enumerate(batch_samples):
        oracle_answers[i] = s["_oracle_answer"]
    soft_loss = ep_layer.soft_answer_loss(oracle_answers)
    total_loss = fact_loss + soft_loss
    total_loss.backward()

    # Report gradient norms by parameter group
    groups = {
        "h_to_slot": fact_clf.h_to_slot,
        "h_to_key": fact_clf.h_to_key,
        "h_to_value": fact_clf.h_to_value,
        "slot_to_query": fact_clf.slot_to_query,
        "slot_gru": fact_clf.slot_gru,
        "fact_head": fact_clf.fact_head,
        "query_entity_head": fact_clf.query_entity_head,
        "rule_head": fact_clf.rule_head,
        "cons_head": fact_clf.cons_head,
    }

    print(f"\n  fact_loss={fact_loss.item():.4f}  soft_loss={soft_loss.item():.4f}")
    print(f"\n  {'Parameter Group':<22} {'Grad L2 Norm':>14} {'Param L2 Norm':>14} {'Ratio':>10}")
    print(f"  {'-'*22} {'-'*14} {'-'*14} {'-'*10}")

    for name, module in groups.items():
        grad_norm = 0.0
        param_norm = 0.0
        n_params = 0
        for p in module.parameters():
            if p.grad is not None:
                grad_norm += p.grad.float().norm().item() ** 2
                param_norm += p.data.float().norm().item() ** 2
                n_params += p.numel()
        grad_norm = grad_norm ** 0.5
        param_norm = param_norm ** 0.5
        ratio = grad_norm / max(param_norm, 1e-8)
        print(f"  {name:<22} {grad_norm:>14.6f} {param_norm:>14.4f} {ratio:>10.6f}")

    # Check threshold logits gradient
    if fact_clf.threshold_logits.grad is not None:
        g = fact_clf.threshold_logits.grad.float().norm().item()
        p = fact_clf.threshold_logits.data.float().norm().item()
        print(f"  {'threshold_logits':<22} {g:>14.6f} {p:>14.4f} {g/max(p, 1e-8):>10.6f}")

    model.zero_grad()


def report_q6(samples, all_bcp_inputs, all_soft_outputs):
    """Q6: Are SoftBCPEngine inputs in the right regime?"""
    print("\n" + "=" * 70)
    print("Q6: SOFT BCP ENGINE REGIME")
    print("=" * 70)

    all_tt_values = []
    all_rule_activations = []
    all_rules_fired = []
    all_convergence_gaps = []

    offset = 0
    for bcp in all_bcp_inputs:
        tt = bcp["truth_table"]       # (B, K, 2*M)
        W_rule = bcp["W_rule"]         # (B, 2*M, R)
        thresholds = bcp["thresholds"]  # (B, R)
        B = tt.shape[0]

        for b in range(B):
            sample = samples[offset + b]
            n_ent = sample["_n_ent"]
            # Collect truth table values for valid entity rows
            tt_vals = tt[b, :n_ent, :N_PRED].reshape(-1)
            all_tt_values.append(tt_vals)

            # Compute rule activations: truth_table @ W_rule_norm
            W_rule_norm = W_rule[b] / (W_rule[b].sum(dim=0, keepdim=True) + 1e-8)
            for e in range(n_ent):
                activations = tt[b, e] @ W_rule_norm  # (R,)
                all_rule_activations.append(activations)
                fired = (activations > thresholds[b]).float().sum().item()
                all_rules_fired.append(fired)

            # Convergence gap: run one step of soft forward chaining manually
            tt_input = tt[b:b+1]
            W_rule_b = W_rule[b:b+1]
            W_cons_b = bcp["W_cons"][b:b+1]
            thresh_b = thresholds[b:b+1]
            W_rule_n = W_rule_b / (W_rule_b.sum(dim=1, keepdim=True) + 1e-8)
            act = tt_input @ W_rule_n  # (1, K, R)
            fired_soft = torch.sigmoid(15.0 * (act - thresh_b.unsqueeze(1)))
            W_cons_n = W_cons_b / (W_cons_b.sum(dim=1, keepdim=True) + 1e-8)
            new_facts = fired_soft @ W_cons_n  # (1, K, 2*M)
            new_tt = torch.sigmoid(15.0 * (new_facts - 0.5))
            updated = tt_input + F.softplus(new_tt - tt_input, beta=20.0)
            updated = updated.clamp(0.0, 1.0)
            gap = (updated - tt_input).abs().mean().item()
            all_convergence_gaps.append(gap)

        offset += B

    tt_all = torch.cat(all_tt_values)
    print(f"\n  Truth table values fed to soft engine ({len(tt_all)} cells):")
    print(f"    Mean: {tt_all.mean():.4f}  Std: {tt_all.std():.4f}")
    print(f"    Min:  {tt_all.min():.4f}  Max: {tt_all.max():.4f}")
    print(f"    Fraction > 0.5: {(tt_all > 0.5).float().mean():.4f}")
    print(f"    Fraction > 0.3: {(tt_all > 0.3).float().mean():.4f}")
    print(f"    Fraction < 0.1: {(tt_all < 0.1).float().mean():.4f}")

    if all_rule_activations:
        rule_act = torch.cat(all_rule_activations)
        print(f"\n  Rule activations ({len(rule_act)} entity-rule pairs):")
        print(f"    Mean: {rule_act.mean():.4f}  Std: {rule_act.std():.4f}")
        print(f"    Min:  {rule_act.min():.4f}  Max: {rule_act.max():.4f}")

    print(f"\n  Rules fired per entity (hard threshold):")
    fired_arr = np.array(all_rules_fired)
    print(f"    Mean: {fired_arr.mean():.2f}  Std: {fired_arr.std():.2f}")
    print(f"    Min:  {fired_arr.min():.0f}  Max: {fired_arr.max():.0f}")
    print(f"    Fraction with 0 rules fired: {(fired_arr == 0).mean():.4f}")

    print(f"\n  Convergence gap (mean |updated - initial| per example):")
    gap_arr = np.array(all_convergence_gaps)
    print(f"    Mean: {gap_arr.mean():.6f}  Std: {gap_arr.std():.6f}")
    print(f"    Min:  {gap_arr.min():.6f}  Max: {gap_arr.max():.6f}")
    if gap_arr.mean() < 0.01:
        print("    WARNING: Very small convergence gap — forward chaining is essentially a no-op")


def main():
    print("Loading model...")
    model, tokenizer = load_model_and_tokenizer()

    print("Collecting validation data...")
    samples, problems, records = collect_validation_data(tokenizer, N_EXAMPLES)

    print(f"Running forward passes on {len(samples)} examples...")
    all_probe_data, all_bcp_inputs, all_soft_outputs = run_batched_forward(
        model, tokenizer, samples, problems
    )

    # Q1: Truth table calibration
    report_q1(samples, all_bcp_inputs)

    # Q2: Entity slot differentiation
    report_q2(samples, all_probe_data)

    # Q3: Cross-attention patterns
    report_q3(samples, all_probe_data, tokenizer, n_show=8)

    # Q4: Per-entity predictions vs oracle
    report_q4(samples, all_probe_data, all_bcp_inputs, n_show=8)

    # Q5: Gradient norms (requires grad-enabled forward)
    print("\nRunning gradient probe (single batch with grads)...")
    report_q5(model, tokenizer, samples, problems)

    # Q6: Soft BCP engine regime
    report_q6(samples, all_bcp_inputs, all_soft_outputs)

    print("\n" + "=" * 70)
    print("DONE — review reports above to diagnose the fact_loss plateau")
    print("=" * 70)


if __name__ == "__main__":
    main()

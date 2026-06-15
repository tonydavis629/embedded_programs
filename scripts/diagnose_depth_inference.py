"""Diagnose depth>0 inference failure in the soft BCP engine.

Loads the phase2 checkpoint, runs inference on validation examples stratified by
depth, and produces a structured report identifying the primary bottleneck
preventing rule-based inference.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast

from embedded_programs.compiled_models.reasoning.horn_clause_engine import (
    HornClauseEngine, PREDICATES, PRED_INDEX, N_PRED, N_UNARY, _is_universal_unary,
)
from embedded_programs.compiled_models.reasoning.horn_clause_program import (
    FrozenHornClauseProgram, LABELS, LABEL_TO_INDEX,
)
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import (
    MAX_ENTITY_SLOTS, MAX_PRED_SLOTS, MAX_RULES, SoftBCPInputs,
)
from embedded_programs.models.reasoning.horn_clause_model import HornClauseHybridGPT2
from embedded_programs.data.proofwriter import (
    iter_proofwriter_records, parse_proofwriter_record, PWProblem, VAR_SYMBOL,
)
from embedded_programs.data.nli import NLIDataEncoder, collate_nli_examples, move_nli_batch

CHECKPOINT = Path("/home/data/models/embedded_programs/gpt2_horn_clause/phase3_final.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_PER_DEPTH = 50
DEPTHS = [0, 1, 2, 3]


# ---------------------------------------------------------------------------
# Oracle target construction (adapted from MixedBatchGenerator._build_oracle_targets)
# ---------------------------------------------------------------------------

def build_oracle_targets(problem: PWProblem, engine: HornClauseEngine):
    """Build oracle truth table, rule matrices, and query targets."""
    entities = engine._collect_entities(problem)
    n_ent = len(entities)
    ent_idx = {name: i for i, name in enumerate(entities)}

    oracle_tt = np.zeros((n_ent, N_UNARY))
    engine._encode_facts(oracle_tt, problem.facts, ent_idx)

    # Map to FactClassifier coordinates
    known_target = np.zeros((MAX_ENTITY_SLOTS, MAX_PRED_SLOTS), dtype=np.float32)
    polarity_target = np.zeros((MAX_ENTITY_SLOTS, MAX_PRED_SLOTS), dtype=np.float32)
    known_mask = np.zeros((MAX_ENTITY_SLOTS, MAX_PRED_SLOTS), dtype=np.float32)
    for e in range(n_ent):
        for p in range(N_PRED):
            known_mask[e, p] = 1.0
            pos_stated = oracle_tt[e, p] > 0.5
            neg_stated = oracle_tt[e, N_PRED + p] > 0.5
            if pos_stated or neg_stated:
                known_target[e, p] = 1.0
                polarity_target[e, p] = 1.0 if pos_stated else 0.0
    polarity_mask = known_target.copy()

    # Full truth table in FactClassifier (B, K, 2P) layout
    tt_full = np.zeros((MAX_ENTITY_SLOTS, 2 * MAX_PRED_SLOTS), dtype=np.float32)
    tt_full[:n_ent, :N_PRED] = oracle_tt[:, :N_PRED]
    tt_full[:n_ent, MAX_PRED_SLOTS:MAX_PRED_SLOTS + N_PRED] = oracle_tt[:, N_PRED:]

    # Query targets
    q_ent_target = ent_idx.get(problem.query.subject, -1)
    q_pred_target = PRED_INDEX.get(problem.query.relation, -1)
    if q_pred_target >= 0 and problem.query.negated:
        q_pred_target += MAX_PRED_SLOTS

    # Rule matrices
    universal_rules = [r for r in problem.rules if _is_universal_unary(r)]
    W_rule_oracle, W_cons_oracle, thresh_oracle = engine._build_rule_matrices(universal_rules)
    n_rules_actual = len(universal_rules)

    rule_pos = np.zeros((MAX_PRED_SLOTS, MAX_RULES), dtype=np.float32)
    rule_neg = np.zeros((MAX_PRED_SLOTS, MAX_RULES), dtype=np.float32)
    cons_pos = np.zeros((MAX_RULES, MAX_PRED_SLOTS), dtype=np.float32)
    cons_neg = np.zeros((MAX_RULES, MAX_PRED_SLOTS), dtype=np.float32)
    threshold_target = np.ones(MAX_RULES, dtype=np.float32)

    if n_rules_actual > 0:
        rule_pos[:N_PRED, :n_rules_actual] = W_rule_oracle[:N_PRED, :]
        rule_neg[:N_PRED, :n_rules_actual] = W_rule_oracle[N_PRED:, :]
        cons_pos[:n_rules_actual, :N_PRED] = W_cons_oracle[:, :N_PRED]
        cons_neg[:n_rules_actual, :N_PRED] = W_cons_oracle[:, N_PRED:]
        threshold_target[:n_rules_actual] = thresh_oracle

    # Combine into W_rule (2P, MAX_RULES) and W_cons (MAX_RULES, 2P) in FactClassifier format
    W_rule_full = np.zeros((2 * MAX_PRED_SLOTS, MAX_RULES), dtype=np.float32)
    W_rule_full[:MAX_PRED_SLOTS, :] = rule_pos
    W_rule_full[MAX_PRED_SLOTS:, :] = rule_neg

    W_cons_full = np.zeros((MAX_RULES, 2 * MAX_PRED_SLOTS), dtype=np.float32)
    W_cons_full[:, :MAX_PRED_SLOTS] = cons_pos
    W_cons_full[:, MAX_PRED_SLOTS:] = cons_neg

    return {
        "known_target": known_target,
        "polarity_target": polarity_target,
        "known_mask": known_mask,
        "polarity_mask": polarity_mask,
        "tt_full": tt_full,
        "W_rule": W_rule_full,
        "W_cons": W_cons_full,
        "thresholds": threshold_target,
        "q_ent": q_ent_target,
        "q_pred": q_pred_target,
        "n_rules": n_rules_actual,
        "n_entities": n_ent,
    }


def _find_positions_in_ids(input_ids, seq_len, name, tokenizer, with_space=True):
    candidates = []
    if with_space:
        candidates.append(tokenizer.encode(f" {name}", add_special_tokens=False))
    candidates.append(tokenizer.encode(name, add_special_tokens=False))
    found = -1
    for tokens in candidates:
        if not tokens:
            continue
        for i in range(seq_len - len(tokens) + 1):
            if input_ids[i:i + len(tokens)] == tokens:
                found = i + len(tokens) - 1
    return found


def find_entity_positions(sample, problem, engine, tokenizer):
    input_ids = sample["input_ids"]
    seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
    return [
        _find_positions_in_ids(input_ids, seq_len, entity.title(), tokenizer)
        for entity in engine._collect_entities(problem)
    ]


def find_predicate_positions(sample, tokenizer):
    input_ids = sample["input_ids"]
    seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
    return [
        _find_positions_in_ids(input_ids, seq_len, pred_name, tokenizer)
        for pred_name in PREDICATES
    ]


# ---------------------------------------------------------------------------
# Modules
# ---------------------------------------------------------------------------

def module1_truth_table_quality(bcp_inputs, oracle_list, depth_indices):
    """Compare predicted truth table against oracle known/polarity targets."""
    print("\n" + "=" * 70)
    print("SECTION 1: TRUTH TABLE QUALITY")
    print("=" * 70)

    fc_known = bcp_inputs.truth_table.detach().cpu()  # (B, K, 2P)
    verdicts = []
    for depth in DEPTHS:
        indices = depth_indices[depth]
        if not indices:
            print(f"  Depth-{depth}: no examples")
            continue

        known_f1s, pol_accs, indecisives = [], [], []
        for i in indices:
            oracle = oracle_list[i]
            tt_i = fc_known[i]  # (K, 2P)
            P = MAX_PRED_SLOTS

            # Reconstruct predicted known gate: known = max(pos, neg) > threshold
            pred_known = torch.max(tt_i[:, :P], tt_i[:, P:])  # (K, P)
            pred_known_bin = (pred_known > 0.3).float()

            oracle_known = torch.from_numpy(oracle["known_target"])
            mask = torch.from_numpy(oracle["known_mask"])

            # Known F1
            tp = (pred_known_bin * oracle_known * mask).sum()
            fp = (pred_known_bin * (1 - oracle_known) * mask).sum()
            fn = ((1 - pred_known_bin) * oracle_known * mask).sum()
            precision = tp / (tp + fp + 1e-8)
            recall = tp / (tp + fn + 1e-8)
            f1 = 2 * precision * recall / (precision + recall + 1e-8)
            known_f1s.append(f1.item())

            # Polarity accuracy where oracle known=1
            oracle_pol = torch.from_numpy(oracle["polarity_target"])
            pol_mask = torch.from_numpy(oracle["polarity_mask"])
            if pol_mask.sum() > 0:
                pred_pol = (tt_i[:, :P] > tt_i[:, P:]).float()  # 1 = positive
                correct = ((pred_pol == oracle_pol) * pol_mask).sum()
                pol_accs.append((correct / pol_mask.sum()).item())

            # Indecisive zone
            total_cells = (mask.sum() * 2).item()  # pos + neg
            if total_cells > 0:
                vals_pos = tt_i[:, :P][mask > 0]
                vals_neg = tt_i[:, P:][mask[:, :P] > 0] if P <= tt_i.shape[1] // 2 else vals_pos
                all_vals = torch.cat([vals_pos, vals_neg])
                indecisive = ((all_vals > 0.2) & (all_vals < 0.8)).float().mean()
                indecisives.append(indecisive.item())

        kf1 = np.mean(known_f1s) if known_f1s else 0
        pa = np.mean(pol_accs) if pol_accs else 0
        ind = np.mean(indecisives) if indecisives else 0
        status = "PASS" if kf1 > 0.7 and pa > 0.8 else "FAIL"
        verdicts.append(status)
        print(f"  Depth-{depth}: known_F1={kf1:.3f}, polarity_acc={pa:.3f}, indecisive={ind:.1%}")

    overall = "PASS" if all(v == "PASS" for v in verdicts) else "FAIL"
    print(f"  Verdict: [{overall}]")
    return overall


def module2_rule_matrix_quality(bcp_inputs, oracle_list, depth_indices):
    """Analyze W_rule sparsity, normalization, and activation vs threshold."""
    print("\n" + "=" * 70)
    print("SECTION 2: RULE MATRIX QUALITY")
    print("=" * 70)

    W_rule = bcp_inputs.W_rule.detach().cpu()  # (B, 2P, n_rules)
    W_cons = bcp_inputs.W_cons.detach().cpu()  # (B, n_rules, 2P)
    thresholds = bcp_inputs.thresholds.detach().cpu()  # (B, n_rules)
    tt = bcp_inputs.truth_table.detach().cpu()

    B = W_rule.shape[0]

    # Global statistics
    cells_gt01 = []
    cells_gt05 = []
    col_sums = []
    max_norm_weights = []
    activation_exceeds_thresh = []
    cons_active_per_rule = []

    for i in range(B):
        oracle = oracle_list[i]
        n_oracle_rules = oracle["n_rules"]

        for r in range(MAX_RULES):
            col = W_rule[i, :, r]  # (2P,)
            n_gt01 = (col > 0.1).sum().item()
            n_gt05 = (col > 0.5).sum().item()
            cells_gt01.append(n_gt01)
            cells_gt05.append(n_gt05)
            col_sums.append(col.sum().item())

            # Normalized weight
            s = col.sum().item() + 1e-8
            max_norm = (col / s).max().item()
            max_norm_weights.append(max_norm)

            # Activation vs threshold
            act = (tt[i] @ (col / s)).max().item()
            thresh = thresholds[i, r].item()
            activation_exceeds_thresh.append(act > thresh)

            # Cons sparsity
            cons_col = W_cons[i, r, :]
            n_cons_active = (cons_col > 0.5).sum().item()
            cons_active_per_rule.append(n_cons_active)

    avg_gt01 = np.mean(cells_gt01)
    avg_gt05 = np.mean(cells_gt05)
    avg_col_sum = np.mean(col_sums)
    avg_max_norm = np.mean(max_norm_weights)
    frac_exceeds = np.mean(activation_exceeds_thresh)
    avg_cons = np.mean(cons_active_per_rule)

    print(f"  Avg cells>0.1 per rule column: {avg_gt01:.1f} (oracle: ~2)")
    print(f"  Avg cells>0.5 per rule column: {avg_gt05:.1f}")
    print(f"  W_rule column sum (normalization denominator): {avg_col_sum:.2f}")
    print(f"  Max W_rule_norm per rule: {avg_max_norm:.4f}")
    print(f"  Activation > threshold for {frac_exceeds:.1%} of rules")
    print(f"  Avg consequent cells>0.5 per rule: {avg_cons:.2f} (oracle: ~1)")

    # Per-depth oracle comparison
    print("\n  --- Per-depth oracle comparison ---")
    for depth in DEPTHS:
        indices = depth_indices[depth]
        if not indices:
            continue
        rule_precisions, rule_recalls, thresh_maes = [], [], []
        for i in indices:
            oracle = oracle_list[i]
            n_rules = oracle["n_rules"]
            if n_rules == 0:
                continue
            oracle_W = torch.from_numpy(oracle["W_rule"])  # (2P, MAX_RULES)
            pred_W = (W_rule[i] > 0.5).float()
            for r in range(n_rules):
                o_col = oracle_W[:, r]
                p_col = pred_W[:, r]
                tp = (o_col * p_col).sum()
                fp = ((1 - o_col) * p_col).sum()
                fn = (o_col * (1 - p_col)).sum()
                prec = tp / (tp + fp + 1e-8)
                rec = tp / (tp + fn + 1e-8)
                rule_precisions.append(prec.item())
                rule_recalls.append(rec.item())

            oracle_thresh = torch.from_numpy(oracle["thresholds"][:n_rules])
            pred_thresh = thresholds[i, :n_rules]
            thresh_maes.append((pred_thresh - oracle_thresh).abs().mean().item())

        rp = np.mean(rule_precisions) if rule_precisions else 0
        rr = np.mean(rule_recalls) if rule_recalls else 0
        tm = np.mean(thresh_maes) if thresh_maes else 0
        print(f"  Depth-{depth}: rule_precision={rp:.3f}, rule_recall={rr:.3f}, threshold_MAE={tm:.3f}")

    # Verdict
    if avg_gt01 > 10:
        verdict = "FAIL — rule columns are diffuse (avg cells>0.1 = {:.1f})".format(avg_gt01)
    elif frac_exceeds < 0.05:
        verdict = "FAIL — activations never exceed thresholds ({:.1%})".format(frac_exceeds)
    elif avg_max_norm < 0.05:
        verdict = "FAIL — normalization kills signal (max_norm={:.4f})".format(avg_max_norm)
    else:
        verdict = "PASS"
    print(f"  Verdict: [{verdict}]")
    return verdict


def module3_propagation_mechanics(bcp_inputs, oracle_list, depth_indices, soft_engine):
    """Re-run propagation manually to measure per-step behavior and oracle injection."""
    print("\n" + "=" * 70)
    print("SECTION 3: PROPAGATION MECHANICS")
    print("=" * 70)

    tt_init = bcp_inputs.truth_table.detach().clone()
    W_rule = bcp_inputs.W_rule.detach().clone()
    W_cons = bcp_inputs.W_cons.detach().clone()
    thresholds = bcp_inputs.thresholds.detach().clone()

    # --- Per-step delta and firing rates ---
    print("\n  --- Per-step delta (predicted inputs, beta=15) ---")
    tt = tt_init.clone()
    beta = 15.0
    for step in range(10):
        W_rule_norm = W_rule / (W_rule.sum(dim=1, keepdim=True) + 1e-8)
        activations = tt @ W_rule_norm
        fired = torch.sigmoid(beta * (activations - thresholds.unsqueeze(1)))
        W_cons_norm = W_cons / (W_cons.sum(dim=1, keepdim=True) + 1e-8)
        new_facts = fired @ W_cons_norm
        new_tt = torch.sigmoid(beta * (new_facts - 0.5))
        tt_new = tt + F.softplus(new_tt - tt, beta=20.0)
        tt_new = tt_new.clamp(0.0, 1.0)

        delta = (tt_new - tt).abs().sum(dim=(1, 2)).mean().item()
        fire_rate = (fired > 0.5).float().mean().item()
        print(f"    Step {step+1:2d}: delta={delta:.6f}, firing_rate={fire_rate:.4%}")
        tt = tt_new

    total_change = (tt - tt_init).abs().sum(dim=(1, 2)).mean().item()
    print(f"  Total propagation change: {total_change:.6f}")

    # --- Beta sweep ---
    print("\n  --- Beta sweep ---")
    for beta_val in [1, 5, 10, 15, 30]:
        tt_sweep = tt_init.clone()
        for _ in range(10):
            tt_sweep = soft_engine.soft_forward_step(tt_sweep, W_rule, W_cons, thresholds, beta_val)
        sweep_delta = (tt_sweep - tt_init).abs().sum(dim=(1, 2)).mean().item()
        W_rule_norm = W_rule / (W_rule.sum(dim=1, keepdim=True) + 1e-8)
        act = tt_sweep @ W_rule_norm
        fire = (torch.sigmoid(beta_val * (act - thresholds.unsqueeze(1))) > 0.5).float().mean().item()
        print(f"    beta={beta_val:2d}: total_delta={sweep_delta:.6f}, final_firing={fire:.4%}")

    # --- Oracle injection ---
    print("\n  --- Oracle injection (depth>0 examples only) ---")
    deep_indices = []
    for d in [1, 2, 3]:
        deep_indices.extend(depth_indices.get(d, []))
    if not deep_indices:
        print("    No depth>0 examples to test")
        return "INCONCLUSIVE"

    # Build oracle tensors for deep examples
    B_full = tt_init.shape[0]
    oracle_tt = torch.zeros_like(tt_init)
    oracle_W_rule = torch.zeros_like(W_rule)
    oracle_W_cons = torch.zeros_like(W_cons)
    oracle_thresh = torch.ones_like(thresholds)

    for i in deep_indices:
        oracle = oracle_list[i]
        oracle_tt[i] = torch.from_numpy(oracle["tt_full"])
        oracle_W_rule[i] = torch.from_numpy(oracle["W_rule"])
        oracle_W_cons[i] = torch.from_numpy(oracle["W_cons"])
        oracle_thresh[i] = torch.from_numpy(oracle["thresholds"])

    configs = {
        "oracle_TT + oracle_rules": (oracle_tt, oracle_W_rule, oracle_W_cons, oracle_thresh),
        "oracle_TT + pred_rules":   (oracle_tt, W_rule, W_cons, thresholds),
        "pred_TT + oracle_rules":   (tt_init, oracle_W_rule, oracle_W_cons, oracle_thresh),
        "pred_TT + pred_rules":     (tt_init, W_rule, W_cons, thresholds),
    }

    injection_deltas = {}
    for name, (t, wr, wc, th) in configs.items():
        t_run = t.clone()
        for _ in range(10):
            t_run = soft_engine.soft_forward_step(t_run, wr, wc, th, 15.0)
        deep_delta = torch.stack([(t_run[i] - t[i]).abs().sum() for i in deep_indices]).mean().item()
        injection_deltas[name] = deep_delta
        print(f"    {name}: delta={deep_delta:.4f}")

    # Determine bottleneck
    oracle_oracle = injection_deltas["oracle_TT + oracle_rules"]
    oracle_pred = injection_deltas["oracle_TT + pred_rules"]
    pred_oracle = injection_deltas["pred_TT + oracle_rules"]
    pred_pred = injection_deltas["pred_TT + pred_rules"]

    if oracle_oracle < 0.1:
        verdict = "Bottleneck = engine (even oracle inputs don't propagate)"
    elif oracle_pred < 0.1 and pred_oracle > 0.1:
        verdict = "Bottleneck = rules (oracle TT + pred rules fails to propagate)"
    elif pred_oracle < 0.1 and oracle_pred > 0.1:
        verdict = "Bottleneck = TT (pred TT + oracle rules fails to propagate)"
    elif oracle_pred < 0.1 and pred_oracle < 0.1:
        verdict = "Bottleneck = both TT and rules"
    else:
        verdict = "Propagation works with oracle — model extraction is the bottleneck"
    print(f"  Verdict: [{verdict}]")
    return verdict


def module4_readout_head(bcp_inputs, oracle_list, depth_indices, soft_engine, oracle_answers):
    """Ablate readout head features to test if delta is used."""
    print("\n" + "=" * 70)
    print("SECTION 4: READOUT HEAD ABLATION")
    print("=" * 70)

    P = soft_engine.n_pred_slots

    def run_with_readout_mask(mask_name):
        """Run soft engine and selectively zero readout features."""
        output = soft_engine(bcp_inputs, beta=15.0)

        # Reconstruct readout to ablate
        tt_init = bcp_inputs.truth_table
        tt_final = tt_init.clone()
        W_rule = bcp_inputs.W_rule
        W_cons = bcp_inputs.W_cons
        thresholds = bcp_inputs.thresholds
        for _ in range(soft_engine.n_steps):
            tt_final = soft_engine.soft_forward_step(tt_final, W_rule, W_cons, thresholds, 15.0)

        query_entity = bcp_inputs.query_entity
        query_pred = bcp_inputs.query_pred
        query_weighted_tt = torch.einsum("bk,bkp->bp", query_entity, tt_final)
        query_weighted_tt_init = torch.einsum("bk,bkp->bp", query_entity, tt_init)
        delta = query_weighted_tt - query_weighted_tt_init

        delta_norm = delta.norm(dim=-1, keepdim=True)
        max_activation = query_weighted_tt.max(dim=-1, keepdim=True).values
        init_max = query_weighted_tt_init.max(dim=-1, keepdim=True).values
        n_cells = tt_final.shape[1] * tt_final.shape[2]
        convergence_gap = (tt_final - tt_init).abs().sum(dim=(1, 2)).unsqueeze(-1) / n_cells

        query_cell_pos = (query_weighted_tt[:, :P] * query_pred[:, :P]).sum(dim=-1, keepdim=True)
        query_cell_neg = (query_weighted_tt[:, P:] * query_pred[:, P:]).sum(dim=-1, keepdim=True)

        readout = torch.cat([
            query_weighted_tt, query_pred, delta, query_weighted_tt_init,
            delta_norm, max_activation, init_max, convergence_gap,
            query_cell_pos, query_cell_neg,
        ], dim=-1)

        # Apply ablation mask
        if mask_name == "no_delta":
            readout[:, 2*P:3*P] = 0  # delta
            readout[:, 4*P] = 0      # delta_norm scalar
        elif mask_name == "no_init":
            readout[:, 3*P:4*P] = 0  # init
            readout[:, 4*P+2] = 0    # init_max scalar
        elif mask_name == "no_post":
            readout[:, :P*1] = 0     # post-propagation tt
            readout[:, 4*P+1] = 0   # max_activation scalar

        known_logits = soft_engine.known_head(readout)
        polarity_logits = soft_engine.polarity_head(readout)
        known_log_probs = F.log_softmax(known_logits, dim=-1)
        polarity_log_probs = F.log_softmax(polarity_logits, dim=-1)
        answer_logits = torch.cat([
            known_log_probs[:, 0:1] + polarity_log_probs[:, 0:1],
            known_log_probs[:, 0:1] + polarity_log_probs[:, 1:2],
            known_log_probs[:, 1:2],
        ], dim=-1)
        return answer_logits

    # Run all variants
    variants = ["full", "no_delta", "no_init", "no_post"]
    results = {}
    with torch.no_grad():
        for variant in variants:
            if variant == "full":
                output = soft_engine(bcp_inputs, beta=15.0)
                logits = output.answer_logits
            else:
                logits = run_with_readout_mask(variant)
            results[variant] = logits.detach().cpu()

    # Compute accuracy per depth
    print("\n  --- 3-way accuracy per depth ---")
    print(f"  {'Depth':<8}", end="")
    for v in variants:
        print(f"{v:>12}", end="")
    print()

    for depth in DEPTHS:
        indices = depth_indices[depth]
        if not indices:
            continue
        print(f"  Depth-{depth:<4}", end="")
        for v in variants:
            correct = 0
            for i in indices:
                pred = results[v][i].argmax().item()
                if i in oracle_answers and pred == oracle_answers[i]:
                    correct += 1
            acc = correct / len(indices) if indices else 0
            print(f"{acc:>12.3f}", end="")
        print()

    # Delta L2 norm by depth
    print("\n  --- Delta L2 norm by depth ---")
    tt_init = bcp_inputs.truth_table.detach()
    tt_final = tt_init.clone()
    for _ in range(soft_engine.n_steps):
        tt_final = soft_engine.soft_forward_step(
            tt_final, bcp_inputs.W_rule.detach(), bcp_inputs.W_cons.detach(),
            bcp_inputs.thresholds.detach(), 15.0,
        )
    query_entity = bcp_inputs.query_entity.detach()
    qw_tt = torch.einsum("bk,bkp->bp", query_entity, tt_final)
    qw_tt_init = torch.einsum("bk,bkp->bp", query_entity, tt_init)
    delta = (qw_tt - qw_tt_init).cpu()

    for depth in DEPTHS:
        indices = depth_indices[depth]
        if not indices:
            continue
        norms = [delta[i].norm().item() for i in indices]
        print(f"  Depth-{depth}: delta_L2={np.mean(norms):.6f} (max={np.max(norms):.6f})")

    # Weight norm analysis
    print("\n  --- Known head weight norm by feature region ---")
    w = soft_engine.known_head[0].weight.detach().cpu()  # (64, readout_dim)
    regions = {
        "post_tt (0:64)": w[:, :2*P].norm().item(),
        "query_pred (64:128)": w[:, 2*P:4*P].norm().item() if w.shape[1] > 4*P else 0,
        "delta (128:192)": w[:, 2*P:3*P].norm().item(),
        "init_tt (192:256)": w[:, 3*P:4*P].norm().item(),
        "scalars (256:)": w[:, 4*P:].norm().item(),
    }
    # Correct region mapping for actual layout
    rdim = w.shape[1]
    regions = {
        f"post_tt (0:{2*P})": w[:, :2*P].norm().item(),
        f"query_pred ({2*P}:{4*P})": w[:, 2*P:4*P].norm().item(),
        f"delta ({4*P}:{6*P})": w[:, 4*P:6*P].norm().item(),
        f"init_tt ({6*P}:{8*P})": w[:, 6*P:8*P].norm().item(),
        f"scalars ({8*P}:{rdim})": w[:, 8*P:].norm().item(),
    }
    for region, norm in regions.items():
        print(f"    {region}: {norm:.4f}")

    # Determine if delta is used
    full_d0 = sum(1 for i in depth_indices.get(0, []) if results["full"][i].argmax().item() == oracle_answers.get(i, -1)) / max(len(depth_indices.get(0, [])), 1)
    nodelta_d0 = sum(1 for i in depth_indices.get(0, []) if results["no_delta"][i].argmax().item() == oracle_answers.get(i, -1)) / max(len(depth_indices.get(0, [])), 1)
    full_deep = sum(1 for d in [1,2,3] for i in depth_indices.get(d, []) if results["full"][i].argmax().item() == oracle_answers.get(i, -1))
    nodelta_deep = sum(1 for d in [1,2,3] for i in depth_indices.get(d, []) if results["no_delta"][i].argmax().item() == oracle_answers.get(i, -1))
    n_deep = sum(len(depth_indices.get(d, [])) for d in [1,2,3])

    delta_impact = abs(full_deep - nodelta_deep) / max(n_deep, 1)
    verdict = "uses" if delta_impact > 0.05 else "ignores"
    print(f"\n  Verdict: readout [{verdict}] propagation delta (impact={delta_impact:.3f})")
    return verdict


def module5_gradient_flow(model, batch, oracle_answers_dict):
    """Single forward+backward pass to measure gradient flow through propagation."""
    print("\n" + "=" * 70)
    print("SECTION 5: GRADIENT FLOW")
    print("=" * 70)

    model.train()

    # Small subset
    with torch.amp.autocast('cuda', dtype=torch.bfloat16):
        outputs = model(batch)

    ep = model.ep_layer
    if ep.last_soft_output is None:
        print("  No soft output — cannot compute gradient flow")
        return "INCONCLUSIVE"

    loss = ep.soft_answer_loss(oracle_answers_dict)
    if loss.item() == 0:
        print("  soft_answer_loss = 0 — no NLI examples in batch?")
        return "INCONCLUSIVE"

    model.zero_grad()
    loss.backward()

    # Collect grad norms
    fc = ep.fact_classifier
    params = {
        "rule_head[-1].weight": fc.rule_head[-1].weight,
        "cons_head[-1].weight": fc.cons_head[-1].weight,
        "threshold_logits": fc.threshold_logits,
        "known_head[0].weight": ep.soft_engine.known_head[0].weight,
        "polarity_head[0].weight": ep.soft_engine.polarity_head[0].weight,
        "entity_proj[0].weight": fc.entity_proj[0].weight,
        "fact_bilinear.weight": fc.fact_bilinear.weight,
    }

    print()
    grad_norms = {}
    for name, param in params.items():
        if param.grad is not None:
            gn = param.grad.float().norm().item()
        else:
            gn = 0.0
        grad_norms[name] = gn
        print(f"  {name:<30s}: grad_norm = {gn:.2e}")

    rule_grad = grad_norms.get("rule_head[-1].weight", 0)
    known_grad = grad_norms.get("known_head[0].weight", 1e-20)
    ratio = rule_grad / known_grad if known_grad > 0 else 0
    print(f"\n  Key ratio (rule_head / known_head): {ratio:.4f}")

    thresh_grad = grad_norms.get("threshold_logits", 0)
    print(f"  Threshold logits grad norm: {thresh_grad:.2e}")

    verdict = "PASS" if ratio > 0.1 else "FAIL — gradient doesn't flow through propagation to rule params"
    print(f"  Verdict: [{verdict}]")

    model.eval()
    return verdict


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 70)
    print("DEPTH INFERENCE DIAGNOSTIC REPORT")
    print("=" * 70)

    # --- Setup ---
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    encoder = NLIDataEncoder(tokenizer)
    engine = HornClauseEngine()

    model = HornClauseHybridGPT2()
    label_token_ids = {label: tokenizer.encode(f" {label}", add_special_tokens=False)[0] for label in LABELS}
    model.set_label_tokens(label_token_ids)

    if CHECKPOINT.exists():
        model.load_checkpoint(CHECKPOINT)
        print(f"Loaded checkpoint: {CHECKPOINT}")
    else:
        print(f"ERROR: No checkpoint at {CHECKPOINT}")
        return

    model.to(DEVICE)
    model.eval()

    # --- Collect examples stratified by depth ---
    print("\nCollecting examples...")
    depth_records = {d: [] for d in DEPTHS}
    for record in iter_proofwriter_records("validation"):
        d = record.get("depth")
        if d is not None and d in depth_records and len(depth_records[d]) < N_PER_DEPTH:
            try:
                parse_proofwriter_record(record)
            except ValueError:
                continue
            depth_records[d].append(record)
        if all(len(v) >= N_PER_DEPTH for v in depth_records.values()):
            break

    # Build flat list and track depth indices
    all_records = []
    depth_indices = {d: [] for d in DEPTHS}
    for d in DEPTHS:
        for record in depth_records[d]:
            depth_indices[d].append(len(all_records))
            all_records.append(record)

    print(f"  Collected: " + ", ".join(f"depth-{d}: {len(depth_indices[d])}" for d in DEPTHS))
    total = len(all_records)

    # Build samples and oracle targets
    samples = []
    problems = []
    oracle_list = []  # parallel to samples
    oracle_answers = {}  # index -> label_idx
    oracle_answers_dict = {}  # batch_idx -> label_idx for loss computation
    entity_positions_all = {}
    pred_positions_all = {}

    for idx, record in enumerate(all_records):
        problem = parse_proofwriter_record(record)
        problems.append(problem)
        sample = encoder.build_sample(record)
        samples.append(sample)

        oracle = build_oracle_targets(problem, engine)
        oracle_list.append(oracle)

        oracle_label = engine.solve(problem)
        oracle_answers[idx] = LABEL_TO_INDEX[oracle_label]
        oracle_answers_dict[idx] = LABEL_TO_INDEX[oracle_label]

        ent_pos = find_entity_positions(sample, problem, engine, tokenizer)
        entity_positions_all[idx] = ent_pos

        pred_pos = find_predicate_positions(sample, tokenizer)
        pred_positions_all[idx] = pred_pos

    # Collate and move batch
    batch = collate_nli_examples(samples)
    batch = move_nli_batch(batch, DEVICE)
    batch["is_nli"] = torch.ones(total, dtype=torch.bool, device=DEVICE)
    batch["prediction_positions"] = torch.tensor(
        [[s["prediction_positions"][0]] for s in samples], device=DEVICE,
    )
    batch["_entity_positions"] = entity_positions_all
    batch["_predicate_positions"] = pred_positions_all

    # Forward pass
    print("Running forward pass...")
    ep = model.ep_layer
    ep._last_is_nli = batch["is_nli"]
    model.extract_wrapper.set_context({
        "prediction_positions": batch["prediction_positions"],
        "is_nli": batch["is_nli"],
        "attention_mask": batch["attention_mask"],
        "_entity_positions": entity_positions_all,
        "_predicate_positions": pred_positions_all,
    })
    model.infer_wrapper.set_context({
        "prediction_positions": batch["prediction_positions"],
        "is_nli": batch["is_nli"],
        "attention_mask": batch["attention_mask"],
    })

    with torch.no_grad(), torch.amp.autocast('cuda', dtype=torch.bfloat16):
        outputs = model(batch)

    bcp_inputs = ep.last_bcp_inputs
    if bcp_inputs is None:
        print("ERROR: No BCP inputs captured. Check model configuration.")
        return

    # Ensure float32 for diagnostics
    bcp_inputs = SoftBCPInputs(
        truth_table=bcp_inputs.truth_table.float(),
        W_rule=bcp_inputs.W_rule.float(),
        W_cons=bcp_inputs.W_cons.float(),
        thresholds=bcp_inputs.thresholds.float(),
        query_entity=bcp_inputs.query_entity.float(),
        query_pred=bcp_inputs.query_pred.float(),
    )

    # Quick baseline: soft engine 3-way accuracy by depth
    soft_output = ep.last_soft_output
    if soft_output is not None:
        print("\n  --- Baseline soft engine accuracy ---")
        for depth in DEPTHS:
            indices = depth_indices[depth]
            if not indices:
                continue
            correct = sum(
                1 for i in indices
                if soft_output.answer_logits[i].argmax().item() == oracle_answers[i]
            )
            print(f"  Depth-{depth}: {correct}/{len(indices)} = {correct/len(indices):.3f}")

        # Answer distribution
        pred_labels = soft_output.answer_logits.argmax(dim=-1).cpu().tolist()
        dist = {l: sum(1 for p in pred_labels if p == i) for i, l in enumerate(LABELS)}
        print(f"  Predicted distribution: {dist}")

    # --- Run modules ---
    v1 = module1_truth_table_quality(bcp_inputs, oracle_list, depth_indices)
    v2 = module2_rule_matrix_quality(bcp_inputs, oracle_list, depth_indices)
    v3 = module3_propagation_mechanics(bcp_inputs, oracle_list, depth_indices, ep.soft_engine)
    v4 = module4_readout_head(bcp_inputs, oracle_list, depth_indices, ep.soft_engine, oracle_answers)

    # Module 5 needs training mode — re-run with smaller batch
    print("\n  (Re-running small batch in training mode for gradient analysis...)")
    small_n = min(16, total)
    small_samples = samples[:small_n]
    small_batch = collate_nli_examples(small_samples)
    small_batch = move_nli_batch(small_batch, DEVICE)
    small_batch["is_nli"] = torch.ones(small_n, dtype=torch.bool, device=DEVICE)
    small_batch["prediction_positions"] = torch.tensor(
        [[s["prediction_positions"][0]] for s in small_samples], device=DEVICE,
    )
    small_entity_pos = {i: entity_positions_all[i] for i in range(small_n)}
    small_pred_pos = {i: pred_positions_all[i] for i in range(small_n)}
    small_batch["_entity_positions"] = small_entity_pos
    small_batch["_predicate_positions"] = small_pred_pos
    small_oracle = {i: oracle_answers_dict[i] for i in range(small_n)}

    ep._last_is_nli = small_batch["is_nli"]
    model.extract_wrapper.set_context({
        "prediction_positions": small_batch["prediction_positions"],
        "is_nli": small_batch["is_nli"],
        "attention_mask": small_batch["attention_mask"],
        "_entity_positions": small_entity_pos,
        "_predicate_positions": small_pred_pos,
    })
    model.infer_wrapper.set_context({
        "prediction_positions": small_batch["prediction_positions"],
        "is_nli": small_batch["is_nli"],
        "attention_mask": small_batch["attention_mask"],
    })

    v5 = module5_gradient_flow(model, small_batch, small_oracle)

    # --- Summary ---
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"  Section 1 (Truth Table):   {v1}")
    print(f"  Section 2 (Rule Matrix):   {v2}")
    print(f"  Section 3 (Propagation):   {v3}")
    print(f"  Section 4 (Readout Head):  {v4}")
    print(f"  Section 5 (Gradient Flow): {v5}")

    # Identify primary bottleneck
    bottlenecks = []
    if "FAIL" in str(v1):
        bottlenecks.append("truth table quality")
    if "FAIL" in str(v2):
        bottlenecks.append("rule matrix quality")
    if "rules" in str(v3).lower():
        bottlenecks.append("rule extraction")
    if "TT" in str(v3):
        bottlenecks.append("truth table extraction")
    if "engine" in str(v3).lower():
        bottlenecks.append("soft engine mechanics")
    if "ignores" in str(v4):
        bottlenecks.append("readout ignores propagation")
    if "FAIL" in str(v5):
        bottlenecks.append("gradient flow blocked")

    if bottlenecks:
        print(f"\n  PRIMARY BOTTLENECK(S): {', '.join(bottlenecks)}")
    else:
        print(f"\n  PRIMARY BOTTLENECK: none identified — all modules pass")


if __name__ == "__main__":
    main()

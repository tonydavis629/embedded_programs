"""Diagnose SlotEncoder extraction quality on ProofWriter examples."""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import numpy as np
from transformers import GPT2TokenizerFast

from embedded_programs.compiled_models.reasoning.horn_clause_engine import HornClauseEngine
from embedded_programs.compiled_models.reasoning.horn_clause_program import FrozenHornClauseProgram, LABELS
from embedded_programs.compiled_models.reasoning.hard_matrix_engine import HardMatrixEngine
from embedded_programs.models.reasoning.horn_clause_model import HornClauseHybridGPT2
from embedded_programs.data.proofwriter import iter_proofwriter_records, parse_proofwriter_record
from embedded_programs.data.nli import NLIDataEncoder, collate_nli_examples, move_nli_batch

CHECKPOINT = Path("/home/data/models/embedded_programs/horn_clause/phase2_final.pt")
FALLBACK = Path("/home/data/models/embedded_programs/horn_clause/phase1_final.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
N_EXAMPLES = 20


def main():
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    encoder = NLIDataEncoder(tokenizer)
    engine = HornClauseEngine()
    hard_engine = HardMatrixEngine()

    model = HornClauseHybridGPT2()
    label_token_ids = {label: tokenizer.encode(f" {label}", add_special_tokens=False)[0] for label in LABELS}
    model.set_label_tokens(label_token_ids)

    if CHECKPOINT.exists():
        model.load_checkpoint(CHECKPOINT)
        print(f"Loaded checkpoint: {CHECKPOINT}")
    else:
        model.load_baseline_checkpoint(FALLBACK)
        print(f"No phase2 checkpoint, using phase1 baseline")

    model.to(DEVICE)
    model.eval()

    # Collect examples
    samples = []
    problems = []
    records = []
    for record in iter_proofwriter_records("validation"):
        if len(samples) >= N_EXAMPLES:
            break
        try:
            problem = parse_proofwriter_record(record)
        except ValueError:
            continue
        sample = encoder.build_sample(record)
        samples.append(sample)
        problems.append(problem)
        records.append(record)

    batch = collate_nli_examples(samples)
    batch = move_nli_batch(batch, DEVICE)
    batch["is_nli"] = torch.ones(len(samples), dtype=torch.bool, device=DEVICE)
    batch["prediction_positions"] = torch.tensor(
        [[s["prediction_positions"][0]] for s in samples], device=DEVICE
    )

    # Hook to capture hidden states at layer 6 input
    captured = {}
    def hook_fn(module, args, kwargs, output):
        # The block's input is args[0] (hidden_states)
        captured["hidden_states"] = args[0].detach()
        return output

    # Register hook on the wrapped block (which contains ep_layer)
    handle = model.wrapper.register_forward_hook(hook_fn, with_kwargs=True)

    ep = model.ep_layer
    ep._last_is_nli = batch["is_nli"]
    model.wrapper.set_context({
        "prediction_positions": batch["prediction_positions"],
        "is_nli": batch["is_nli"],
        "attention_mask": batch["attention_mask"],
    })

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        outputs = model(batch)

    handle.remove()

    # Now re-run slot encoder on the captured hidden states to get bcp_inputs
    with torch.no_grad():
        bcp_inputs = ep.slot_encoder(
            captured["hidden_states"].to(DEVICE),
            batch["attention_mask"],
        )

    soft_output = ep.last_soft_output
    last_answers = ep.last_answers

    # Extract tensors
    tt = bcp_inputs.truth_table.detach().cpu()
    W_rule = bcp_inputs.W_rule.detach().cpu()
    W_cons = bcp_inputs.W_cons.detach().cpu()
    thresholds = bcp_inputs.thresholds.detach().cpu()
    q_ent = bcp_inputs.query_entity.detach().cpu()
    q_pred = bcp_inputs.query_pred.detach().cpu()

    # Discretized versions
    hard_tt = (tt > 0.5).float().numpy()
    hard_W_rule = (W_rule > 0.5).float().numpy()
    hard_W_cons = (W_cons > 0.5).float().numpy()
    hard_thresholds = thresholds.numpy()
    q_ent_idx = q_ent.argmax(dim=-1).tolist()
    q_pred_idx = q_pred.argmax(dim=-1).tolist()

    print(f"\n{'='*80}")
    print(f"EXTRACTION DIAGNOSTICS ({len(samples)} examples)")
    print(f"{'='*80}\n")

    # Global statistics
    print("=== GLOBAL STATISTICS ===")
    print(f"Truth table shape: {tt.shape}")
    print(f"  Soft values - mean: {tt.mean():.4f}, std: {tt.std():.4f}")
    print(f"  Soft values - min: {tt.min():.4f}, max: {tt.max():.4f}")
    print(f"  Hard (>0.5) fraction: {hard_tt.mean():.4f}")
    print(f"  Values near 0.5 (0.3-0.7): {((tt > 0.3) & (tt < 0.7)).float().mean():.4f}")
    print()
    print(f"W_rule shape: {W_rule.shape}")
    print(f"  Soft values - mean: {W_rule.mean():.4f}, std: {W_rule.std():.4f}")
    print(f"  Hard (>0.5) fraction: {hard_W_rule.mean():.4f}")
    print(f"  Values near 0.5 (0.3-0.7): {((W_rule > 0.3) & (W_rule < 0.7)).float().mean():.4f}")
    print()
    print(f"W_cons shape: {W_cons.shape}")
    print(f"  Soft values - mean: {W_cons.mean():.4f}, std: {W_cons.std():.4f}")
    print(f"  Hard (>0.5) fraction: {hard_W_cons.mean():.4f}")
    print()
    print(f"Thresholds - mean: {thresholds.mean():.4f}, std: {thresholds.std():.4f}")
    print(f"  min: {thresholds.min():.4f}, max: {thresholds.max():.4f}")
    print()
    print(f"Query entity entropy: {-(q_ent * (q_ent + 1e-8).log()).sum(dim=-1).mean():.4f}")
    print(f"Query entity max prob: {q_ent.max(dim=-1).values.mean():.4f}")
    print(f"Query pred entropy: {-(q_pred * (q_pred + 1e-8).log()).sum(dim=-1).mean():.4f}")
    print(f"Query pred max prob: {q_pred.max(dim=-1).values.mean():.4f}")

    # Check if values are batch-invariant (same for all examples = not using hidden states)
    tt_var_across_batch = tt.var(dim=0).mean()
    W_rule_var_across_batch = W_rule.var(dim=0).mean()
    q_ent_var_across_batch = q_ent.var(dim=0).mean()
    q_pred_var_across_batch = q_pred.var(dim=0).mean()
    print(f"\n=== BATCH VARIANCE (low = ignoring input) ===")
    print(f"  truth_table var across batch: {tt_var_across_batch:.6f}")
    print(f"  W_rule var across batch: {W_rule_var_across_batch:.6f}")
    print(f"  query_entity var across batch: {q_ent_var_across_batch:.6f}")
    print(f"  query_pred var across batch: {q_pred_var_across_batch:.6f}")

    # Per-example diagnostics
    print(f"\n{'='*80}")
    print("PER-EXAMPLE DIAGNOSTICS")
    print(f"{'='*80}\n")

    extract_correct = 0
    answer_dist = {"True": 0, "False": 0, "Unknown": 0}
    for i in range(len(samples)):
        oracle_label = engine.solve(problems[i])
        text_label = records[i]["answer"]

        # Hard engine on extracted inputs
        extracted_answer = hard_engine.solve(
            hard_tt[i], hard_W_rule[i], hard_W_cons[i],
            hard_thresholds[i], q_ent_idx[i], q_pred_idx[i],
        )
        extracted_label = LABELS[extracted_answer]
        answer_dist[extracted_label] += 1
        match = extracted_label == oracle_label
        if match:
            extract_correct += 1

        # Soft engine prediction
        soft_pred = soft_output.answer_logits[i].argmax().item() if soft_output is not None else -1
        soft_label = LABELS[soft_pred] if soft_pred >= 0 else "?"

        # Key structural stats
        tt_i = tt[i].numpy()
        n_pos_facts = hard_tt[i, :, :32].sum()
        n_neg_facts = hard_tt[i, :, 32:].sum()
        n_rules_with_antecedents = (hard_W_rule[i].sum(axis=0) > 0).sum()
        n_rules_with_consequents = (hard_W_cons[i].sum(axis=1) > 0).sum()

        print(f"Ex {i:2d}: oracle={oracle_label:7s} extract={extracted_label:7s} soft={soft_label:7s} text={text_label:7s} {'OK' if match else 'MISS'}")
        print(f"  pos_facts={n_pos_facts:.0f} neg_facts={n_neg_facts:.0f} rules_w_ante={n_rules_with_antecedents} rules_w_cons={n_rules_with_consequents}")
        print(f"  q_ent={q_ent_idx[i]} (p={q_ent[i, q_ent_idx[i]]:.3f}) q_pred={q_pred_idx[i]} (p={q_pred[i, q_pred_idx[i]]:.3f})")

        if soft_output is not None:
            kp = torch.softmax(soft_output.known_logits[i].detach().cpu(), dim=-1)
            pp = torch.softmax(soft_output.polarity_logits[i].detach().cpu(), dim=-1)
            print(f"  heads: Known={kp[0]:.3f} Unknown={kp[1]:.3f} | True={pp[0]:.3f} False={pp[1]:.3f}")

        if hard_tt[i].sum() == 0:
            print(f"  ** ALL-ZERO truth table!")
        print()

    print(f"\nExtraction accuracy: {extract_correct}/{len(samples)} = {extract_correct/len(samples):.3f}")
    print(f"Extracted answer distribution: {answer_dist}")


if __name__ == "__main__":
    main()

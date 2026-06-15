"""Generate a concrete I/O example for the Horn Clause hybrid GPT-2 system.

Loads a single ProofWriter validation example, runs it through the full pipeline,
and writes a detailed markdown file showing every intermediate representation.
"""
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from embedded_programs.runtime import setup_environment, load_tokenizer
from embedded_programs.data.proofwriter import iter_proofwriter_records, parse_proofwriter_record
from embedded_programs.data.nli import NLIDataEncoder, move_nli_batch
from embedded_programs.compiled_models.reasoning.horn_clause_engine import (
    HornClauseEngine, PREDICATES, PRED_INDEX, N_PRED, N_UNARY,
)
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import MAX_ENTITY_SLOTS, MAX_PRED_SLOTS
from embedded_programs.compiled_models.reasoning.horn_clause_program import LABELS
from embedded_programs.models.reasoning.horn_clause_model import HornClauseHybridGPT2
from scripts.train.gpt2_horn_clause.train_gpt2_horn_clause import (
    build_eval_batch, _find_positions_in_ids, HC_LABEL_TO_INDEX, DTYPE,
)

CHECKPOINT_PATH = Path("/home/data/models/embedded_programs/horn_clause/phase2_final.pt")
OUTPUT_PATH = REPO_ROOT / "results" / "horn_clause_io_example.md"


def pick_example() -> tuple[dict, Any]:
    """Pick a validation example with >= 2 entities and some rules."""
    engine = HornClauseEngine()
    for record in iter_proofwriter_records("validation"):
        try:
            problem = parse_proofwriter_record(record)
        except ValueError:
            continue
        entities = engine._collect_entities(problem)
        if len(entities) >= 2 and len(problem.rules) >= 2:
            return record, problem
    raise RuntimeError("No suitable example found")


def build_oracle_tt(problem, engine):
    """Build oracle truth table in FactClassifier coordinates."""
    entities = engine._collect_entities(problem)
    n_ent = len(entities)
    ent_idx = {name: i for i, name in enumerate(entities)}
    oracle_tt = np.zeros((n_ent, N_UNARY))
    engine._encode_facts(oracle_tt, problem.facts, ent_idx)

    # Run forward chaining to get derived facts too
    universal_rules = [r for r in problem.rules if all(
        a.subject == "__VAR__" and a.obj is None for a in r.antecedents
    ) and r.consequent.subject == "__VAR__" and r.consequent.obj is None]

    W_rule, W_cons, thresholds = engine._build_rule_matrices(universal_rules)
    other_rules = [r for r in problem.rules if r not in universal_rules]
    bin_state = {}
    engine._encode_binary_facts(bin_state, problem.facts)
    ground_rules = engine._compile_ground_rules(other_rules, entities, ent_idx, bin_state)
    for _ in range(50):
        prev = oracle_tt.copy()
        oracle_tt = engine._compiled.forward_step(oracle_tt, W_rule, W_cons, thresholds)
        engine._apply_ground_rules_full(oracle_tt, ground_rules, bin_state, ent_idx)
        if np.allclose(oracle_tt, prev, atol=1e-6):
            break

    return oracle_tt, entities, ent_idx


def format_truth_table(tt, entities, predicates, title="Truth Table"):
    """Format a truth table as a markdown table."""
    lines = [f"### {title}\n"]
    header = "| Entity | " + " | ".join(predicates) + " |"
    sep = "|---|" + "|".join(["---"] * len(predicates)) + "|"
    lines.append(header)
    lines.append(sep)
    for i, ent in enumerate(entities):
        if i >= tt.shape[0]:
            break
        vals = []
        for j in range(min(len(predicates), tt.shape[1])):
            v = tt[i, j]
            if v > 0.5:
                vals.append("1")
            elif v > 0.1:
                vals.append(f"{v:.2f}")
            else:
                vals.append(".")
        lines.append(f"| {ent} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main():
    setup_environment()
    tokenizer = load_tokenizer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Pick example
    print("Picking example...")
    record, problem = pick_example()
    engine = HornClauseEngine()
    oracle_answer = engine.solve(problem)

    # 2. Build oracle truth table
    oracle_tt, entities, ent_idx = build_oracle_tt(problem, engine)

    # 3. Tokenize
    encoder = NLIDataEncoder(tokenizer)
    sample = encoder.build_sample(record)

    # 4. Build eval batch with entity/predicate positions
    batch = build_eval_batch(tokenizer, [sample], [problem])

    # Extract positions before moving to device
    entity_pos = batch["_entity_positions"][0]
    predicate_pos = batch["_predicate_positions"][0]

    # 5. Load model
    print("Loading model...")
    model = HornClauseHybridGPT2()
    if CHECKPOINT_PATH.exists():
        model.load_checkpoint(CHECKPOINT_PATH)
        print(f"Loaded checkpoint from {CHECKPOINT_PATH}")
    else:
        print(f"WARNING: No checkpoint at {CHECKPOINT_PATH}, using random weights")

    label_token_ids = {
        label: tokenizer.encode(f" {label}", add_special_tokens=False)[0]
        for label in LABELS
    }
    model.set_label_tokens(label_token_ids)
    model.to(device)
    model.eval()

    # 6. Run forward pass with TF32 disabled
    batch = move_nli_batch(batch, device)
    print("Running forward pass...")
    old_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_tf32

    # 7. Extract all intermediate results
    ep_layer = model.ep_layer
    bcp_inputs = ep_layer.last_bcp_inputs
    soft_output = ep_layer.last_soft_output
    hard_answers = ep_layer.last_answers

    # Decode the prompt text
    prompt_len = sample["prediction_positions"][0] + 1
    prompt_ids = sample["input_ids"][:prompt_len]
    prompt_text = tokenizer.decode(prompt_ids)

    # Get GPT-2 prediction
    pred_pos = batch["prediction_positions"][0, 0].item()
    label_token_tensor = torch.tensor(
        [label_token_ids[label] for label in LABELS], dtype=torch.long, device=device
    )
    answer_logits = outputs.logits[0, pred_pos][label_token_tensor]
    answer_probs = F.softmax(answer_logits, dim=-1)
    gpt2_pred_idx = answer_logits.argmax().item()
    gpt2_prediction = LABELS[gpt2_pred_idx]

    # Hard engine answer
    hard_answer_idx = hard_answers.get(0, (2, -1))[0] if hard_answers else 2
    hard_answer = LABELS[hard_answer_idx]

    # Soft engine outputs
    soft_known = soft_output.known_logits[0].detach().cpu() if soft_output else None
    soft_polarity = soft_output.polarity_logits[0].detach().cpu() if soft_output else None
    soft_answer = soft_output.answer_logits[0].detach().cpu() if soft_output else None

    # Predicted truth table
    pred_tt = bcp_inputs.truth_table[0].detach().cpu().numpy() if bcp_inputs else None

    # Query vectors
    query_entity = bcp_inputs.query_entity[0].detach().cpu().numpy() if bcp_inputs else None
    query_pred = bcp_inputs.query_pred[0].detach().cpu().numpy() if bcp_inputs else None

    # 8. Write markdown
    print("Writing markdown...")
    md_lines = []
    md_lines.append("# Horn Clause Hybrid GPT-2: Concrete I/O Example\n")
    md_lines.append("This document traces a single ProofWriter example through the full")
    md_lines.append("Horn Clause hybrid GPT-2 pipeline, showing every intermediate representation.\n")

    # Raw record
    md_lines.append("## 1. Raw ProofWriter Record\n")
    md_lines.append(f"**ID:** `{record['id']}`\n")
    md_lines.append(f"**Context:**\n> {record['context']}\n")
    md_lines.append(f"**Question:** {record['question']}\n")
    md_lines.append(f"**Gold Answer:** {record['answer']}\n")
    md_lines.append(f"**Depth:** {record.get('depth', 'N/A')}\n")

    # Parsed problem
    md_lines.append("## 2. Parsed Problem Structure\n")
    md_lines.append(f"**Entities:** {', '.join(entities)}\n")
    md_lines.append("**Facts:**")
    for fact in problem.facts:
        neg = "NOT " if fact.negated else ""
        if fact.obj:
            md_lines.append(f"- {neg}{fact.relation}({fact.subject}, {fact.obj})")
        else:
            md_lines.append(f"- {neg}{fact.relation}({fact.subject})")
    md_lines.append("")
    md_lines.append("**Rules:**")
    for rule in problem.rules:
        ants = []
        for a in rule.antecedents:
            neg = "NOT " if a.negated else ""
            if a.obj:
                ants.append(f"{neg}{a.relation}({a.subject}, {a.obj})")
            else:
                ants.append(f"{neg}{a.relation}({a.subject})")
        cons = rule.consequent
        neg = "NOT " if cons.negated else ""
        if cons.obj:
            cons_str = f"{neg}{cons.relation}({cons.subject}, {cons.obj})"
        else:
            cons_str = f"{neg}{cons.relation}({cons.subject})"
        md_lines.append(f"- IF {' AND '.join(ants)} THEN {cons_str}")
    md_lines.append("")
    q = problem.query
    neg = "NOT " if q.negated else ""
    q_str = f"{neg}{q.relation}({q.subject})" if not q.obj else f"{neg}{q.relation}({q.subject}, {q.obj})"
    md_lines.append(f"**Query:** {q_str}\n")
    md_lines.append(f"**Oracle Engine Answer:** {oracle_answer}\n")

    # Tokenized input
    md_lines.append("## 3. Tokenized Input Format\n")
    md_lines.append("The text prompt is tokenized and fed to GPT-2. The model predicts")
    md_lines.append("the answer token at the position after `Answer:`.\n")
    md_lines.append("```")
    md_lines.append(prompt_text)
    md_lines.append("```\n")
    md_lines.append(f"**Sequence length:** {prompt_len} tokens (padded to {len(sample['input_ids'])})\n")
    md_lines.append(f"**Prediction position:** token index {sample['prediction_positions'][0]}\n")

    # Entity positions
    md_lines.append("## 4. Entity Positions in Tokens\n")
    md_lines.append("The system locates each entity name in the token sequence.")
    md_lines.append("These positions tell the FactClassifier which hidden states to read.\n")
    md_lines.append("| Entity | Token Index | Token Text |")
    md_lines.append("|--------|-------------|------------|")
    for i, ent in enumerate(entities):
        pos = entity_pos[i] if i < len(entity_pos) else -1
        if pos >= 0 and pos < len(sample["input_ids"]):
            tok_text = tokenizer.decode([sample["input_ids"][pos]]).strip()
        else:
            tok_text = "(not found)"
        md_lines.append(f"| {ent} | {pos} | `{tok_text}` |")
    md_lines.append("")

    # Predicate positions
    md_lines.append("## 5. Predicate Positions in Tokens\n")
    md_lines.append("Similarly, each of the 14 fixed predicates is located in the token sequence.\n")
    md_lines.append("| Predicate | Token Index | Token Text |")
    md_lines.append("|-----------|-------------|------------|")
    for i, pred in enumerate(PREDICATES):
        pos = predicate_pos[i] if i < len(predicate_pos) else -1
        if pos >= 0 and pos < len(sample["input_ids"]):
            tok_text = tokenizer.decode([sample["input_ids"][pos]]).strip()
        else:
            tok_text = "(not found)"
        md_lines.append(f"| {pred} | {pos} | `{tok_text}` |")
    md_lines.append("")

    # Oracle truth table
    md_lines.append("## 6. Oracle Truth Table (after forward chaining)\n")
    md_lines.append("Ground-truth fact table computed by the symbolic HornClauseEngine.")
    md_lines.append("Rows = entities, columns = predicates. `1` = true, `.` = false.\n")
    # Show positive predicates only
    md_lines.append(format_truth_table(oracle_tt[:, :N_PRED], entities, list(PREDICATES),
                                        title="Oracle Truth Table (positive predicates)"))
    md_lines.append("")
    # Negated predicates
    neg_preds = [f"neg_{p}" for p in PREDICATES]
    md_lines.append(format_truth_table(oracle_tt[:, N_PRED:N_UNARY], entities, neg_preds,
                                        title="Oracle Truth Table (negated predicates)"))
    md_lines.append("")

    # Predicted truth table from FactClassifier
    md_lines.append("## 7. FactClassifier Predicted Truth Table\n")
    if pred_tt is not None:
        md_lines.append("Output of the learned FactClassifier (sigmoid probabilities).")
        md_lines.append("First half = positive predicates, second half = negated.\n")
        n_show = min(len(entities), MAX_ENTITY_SLOTS)
        # Positive predicates (first MAX_PRED_SLOTS columns, only first N_PRED are meaningful)
        pos_preds = list(PREDICATES)
        show_entities = entities[:n_show]
        md_lines.append(format_truth_table(
            pred_tt[:n_show, :N_PRED], show_entities, pos_preds,
            title="Predicted Truth Table (positive predicates)"))
        md_lines.append("")
        md_lines.append(format_truth_table(
            pred_tt[:n_show, MAX_PRED_SLOTS:MAX_PRED_SLOTS + N_PRED], show_entities, neg_preds,
            title="Predicted Truth Table (negated predicates)"))
    else:
        md_lines.append("*No FactClassifier output available.*")
    md_lines.append("")

    # Query vectors
    md_lines.append("## 8. Query Identification\n")
    if query_entity is not None:
        md_lines.append("The FactClassifier predicts which entity and predicate the question asks about.\n")
        md_lines.append("**Query entity distribution** (softmax over entity slots):\n")
        md_lines.append("| Entity Slot | Entity | Probability |")
        md_lines.append("|-------------|--------|-------------|")
        for i in range(min(len(entities), MAX_ENTITY_SLOTS)):
            md_lines.append(f"| {i} | {entities[i]} | {query_entity[i]:.4f} |")

        # Find ground-truth query entity
        q_ent_gt = ent_idx.get(problem.query.subject, -1)
        pred_q_ent = int(np.argmax(query_entity))
        md_lines.append(f"\n**Predicted query entity:** slot {pred_q_ent} ({entities[pred_q_ent] if pred_q_ent < len(entities) else '?'})")
        md_lines.append(f"**Ground-truth query entity:** slot {q_ent_gt} ({problem.query.subject})\n")

    if query_pred is not None:
        md_lines.append("**Query predicate distribution** (softmax over pos+neg predicate slots):\n")
        md_lines.append("| Slot | Predicate | Probability |")
        md_lines.append("|------|-----------|-------------|")
        # Show positive half
        for i in range(N_PRED):
            if query_pred[i] > 0.01:
                md_lines.append(f"| {i} | {PREDICATES[i]} | {query_pred[i]:.4f} |")
        # Show negative half
        for i in range(N_PRED):
            if query_pred[MAX_PRED_SLOTS + i] > 0.01:
                md_lines.append(f"| {MAX_PRED_SLOTS + i} | neg_{PREDICATES[i]} | {query_pred[MAX_PRED_SLOTS + i]:.4f} |")

        q_pred_gt = PRED_INDEX.get(problem.query.relation, -1)
        if q_pred_gt >= 0 and problem.query.negated:
            q_pred_gt += MAX_PRED_SLOTS
        pred_q_pred = int(np.argmax(query_pred))
        pred_q_pred_name = PREDICATES[pred_q_pred] if pred_q_pred < N_PRED else (
            f"neg_{PREDICATES[pred_q_pred - MAX_PRED_SLOTS]}" if pred_q_pred >= MAX_PRED_SLOTS and pred_q_pred - MAX_PRED_SLOTS < N_PRED else f"slot_{pred_q_pred}")
        q_pred_gt_name = problem.query.relation if not problem.query.negated else f"neg_{problem.query.relation}"
        md_lines.append(f"\n**Predicted query predicate:** slot {pred_q_pred} ({pred_q_pred_name})")
        md_lines.append(f"**Ground-truth query predicate:** slot {q_pred_gt} ({q_pred_gt_name})\n")

    # Soft BCP Engine output
    md_lines.append("## 9. SoftBCPEngine Output\n")
    md_lines.append("The differentiable BCP engine runs 10 steps of soft forward chaining")
    md_lines.append("and produces two-headed classification logits.\n")
    if soft_known is not None:
        known_probs = F.softmax(soft_known, dim=-1)
        md_lines.append(f"**Known/Unknown logits:** [{soft_known[0]:.4f}, {soft_known[1]:.4f}]")
        md_lines.append(f"**Known/Unknown probs:** [Known={known_probs[0]:.4f}, Unknown={known_probs[1]:.4f}]\n")
    if soft_polarity is not None:
        pol_probs = F.softmax(soft_polarity, dim=-1)
        md_lines.append(f"**Polarity logits:** [{soft_polarity[0]:.4f}, {soft_polarity[1]:.4f}]")
        md_lines.append(f"**Polarity probs:** [True={pol_probs[0]:.4f}, False={pol_probs[1]:.4f}]\n")
    if soft_answer is not None:
        soft_probs = torch.exp(soft_answer)
        md_lines.append(f"**Combined answer log-probs:** [True={soft_answer[0]:.4f}, False={soft_answer[1]:.4f}, Unknown={soft_answer[2]:.4f}]")
        md_lines.append(f"**Combined answer probs:** [True={soft_probs[0]:.4f}, False={soft_probs[1]:.4f}, Unknown={soft_probs[2]:.4f}]")
        soft_pred = LABELS[soft_answer.argmax().item()]
        md_lines.append(f"**SoftBCP prediction:** {soft_pred}\n")

    # Hard Matrix Engine answer
    md_lines.append("## 10. HardMatrixEngine Answer\n")
    md_lines.append("The hard engine discretizes FactClassifier outputs and runs exact fixpoint propagation.\n")
    md_lines.append(f"**Hard engine answer:** {hard_answer} (index {hard_answer_idx})\n")

    # Final GPT-2 prediction
    md_lines.append("## 11. Final Logit-Boosted GPT-2 Prediction\n")
    md_lines.append("The SoftBCP answer probabilities are multiplied by a learned boost scalar")
    md_lines.append(f"(={ep_layer.logit_boost.item():.1f}) and added to GPT-2's logits at the prediction position.\n")
    md_lines.append("| Label | Token ID | Raw Logit | Probability |")
    md_lines.append("|-------|----------|-----------|-------------|")
    for i, label in enumerate(LABELS):
        tid = label_token_ids[label]
        md_lines.append(f"| {label} | {tid} | {answer_logits[i].item():.4f} | {answer_probs[i].item():.4f} |")
    md_lines.append(f"\n**Final prediction:** {gpt2_prediction}")
    md_lines.append(f"**Gold answer:** {record['answer']}")
    correct = gpt2_prediction == record["answer"]
    md_lines.append(f"**Correct:** {'Yes' if correct else 'No'}\n")

    # Summary
    md_lines.append("## 12. Pipeline Summary\n")
    md_lines.append("```")
    md_lines.append("ProofWriter Record")
    md_lines.append("       |")
    md_lines.append("       v")
    md_lines.append("  NLIDataEncoder.build_sample() --> tokenized sequence")
    md_lines.append("       |")
    md_lines.append("       v")
    md_lines.append("  GPT-2 Layers 0-3 --> hidden states")
    md_lines.append("       |")
    md_lines.append("       v")
    md_lines.append("  [Layer 4] FactClassifier.extract()")
    md_lines.append("    - Reads hidden states at entity positions")
    md_lines.append("    - Self-attention context layers produce truth table")
    md_lines.append("    - Predicts query entity & predicate distributions")
    md_lines.append("    - Outputs rule matrices W_rule, W_cons, thresholds")
    md_lines.append("       |")
    md_lines.append("       v")
    md_lines.append("  GPT-2 Layers 5-9 --> deeper hidden states")
    md_lines.append("       |")
    md_lines.append("       v")
    md_lines.append("  [Layer 10] SoftBCPEngine + HardMatrixEngine")
    md_lines.append("    - Soft: 10 steps of differentiable forward chaining")
    md_lines.append("    - Hard: discrete fixpoint on binarized inputs")
    md_lines.append("    - Two-headed readout: Known/Unknown + True/False")
    md_lines.append("       |")
    md_lines.append("       v")
    md_lines.append("  GPT-2 Layers 11-12 + lm_head --> base logits")
    md_lines.append("       |")
    md_lines.append("       v")
    md_lines.append("  Logit Boost: base_logits + boost * softmax(answer_logits)")
    md_lines.append("       |")
    md_lines.append("       v")
    md_lines.append("  Final Prediction: argmax over {True, False, Unknown} tokens")
    md_lines.append("```\n")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"Wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()

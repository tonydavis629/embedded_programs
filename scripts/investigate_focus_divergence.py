"""Diagnose focus_loss divergence and zero train_exact in GPT2 addition model.

Investigates whether the soft digit-probability clustering in
_extract_operand_context_from_expression_detector is the root cause by
comparing detector-derived positions to GT positions, showing cluster
quality, program cascade effects, and per-position focus_loss breakdown.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import random

import torch
import torch.nn.functional as F
from transformers import GPT2Tokenizer

from embedded_programs.compiled_models.addition.addition_encoder_decoder import (
    ROLE_DIGIT,
    ROLE_NONE,
    NUM_ROLES,
    Spirit20Encoder,
)
from embedded_programs.constants import MODELS_ROOT, TRAIN_TEMPLATES, SEQ_LEN
from embedded_programs.data.addition import AdditionEncoder
from embedded_programs.data.batches import collate_examples, move_batch
from embedded_programs.models.addition.gpt2_addition_model import (
    GPT2AdditionHybrid,
    focus_loss,
)


def build_examples(tokenizer, n=5, seed=42):
    """Build n arithmetic examples from TRAIN_TEMPLATES."""
    enc = AdditionEncoder(tokenizer)
    rng = random.Random(seed)
    examples = []
    for _ in range(n):
        examples.append(enc.build_sample(rng, TRAIN_TEMPLATES, width=10, training=True))
    return examples


def old_hard_argmax_grouping(role_logits: torch.Tensor, operand_width: int = 10):
    """Simulate old-style hard-argmax grouping for comparison."""
    pred_roles = role_logits.argmax(-1)  # (T,)
    digit_positions = (pred_roles == ROLE_DIGIT).nonzero(as_tuple=True)[0].tolist()

    # Group by proximity (gap > 2 = new group)
    clusters = []
    current = []
    for pos in digit_positions:
        if current and pos - current[-1] > 2:
            clusters.append(current)
            current = []
        current.append(pos)
    if current:
        clusters.append(current)

    # Take two largest, sorted by position
    clusters.sort(key=len, reverse=True)
    operands = clusters[:2]
    operands.sort(key=lambda g: g[0])
    return clusters, operands


def investigate_detector_output(encoder: Spirit20Encoder, hidden_states: torch.Tensor,
                                batch: dict, bi: int, tokenizer):
    """Section 1+2: Detector output quality and soft clustering behavior."""
    device = hidden_states.device
    T = hidden_states.size(1)

    # Run expression detector
    role_logits, place_logits, op_logits = encoder.expression_detector(hidden_states[bi:bi+1])
    role_logits_sq = role_logits.squeeze(0)  # (T, NUM_ROLES)

    # Hard argmax roles
    pred_roles = role_logits_sq.argmax(-1)  # (T,)
    role_names = {0: "NONE", 1: "DIGIT", 2: "OP"}

    # GT digit positions
    gt_a_pos = set()
    gt_b_pos = set()
    for j in range(batch["operand_a_positions"].size(1)):
        p = int(batch["operand_a_positions"][bi, j].item())
        if p >= 0:
            gt_a_pos.add(p)
    for j in range(batch["operand_b_positions"].size(1)):
        p = int(batch["operand_b_positions"][bi, j].item())
        if p >= 0:
            gt_b_pos.add(p)
    gt_all_digit = gt_a_pos | gt_b_pos

    # Show predicted roles at interesting positions
    print(f"\n  --- Detector Output ---")
    digit_probs = F.softmax(role_logits_sq.float(), dim=-1)[:, ROLE_DIGIT]  # (T,)

    # Decode tokens for context
    input_ids = batch["input_ids"][bi].tolist()
    tokens = [tokenizer.decode([tid]) for tid in input_ids]

    # Show per-token info around digit regions
    interesting = set()
    for p in gt_all_digit:
        for offset in range(-2, 3):
            if 0 <= p + offset < T:
                interesting.add(p + offset)

    print(f"  GT operand_a positions: {sorted(gt_a_pos)}")
    print(f"  GT operand_b positions: {sorted(gt_b_pos)}")

    print(f"\n  Token-level roles around digit regions:")
    for pos in sorted(interesting):
        role = role_names.get(int(pred_roles[pos].item()), "?")
        dp = digit_probs[pos].item()
        is_gt = "GT_DIGIT" if pos in gt_all_digit else ""
        tok = repr(tokens[pos]) if pos < len(tokens) else "?"
        print(f"    pos={pos:3d} tok={tok:8s} role={role:5s} digit_prob={dp:.4f} {is_gt}")

    # Section 2: Soft clustering
    print(f"\n  --- Soft Clustering (current method) ---")
    sorted_indices = digit_probs.argsort(descending=True)
    top_k = min(30, digit_probs.size(0))
    top_positions = sorted(sorted_indices[:top_k].tolist())
    top_probs = [(pos, digit_probs[pos].item()) for pos in top_positions]

    print(f"  Top-{top_k} by digit_prob:")
    for pos, prob in top_probs:
        is_gt = "*" if pos in gt_all_digit else " "
        tok = repr(tokens[pos]) if pos < len(tokens) else "?"
        print(f"    {is_gt} pos={pos:3d} prob={prob:.4f} tok={tok}")

    # Run the actual soft clustering
    det_ctx = encoder._extract_operand_context_from_expression_detector(role_logits_sq)
    det_a_pos = set(p for p in det_ctx["operand_a_positions"].tolist() if p >= 0)
    det_b_pos = set(p for p in det_ctx["operand_b_positions"].tolist() if p >= 0)

    # Also show the clusters formed
    clusters = []
    current = []
    for pos in top_positions:
        if current and pos - current[-1] > 2:
            clusters.append(current)
            current = []
        current.append(pos)
    if current:
        clusters.append(current)

    print(f"\n  Clusters formed (gap>2): {len(clusters)} clusters")
    for i, cl in enumerate(clusters):
        gt_count = sum(1 for p in cl if p in gt_all_digit)
        print(f"    cluster {i}: size={len(cl)} positions={cl} gt_digits={gt_count}/{len(cl)}")

    # Compare
    print(f"\n  Extracted operand_a: {sorted(det_a_pos)}  (GT: {sorted(gt_a_pos)})")
    print(f"  Extracted operand_b: {sorted(det_b_pos)}  (GT: {sorted(gt_b_pos)})")
    a_match = len(det_a_pos & gt_a_pos)
    b_match = len(det_b_pos & gt_b_pos)
    print(f"  operand_a match: {a_match}/{len(gt_a_pos)}  operand_b match: {b_match}/{len(gt_b_pos)}")

    # Section 2b: Old hard-argmax comparison
    print(f"\n  --- Hard Argmax Comparison ---")
    all_clusters, hard_operands = old_hard_argmax_grouping(role_logits_sq)
    print(f"  Hard argmax DIGIT count: {int((pred_roles == ROLE_DIGIT).sum().item())}")
    print(f"  Hard argmax clusters: {len(all_clusters)}")
    for i, cl in enumerate(all_clusters[:4]):
        gt_count = sum(1 for p in cl if p in gt_all_digit)
        print(f"    cluster {i}: size={len(cl)} positions={cl[:15]}{'...' if len(cl) > 15 else ''} gt={gt_count}/{len(cl)}")

    return det_ctx


def investigate_program_cascade(encoder: Spirit20Encoder, hidden_states: torch.Tensor,
                                batch: dict, bi: int, det_ctx: dict):
    """Section 3: Show what operand digits the program reads with detector vs GT positions."""
    device = hidden_states.device
    a_val = int(batch["a"][bi].item())
    b_val = int(batch["b"][bi].item())
    width = int(batch["width"][bi].item())
    expected_sum = a_val + b_val
    expected_digits = [int(c) for c in f"{expected_sum:0{width+1}d}"]

    print(f"\n  --- Program Cascade ---")
    print(f"  Problem: {a_val} + {b_val} = {expected_sum}")

    pred_pos = batch["prediction_positions"][bi]

    # GT run
    gt_logits_map, gt_pos_digits, gt_out_digits, gt_conf = encoder._run_program_for_sample(
        hidden_states[bi].float(),
        batch["operand_a_positions"][bi],
        batch["operand_b_positions"][bi],
        batch["operand_a_abacus"][bi],
        batch["operand_b_abacus"][bi],
        pred_pos,
    )

    # Detector run
    det_logits_map, det_pos_digits, det_out_digits, det_conf = encoder._run_program_for_sample(
        hidden_states[bi].float(),
        det_ctx["operand_a_positions"],
        det_ctx["operand_b_positions"],
        det_ctx["operand_a_abacus"],
        det_ctx["operand_b_abacus"],
        pred_pos,
    )

    print(f"  GT positions -> program output (MSB):  {gt_out_digits[:width+1]}")
    print(f"  Det positions -> program output (MSB): {det_out_digits[:width+1]}")
    print(f"  Expected result digits (MSB):          {expected_digits}")
    print(f"  GT prog_correct:  {gt_out_digits[:len(expected_digits)] == expected_digits}")
    print(f"  Det prog_correct: {det_out_digits[:len(expected_digits)] == expected_digits}")
    print(f"  GT min_conf: {gt_conf:.4f}  Det min_conf: {det_conf:.4f}")

    # Show what digits were read
    a_digits_gt = [int(c) for c in f"{a_val:0{width}d}"]
    b_digits_gt = [int(c) for c in f"{b_val:0{width}d}"]

    print(f"\n  Digit reads (GT positions):")
    for label, pos_key, ab_key, true_digits in [
        ("a", "operand_a_positions", "operand_a_abacus", a_digits_gt),
        ("b", "operand_b_positions", "operand_b_abacus", b_digits_gt),
    ]:
        read = []
        positions = batch[pos_key][bi]
        abacus = batch[ab_key][bi]
        for j, (pos_t, ab_t) in enumerate(zip(positions, abacus)):
            p = int(pos_t.item())
            ab = int(ab_t.item())
            if p >= 0:
                key = p * 1000 + ab
                if key in gt_logits_map:
                    read.append(int(gt_logits_map[key].argmax().item()))
                else:
                    read.append(-1)
        print(f"    {label}: read={read} true={true_digits} match={read == true_digits}")

    print(f"\n  Digit reads (detector positions):")
    for label, prefix in [("a", "operand_a"), ("b", "operand_b")]:
        positions = det_ctx[f"{prefix}_positions"]
        abacus = det_ctx[f"{prefix}_abacus"]
        read = []
        for j in range(positions.size(0)):
            p = int(positions[j].item())
            ab = int(abacus[j].item())
            if p >= 0:
                key = p * 1000 + ab
                if key in det_logits_map:
                    read.append(int(det_logits_map[key].argmax().item()))
                else:
                    read.append(-1)
            else:
                read.append(-1)
        print(f"    {label}: positions={positions.tolist()} read={read}")


def investigate_focus_loss(model: GPT2AdditionHybrid, batch: dict, tokenizer):
    """Section 4: Per-position focus_loss decomposition."""
    print(f"\n  --- Focus Loss Decomposition ---")
    logits = model._last_logits  # (B, T, V)
    if logits is None:
        print("  No logits available")
        return

    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = batch["labels"][:, 1:].contiguous()
    target_mask = batch["program_mask"][:, :-1].bool() & (shift_labels != -100)

    for bi in range(min(batch["input_ids"].size(0), 3)):
        mask_bi = target_mask[bi]
        if not mask_bi.any():
            continue
        positions = mask_bi.nonzero(as_tuple=True)[0].tolist()
        print(f"\n  Example {bi}: {int(batch['a'][bi].item())} + {int(batch['b'][bi].item())} = {int(batch['result'][bi].item())}")
        total_ce = 0.0
        for pos in positions:
            logit = shift_logits[bi, pos]
            label = shift_labels[bi, pos].item()
            ce = F.cross_entropy(logit.unsqueeze(0), torch.tensor([label], device=logit.device)).item()
            pred_token = int(logit.argmax().item())
            pred_str = repr(tokenizer.decode([pred_token]))
            label_str = repr(tokenizer.decode([label]))
            total_ce += ce
            print(f"    pos={pos+1:3d} pred={pred_str:8s} expected={label_str:8s} CE={ce:.4f}")
        print(f"    mean CE = {total_ce / len(positions):.4f}")

    overall = focus_loss(logits, batch)
    print(f"\n  Overall focus_loss: {overall.item():.4f}")


def investigate_loss_function(encoder: Spirit20Encoder, batch: dict):
    """Section 5: Verify expression_detector_loss computation."""
    print(f"\n{'='*70}")
    print("LOSS FUNCTION CHECK")
    print(f"{'='*70}")

    if encoder.state.early_hidden_states is None:
        print("  No early_hidden_states cached. Running detector loss requires a forward pass first.")
        return

    hidden = encoder.state.early_hidden_states
    role_logits, place_logits, op_logits = encoder.expression_detector(hidden)
    B, T, _ = role_logits.shape

    # Build GT role targets
    role_targets = torch.zeros(B, T, dtype=torch.long, device=hidden.device)
    for positions in [batch.get("operand_a_positions"), batch.get("operand_b_positions")]:
        if positions is not None:
            for bi in range(B):
                for j in range(positions.size(1)):
                    p = int(positions[bi, j].item())
                    if 0 <= p < T:
                        role_targets[bi, p] = ROLE_DIGIT

    # Count class distribution
    n_digit = (role_targets == ROLE_DIGIT).sum().item()
    n_none = (role_targets == ROLE_NONE).sum().item()
    total = B * T
    print(f"  Role target distribution: DIGIT={n_digit} ({100*n_digit/total:.1f}%) NONE={n_none} ({100*n_none/total:.1f}%)")

    # Check what the per-class loss looks like
    a_vals = batch.get("a")
    is_arith = a_vals >= 0 if a_vals is not None else torch.ones(B, dtype=torch.bool)
    arith_mask = is_arith.unsqueeze(1).expand(B, T)

    flat_logits = role_logits[arith_mask].view(-1, role_logits.size(-1))
    flat_targets = role_targets[arith_mask].view(-1)
    digit_mask = flat_targets == ROLE_DIGIT
    none_mask = flat_targets == ROLE_NONE

    if digit_mask.any():
        digit_ce = F.cross_entropy(flat_logits[digit_mask], flat_targets[digit_mask]).item()
        print(f"  DIGIT class CE: {digit_ce:.4f} (over {digit_mask.sum().item()} tokens)")
    if none_mask.any():
        none_ce = F.cross_entropy(flat_logits[none_mask], flat_targets[none_mask]).item()
        print(f"  NONE class CE: {none_ce:.4f} (over {none_mask.sum().item()} tokens)")

    # Predictions quality
    pred_roles = role_logits.argmax(-1)
    pred_digit = (pred_roles == ROLE_DIGIT)
    gt_digit = (role_targets == ROLE_DIGIT)
    tp = (pred_digit & gt_digit).sum().item()
    fp = (pred_digit & ~gt_digit).sum().item()
    fn = (~pred_digit & gt_digit).sum().item()
    print(f"  Detector TP={tp} FP={fp} FN={fn}")
    print(f"  Precision={tp/max(tp+fp,1):.3f} Recall={tp/max(tp+fn,1):.3f}")

    # Full loss
    det_loss = encoder.expression_detector_loss(batch)
    rp_loss = encoder.result_predictor_loss(batch)
    enc_loss = encoder.encoder_supervision_loss(batch)
    print(f"\n  expression_detector_loss: {det_loss.item():.4f}")
    print(f"  result_predictor_loss:    {rp_loss.item():.4f}")
    print(f"  encoder_supervision_loss: {enc_loss.item():.4f}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    # Try to load the latest checkpoint
    model_dir = MODELS_ROOT / "gpt2_addition"
    baseline_path = model_dir / "phase1_baseline.pt"
    final_path = model_dir / "phase2_final.pt"
    best_path = model_dir / "phase2_best.pt"

    print(f"Available checkpoints:")
    for p in [baseline_path, best_path, final_path]:
        print(f"  {p}: {'EXISTS' if p.exists() else 'missing'}")

    # Build model
    model = GPT2AdditionHybrid(early_layer=4, late_layer=10).to(device)

    if best_path.exists():
        print(f"\nLoading phase2_best checkpoint: {best_path}")
        model.load_checkpoint(best_path)
    elif final_path.exists():
        print(f"\nLoading phase2_final checkpoint: {final_path}")
        model.load_checkpoint(final_path)
    elif baseline_path.exists():
        print(f"\nLoading phase1_baseline (fresh encoder/decoder): {baseline_path}")
        model.load_baseline_checkpoint(baseline_path)
    else:
        print(f"\nNo checkpoint found, using fresh GPT-2 weights")

    digit_token_ids = [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
    model.set_digit_token_ids(digit_token_ids)
    model.eval()

    # Build 5 train-template examples
    examples = build_examples(tokenizer, n=5, seed=42)
    batch = collate_examples(examples)
    batch = move_batch(batch, device)

    print(f"\n{'='*70}")
    print("RUNNING FORWARD PASS (GT positions, detector_prob=0)")
    print(f"{'='*70}")

    # Force GT positions (detector_prob=0) - must use train mode for this to take effect
    # because in eval mode, use_detector is always True
    model.train()
    model.encoder.set_detector_prob(0.0)
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            outputs = model(batch)

    foc = focus_loss(outputs.logits, batch)
    print(f"focus_loss (GT positions): {foc.item():.4f}")
    print(f"lm_loss: {outputs.loss.item():.4f}")
    model.eval()

    # Now investigate each example
    hidden = model.encoder.state.early_hidden_states
    if hidden is None:
        print("ERROR: No early_hidden_states cached. Cannot investigate detector.")
        return

    print(f"\n{'='*70}")
    print("PER-EXAMPLE DETECTOR DIAGNOSTICS")
    print(f"{'='*70}")

    for bi in range(min(5, batch["input_ids"].size(0))):
        a_val = int(batch["a"][bi].item())
        b_val = int(batch["b"][bi].item())
        result = int(batch["result"][bi].item())
        print(f"\n{'='*70}")
        print(f"Example {bi}: {a_val} + {b_val} = {result}")
        print(f"{'='*70}")

        det_ctx = investigate_detector_output(model.encoder, hidden, batch, bi, tokenizer)
        investigate_program_cascade(model.encoder, hidden, batch, bi, det_ctx)

    # Focus loss decomposition (uses model._last_logits from the forward pass)
    print(f"\n{'='*70}")
    print("FOCUS LOSS DECOMPOSITION")
    print(f"{'='*70}")
    investigate_focus_loss(model, batch, tokenizer)

    # Loss function check
    investigate_loss_function(model.encoder, batch)

    # Also run with detector_prob=1.0 in train mode to see the damage
    print(f"\n{'='*70}")
    print("FORWARD PASS WITH detector_prob=1.0 (detector positions, train mode)")
    print(f"{'='*70}")
    model.train()
    model.encoder.set_detector_prob(1.0)
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
            outputs_det = model(batch)
    foc_det = focus_loss(outputs_det.logits, batch)
    print(f"focus_loss (detector positions): {foc_det.item():.4f}")
    print(f"lm_loss (detector): {outputs_det.loss.item():.4f}")
    print(f"\nDelta: focus_loss increased by {foc_det.item() - foc.item():.4f}")

    # Show program correctness comparison
    from embedded_programs.models.addition.gpt2_addition_model import diagnostic_probe
    probe_gt = diagnostic_probe(model, batch)
    print(f"\nWith detector positions: prog_correct={probe_gt.get('prog_correct', 'N/A')}")
    model.eval()


if __name__ == "__main__":
    main()

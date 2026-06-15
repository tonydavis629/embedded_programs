"""Diagnose sci-format physics performance: mantissa vs exponent accuracy breakdown."""

import random
from collections import defaultdict
from pathlib import Path

import torch

from embedded_programs.compiled_models.physics.physics import (
    EQ_NAMES,
    SCI_EQ_TYPES,
)
from embedded_programs.constants import DTYPE
from embedded_programs.data.physics import (
    PhysicsDataEncoder,
    _build_sci_generation_batch,
    _parse_sci_from_text,
)
from embedded_programs.models.physics.physics_model_qwen import (
    ENCODER_LAYER,
    DECODER_LAYER,
    PhysicsSciHybridQwenLM,
)
from embedded_programs.runtime import load_qwen_tokenizer


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


@torch.no_grad()
def diagnose_equation(
    model: PhysicsSciHybridQwenLM,
    tokenizer,
    device: torch.device,
    encoder_data: PhysicsDataEncoder,
    eq_type: int,
    num_examples: int = 256,
    seed: int = 42,
) -> dict:
    """Run detailed diagnosis for a single equation type."""
    model.eval()
    rng = random.Random(seed)

    results = {
        "mantissa_correct": 0,
        "exponent_correct": 0,
        "joint_correct": 0,
        "total": 0,
        "by_product_digits": defaultdict(lambda: {"correct": 0, "total": 0}),
        "cross_tab": {"mm_ee": 0, "mm_eX": 0, "mX_ee": 0, "mX_eX": 0},
        "rel_errors": [],
    }

    BATCH_SIZE = 32
    pending = []

    for _ in range(num_examples):
        pending.append(
            encoder_data.build_sample_sci(rng, eq_type=eq_type, training=False)
        )
        if len(pending) == BATCH_SIZE:
            _process_batch(model, tokenizer, device, pending, results)
            pending = []
    if pending:
        _process_batch(model, tokenizer, device, pending, results)

    return results


def _process_batch(model, tokenizer, device, pending, results):
    max_result_tokens = max(e["num_result_tokens"] for e in pending)
    per_sample_tokens = [e["num_result_tokens"] for e in pending]
    first_result_positions = [
        next(p for p in e["result_positions"] if p >= 0) for e in pending
    ]
    sequences = [e["input_ids"][:frp] for e, frp in zip(pending, first_result_positions)]
    generated = [[] for _ in pending]

    for step in range(max_result_tokens):
        batch = _build_sci_generation_batch(tokenizer, pending, sequences)
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            logits = model(batch).logits.detach().float().cpu()
        lengths = batch["attention_mask"].sum(dim=1).cpu().tolist()
        for ri, cl in enumerate(lengths):
            if step < per_sample_tokens[ri]:
                nt = int(torch.argmax(logits[ri, cl - 1]).item())
                sequences[ri].append(nt)
                generated[ri].append(nt)

    for ri, ex in enumerate(pending):
        pred_text = tokenizer.decode(generated[ri])
        pred_m, pred_e = _parse_sci_from_text(pred_text)

        expected_m = ex.get("output_mantissa", -1)
        expected_e = ex.get("output_exponent", 0)

        m_ok = pred_m == expected_m
        e_ok = pred_e == expected_e

        results["total"] += 1
        if m_ok:
            results["mantissa_correct"] += 1
        if e_ok:
            results["exponent_correct"] += 1
        if m_ok and e_ok:
            results["joint_correct"] += 1

        # Cross-tab
        if m_ok and e_ok:
            results["cross_tab"]["mm_ee"] += 1
        elif m_ok and not e_ok:
            results["cross_tab"]["mm_eX"] += 1
        elif not m_ok and e_ok:
            results["cross_tab"]["mX_ee"] += 1
        else:
            results["cross_tab"]["mX_eX"] += 1

        # By product digit count
        n_digits = len(str(expected_m))
        bucket = results["by_product_digits"][n_digits]
        bucket["total"] += 1
        if m_ok and e_ok:
            bucket["correct"] += 1

        # Relative error for wrong mantissa
        if not m_ok and expected_m > 0:
            rel_err = abs(pred_m - expected_m) / expected_m
            results["rel_errors"].append(rel_err)


def main():
    checkpoint = Path("/home/data/models/embedded_programs/qwen_physics_sci/phase3_final.pt")
    if not checkpoint.exists():
        print(f"Checkpoint not found: {checkpoint}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_qwen_tokenizer()
    encoder_data = PhysicsDataEncoder(tokenizer)

    print("Loading model...")
    model = PhysicsSciHybridQwenLM(encoder_layer=ENCODER_LAYER, decoder_layer=DECODER_LAYER)
    model.load_checkpoint(checkpoint)
    model.to(device)
    model.eval()
    print(f"Model loaded from {checkpoint}\n")

    num_examples = 256

    print("=" * 90)
    print(f"{'Equation':<16} {'Joint':>7} {'Mant':>7} {'Exp':>7}  {'mm+ee':>6} {'mm+eX':>6} {'mX+ee':>6} {'mX+eX':>6}")
    print("-" * 90)

    all_results = {}
    for eq_type in SCI_EQ_TYPES:
        name = EQ_NAMES.get(eq_type, f"eq{eq_type}")
        r = diagnose_equation(model, tokenizer, device, encoder_data, eq_type, num_examples)
        all_results[eq_type] = r

        t = r["total"]
        joint = r["joint_correct"] / t
        mant = r["mantissa_correct"] / t
        exp = r["exponent_correct"] / t
        ct = r["cross_tab"]

        print(f"{name:<16} {joint:>6.1%} {mant:>6.1%} {exp:>6.1%}  "
              f"{ct['mm_ee']:>6} {ct['mm_eX']:>6} {ct['mX_ee']:>6} {ct['mX_eX']:>6}")

    # Digit breakdown
    print("\n" + "=" * 70)
    print("Accuracy by output mantissa digit count:")
    print(f"{'Digits':<8} {'Correct':>8} {'Total':>8} {'Accuracy':>10}")
    print("-" * 40)

    merged_digits = defaultdict(lambda: {"correct": 0, "total": 0})
    for r in all_results.values():
        for nd, bucket in r["by_product_digits"].items():
            merged_digits[nd]["correct"] += bucket["correct"]
            merged_digits[nd]["total"] += bucket["total"]

    for nd in sorted(merged_digits.keys()):
        b = merged_digits[nd]
        acc = b["correct"] / max(b["total"], 1)
        print(f"{nd:<8} {b['correct']:>8} {b['total']:>8} {acc:>9.1%}")

    # Relative error summary
    all_rel = []
    for r in all_results.values():
        all_rel.extend(r["rel_errors"])
    if all_rel:
        import numpy as np
        arr = np.array(all_rel)
        print(f"\nMantissa relative error (wrong predictions only):")
        print(f"  median={np.median(arr):.3f}  mean={np.mean(arr):.3f}  "
              f"p90={np.percentile(arr, 90):.3f}  max={arr.max():.3f}  n={len(arr)}")


if __name__ == "__main__":
    main()

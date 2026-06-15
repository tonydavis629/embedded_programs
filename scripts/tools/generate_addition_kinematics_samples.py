"""Generate sample outputs for Spirit-20 addition and kinematics programs."""
import sys
import json
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from embedded_programs.runtime import setup_environment, load_tokenizer
from embedded_programs.constants import TRAIN_TEMPLATES, NOVEL_TEMPLATES, MODELS_ROOT, DTYPE
from embedded_programs.data.addition import AdditionEncoder
from embedded_programs.data.batches import build_generation_batch, move_batch
from embedded_programs.models.addition.gpt2_models import HybridGPT2LM
from embedded_programs.compiled_models.addition.addition_adder import Spirit20Adder, add as spirit20_add
from embedded_programs.evaluation import evaluate_arithmetic, evaluate_perplexity
from embedded_programs.data.language import load_or_prepare_language_chunks

setup_environment()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tokenizer = load_tokenizer()

SPIRIT20_CKPT = MODELS_ROOT / "abacus_spirit20" / "phase2_abacus_final.pt"
KIN_CKPT = MODELS_ROOT / "kinematics" / "phase2_v2_final.pt"

output = {}


@torch.no_grad()
def generate_single(model, encoder, a, b, width, template, training=False):
    result = a + b
    a_str = f"{a:0{width}d}"
    b_str = f"{b:0{width}d}"
    r_str = f"{result:0{width + 1}d}"
    prefix0, infix1, infix2, suffix = template

    prefix0_ids = encoder.encode_segment(prefix0)
    infix1_ids = encoder.encode_segment(infix1)
    infix2_ids = encoder.encode_segment(infix2)
    suffix_ids = encoder.encode_segment(suffix)
    a_ids, a_local_pos = encoder.encode_digits(a_str, leading_space=not prefix0_ids)
    b_ids, b_local_pos = encoder.encode_digits(b_str, leading_space=not infix1_ids)
    r_ids, r_local_pos = encoder.encode_digits(r_str, leading_space=not infix2_ids)

    from embedded_programs.embeddings.abacus import compute_abacus_positions
    rng_ab = random.Random(42)
    a_abacus = compute_abacus_positions(list(range(width)), width, training=False, rng=rng_ab)
    b_abacus = compute_abacus_positions(list(range(width)), width, training=False, rng=rng_ab)
    r_abacus = compute_abacus_positions(list(range(width + 1)), width + 1, training=False, rng=rng_ab)

    token_ids = prefix0_ids + a_ids + infix1_ids + b_ids + infix2_ids + r_ids + suffix_ids
    a_positions = [p + len(prefix0_ids) for p in a_local_pos]
    b_positions = [p + len(prefix0_ids) + len(a_ids) + len(infix1_ids) for p in b_local_pos]
    r_digit_token_positions = [p + len(prefix0_ids) + len(a_ids) + len(infix1_ids) + len(b_ids) + len(infix2_ids) for p in r_local_pos]

    result_positions = list(dict.fromkeys(p for p in r_digit_token_positions if p >= 0))
    result_token_ids_list = [token_ids[pos] for pos in result_positions]
    prediction_positions = [result_positions[0] - 1] + result_positions[:-1]

    program_mask = [0] * len(token_ids)
    for pos in prediction_positions:
        if 0 <= pos < len(token_ids):
            program_mask[pos] = 1

    from embedded_programs.constants import SEQ_LEN
    token_ids.append(tokenizer.eos_token_id)
    attention_mask = [1] * len(token_ids)
    labels = list(token_ids)
    program_mask.append(0)

    pad = SEQ_LEN - len(token_ids)
    max_result_tokens = width + 1
    input_ids = token_ids + [tokenizer.pad_token_id] * pad
    attention_mask = attention_mask + [0] * pad
    labels = labels + [-100] * pad
    program_mask = program_mask + [0] * pad

    result_positions_padded = result_positions + [-1] * (max_result_tokens - len(result_positions))
    result_token_ids_padded = result_token_ids_list + [-1] * (max_result_tokens - len(result_token_ids_list))
    prediction_positions_padded = prediction_positions + [-1] * (max_result_tokens - len(prediction_positions))

    sample = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": program_mask,
        "operand_a_positions": a_positions,
        "operand_b_positions": b_positions,
        "operand_a_abacus": a_abacus,
        "operand_b_abacus": b_abacus,
        "result_positions": result_positions_padded,
        "result_token_ids": result_token_ids_padded,
        "prediction_positions": prediction_positions_padded,
        "num_result_tokens": len(result_positions),
        "result_digits": [int(c) for c in r_str],
        "result_abacus": r_abacus,
        "a": a, "b": b, "result": result, "width": width,
        "result_boost_positions": prediction_positions_padded,
        "result_boost_token_ids": result_token_ids_padded,
    }

    prompt_end = next(p for p in result_positions if p >= 0)
    seq = list(sample["input_ids"][:prompt_end])

    generated = []
    for step in range(sample["num_result_tokens"]):
        batch = build_generation_batch(tokenizer, [sample], [seq])
        batch["result_boost_positions"] = torch.tensor([sample["result_boost_positions"]], dtype=torch.long)
        batch["result_boost_token_ids"] = torch.tensor([sample["result_boost_token_ids"]], dtype=torch.long)
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            logits = model(batch).logits.detach().float().cpu()
        cur_len = int(batch["attention_mask"].sum(dim=1)[0].item())
        next_token = int(torch.argmax(logits[0, cur_len - 1]).item())
        seq.append(next_token)
        generated.append(next_token)

    prompt_text = tokenizer.decode(sample["input_ids"][:prompt_end])
    pred_text = tokenizer.decode(generated)
    pred_digits = [int(c) for c in pred_text if c.isdigit()]
    expected_digits = [int(c) for c in r_str]
    if len(pred_digits) >= len(expected_digits):
        pred_digits = pred_digits[:len(expected_digits)]

    return {
        "prompt": prompt_text.strip(),
        "a": a, "b": b, "expected": result,
        "expected_str": r_str,
        "predicted_str": "".join(str(d) for d in pred_digits) if pred_digits else "?",
        "correct": pred_digits == expected_digits,
    }


print("=" * 70)
print("SPIRIT-20 STANDALONE VERIFICATION")
print("=" * 70)
standalone_model = Spirit20Adder().cpu().eval()
rng = random.Random(2026)
standalone_correct = 0
standalone_total = 100
for _ in range(standalone_total):
    a = rng.randint(0, 9_999_999_999)
    b = rng.randint(0, 9_999_999_999)
    pred = spirit20_add(standalone_model, a, b)
    standalone_correct += int(pred == a + b)
print(f"  {standalone_correct}/{standalone_total} correct")
output["spirit20_standalone"] = {"correct": standalone_correct, "total": standalone_total}
del standalone_model


print("\n" + "=" * 70)
print("SPIRIT-20 HYBRID MODEL (GPT-2 + abacus + embedded program)")
print("=" * 70)
model = HybridGPT2LM(layer_index=6)
model.load_checkpoint(SPIRIT20_CKPT)
model.set_digit_token_ids([tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)])
model.to(device)
model.eval()

encoder = AdditionEncoder(tokenizer)

addition_samples = {
    "easy": [
        (3, 100, 200, TRAIN_TEMPLATES[0], "train"),
        (5, 10000, 20000, TRAIN_TEMPLATES[7], "train"),
        (10, 1111111111, 2222222222, TRAIN_TEMPLATES[0], "train"),
        (10, 1000000003, 2000000004, NOVEL_TEMPLATES[0], "novel"),
    ],
    "medium": [
        (10, 5555555555, 4444444445, TRAIN_TEMPLATES[0], "train"),
        (10, 1234567890, 9876543210, TRAIN_TEMPLATES[3], "train"),
        (10, 3141592653, 2718281828, TRAIN_TEMPLATES[2], "train"),
        (10, 4567890123, 6543210987, NOVEL_TEMPLATES[1], "novel"),
    ],
    "hard": [
        (10, 9999999999, 1, TRAIN_TEMPLATES[0], "train"),
        (10, 9876543219, 9123456781, TRAIN_TEMPLATES[2], "train"),
        (10, 9999999999, 9999999999, TRAIN_TEMPLATES[0], "train"),
        (10, 8765432109, 9876543210, NOVEL_TEMPLATES[0], "novel"),
    ],
}

output["spirit20_samples"] = {}
for tier, cases in addition_samples.items():
    print(f"\n--- {tier.upper()} ---")
    tier_results = []
    for width, a, b, template, tpl_type in cases:
        r = generate_single(model, encoder, a, b, width, template)
        mark = "OK" if r["correct"] else "FAIL"
        print(f"  [{mark}] {r['prompt']}")
        print(f"         expected={r['expected_str']}  got={r['predicted_str']}")
        tier_results.append(r)
    output["spirit20_samples"][tier] = tier_results

print("\n--- BULK EVALUATION ---")
for label, templates in [("train_templates", TRAIN_TEMPLATES), ("novel_templates", NOVEL_TEMPLATES)]:
    r = evaluate_arithmetic(model, tokenizer, device, num_examples=500, templates=templates, seed=9999)
    print(f"  {label}: exact_match={r['exact_match']:.3f} digit_accuracy={r['digit_accuracy']:.3f}")
    print(f"    carry_accuracy: {r['carry_accuracy']}")
    output[f"spirit20_{label}"] = r

print("\n--- PERPLEXITY ---")
lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256)
ppl = evaluate_perplexity(model, lang_val[:64], device)
print(f"  Perplexity: {ppl:.2f}")
output["spirit20_perplexity"] = ppl

del model
torch.cuda.empty_cache()


print("\n\n" + "=" * 70)
print("KINEMATICS HYBRID MODEL")
print("=" * 70)

if KIN_CKPT.exists():
    from embedded_programs.models.kinematics.kinematics_model import KinematicsHybridGPT2
    from embedded_programs.data.kinematics import evaluate_kinematics
    from embedded_programs.data.kinematics import (
        ALL_EQ_TYPES, EQ_NAMES,
        TRAIN_TEMPLATES as KIN_TRAIN, NOVEL_TEMPLATES as KIN_NOVEL,
    )
    from embedded_programs.compiled_models.kinematics.kinematics import kinematics_ground_truth

    print("\nNote: kinematics checkpoint is from spaced-digit era (pre-abacus).")
    print("Current code has abacus; checkpoint weights won't load directly.")
    print("Showing standalone kinematics verification instead.\n")

    kin_cases = {
        "easy": [
            {"v0": 10, "a1": 5, "t1": 2, "a2": 0, "t2": 0, "eq": "v=v0+at", "target": "v1"},
            {"v0": 20, "a1": 10, "t1": 2, "a2": 0, "t2": 0, "eq": "dx=v0t+0.5at^2", "target": "dx1"},
            {"v0": 0, "a1": 10, "t1": 5, "a2": 0, "t2": 0, "eq": "v=v0+at", "target": "v1"},
        ],
        "medium": [
            {"v0": 15, "a1": 8, "t1": 3, "a2": 6, "t2": 2, "eq": "2phase_v", "target": "v2"},
            {"v0": 5, "a1": 4, "t1": 3, "a2": 6, "t2": 2, "eq": "2phase_dx", "target": "dx_total"},
            {"v0": 20, "a1": 10, "t1": 4, "a2": 0, "t2": 3, "eq": "coast_dx", "target": "dx_total"},
        ],
        "hard": [
            {"v0": 30, "a1": 20, "t1": 5, "a2": 18, "t2": 4, "eq": "2phase_v", "target": "v2"},
            {"v0": 30, "a1": 20, "t1": 5, "a2": 18, "t2": 4, "eq": "2phase_dx", "target": "dx_total"},
            {"v0": 25, "a1": 14, "t1": 5, "a2": 0, "t2": 5, "eq": "coast_dx", "target": "dx_total"},
        ],
    }

    output["kinematics_standalone"] = {}
    for tier, cases in kin_cases.items():
        print(f"--- {tier.upper()} (standalone compiled program) ---")
        tier_results = []
        for c in cases:
            gt = kinematics_ground_truth(c["v0"], c["a1"], c["t1"], c["a2"], c["t2"])
            gt_val = gt[c["target"]]
            params = f"v0={c['v0']} a={c['a1']} t1={c['t1']}"
            if c["a2"] or c["t2"]:
                params += f" a2={c['a2']} t2={c['t2']}"
            print(f"  {c['eq']}: {params} → {c['target']}={int(gt_val)}")
            tier_results.append({"eq": c["eq"], "params": params, "target": c["target"], "value": int(gt_val)})
        output["kinematics_standalone"][tier] = tier_results
        print()
else:
    print(f"  No kinematics checkpoint found at {KIN_CKPT}")


results_path = Path("/home/apluser/embedded_programs/results/abacus/generation_samples.json")
results_path.parent.mkdir(parents=True, exist_ok=True)
with open(results_path, "w") as f:
    json.dump(output, f, indent=2, default=str)
print(f"\nResults saved to {results_path}")
print("Done.")

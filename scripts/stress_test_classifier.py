"""
Stress-test the OperationClassifier on hard OOD word problems.

Designs adversarial/unusual templates that push well beyond the novel set
to find the generalization boundary of the retrained classifier.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from embedded_programs.constants import MODELS_ROOT, DTYPE
from embedded_programs.data.arithmetic import (
    GeneralArithmeticEncoder,
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_DIV,
)
from embedded_programs.data.arithmetic_wp import (
    SYNTH_TRAIN_TEMPLATES,
    SYNTH_NOVEL_TEMPLATES,
    build_synthetic_sample,
    collate_word_arithmetic,
)
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import ROLE_DIGIT
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2
from embedded_programs.models.arithmetic.arithmetic_model import ArithmeticModel
from embedded_programs.runtime import setup_environment, load_tokenizer

OP_NAMES = {OP_ADD: "ADD", OP_SUB: "SUB", OP_MUL: "MUL", OP_DIV: "DIV"}

# ── Hard OOD templates ──────────────────────────────────────────────────
# Designed to probe specific failure modes:
#
# Category 1: Implicit multiplication (no "per", "each", "times", "of")
# Category 2: Multiple entities with embedded digits in text
# Category 3: Domain-specific jargon
# Category 4: Conversational register / informal
# Category 5: Minimal context — very short prompts
# Category 6: Adversarial — operation keywords from wrong class
# Category 7: Hard ADD/SUB/DIV controls
# Category 8: Reversed / unusual sentence structure

HARD_MUL_TEMPLATES = [
    # MUL with "each"/"per" — asks for TOTAL (the MUL/DIV confusion zone)
    (OP_MUL, "A photographer takes ", " shots at each of ", " locations . How many photos total ? ", " ."),
    (OP_MUL, "I planted ", " rows with ", " seeds in each . How many seeds did I plant ? ", " ."),
    (OP_MUL, "A hotel has ", " floors with ", " rooms on each floor . How many rooms total ? ", " ."),
    (OP_MUL, "The pipeline ingests ", " records per batch over ", " batches . How many records total ? ", " ."),
    (OP_MUL, "Each sprint lasts ", " days and involves ", " story points per day . How many points total ? ", " ."),
    # MUL — embedded digits in surrounding text
    (OP_MUL, "A school has 12 classrooms . Each classroom has ", " desks with ", " chairs per desk . How many chairs total ? ", " ."),
    (OP_MUL, "On floor 3 of the building , ", " offices each have ", " computers . How many computers on that floor ? ", " ."),
    (OP_MUL, "In warehouse 7 , ", " pallets hold ", " boxes each . How many boxes stored ? ", " ."),
    # MUL — conversational / informal
    (OP_MUL, "OK so we need ", " of those things and they cost ", " bucks apiece . What is the bill ? ", " ."),
    (OP_MUL, "Hey , if ", " people chip in ", " dollars , how much do we have ? ", " ."),
    # MUL — adversarial (DIV keywords but asking total)
    (OP_MUL, "After dividing into ", " squads of ", " soldiers each , how many soldiers deployed in total ? ", " ."),
    (OP_MUL, "The budget is split among ", " teams at ", " dollars per team . What is the total budget ? ", " ."),
    # MUL — reversed / unusual structure
    (OP_MUL, "How many wheels in total for ", " cars with ", " wheels each ? Answer : ", " ."),
    (OP_MUL, "Product of ", " and ", " is ", " ."),
    (OP_MUL, "", " groups of ", " equals ", " ."),
]

HARD_ADD_TEMPLATES = [
    (OP_ADD, "The vault holds ", " gold bars on the left and ", " on the right . How many gold bars ? ", " ."),
    (OP_ADD, "After gaining ", " followers yesterday and ", " today , what is the new total gained ? ", " ."),
    (OP_ADD, "She had ", " points and earned back ", " bonus points . What is her new score ? ", " ."),
]

HARD_SUB_TEMPLATES = [
    (OP_SUB, "The lake held ", " gallons but ", " gallons evaporated . How much water is left ? ", " ."),
    (OP_SUB, "A town of ", " residents saw ", " move away . How many people live there now ? ", " ."),
    (OP_SUB, "A store stocked ", " jackets and sold ", " . How many jackets remain ? ", " ."),
]

HARD_DIV_TEMPLATES = [
    (OP_DIV, "The factory output of ", " units is loaded onto ", " trucks . How many units per truck ? ", " ."),
    (OP_DIV, "With ", " widgets produced by ", " machines equally , how many did each machine make ? ", " ."),
    (OP_DIV, "A photographer took ", " shots across ", " locations . How many per location ? ", " ."),
]

ALL_HARD_TEMPLATES = (
    HARD_MUL_TEMPLATES + HARD_ADD_TEMPLATES + HARD_SUB_TEMPLATES + HARD_DIV_TEMPLATES
)


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def classify_one(model, tokenizer, sample, device):
    batch = collate_word_arithmetic([sample])
    batch = move_batch(batch, device)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        model(batch)

    cls_hidden = model.state.classifier_hidden_states  # deeper layer
    early_hidden = model.state.early_hidden_states  # early layer for role detection
    if cls_hidden is None:
        cls_hidden = early_hidden  # fallback
    if cls_hidden is None or early_hidden is None:
        return None

    with torch.no_grad():
        role_logits, _, _ = model.encoder.expression_detector(early_hidden)

    pred_roles = role_logits.argmax(-1)
    attn_mask = batch["attention_mask"].bool()
    non_digit_mask = (pred_roles != ROLE_DIGIT) & attn_mask

    with torch.no_grad():
        logits = model.operation_classifier(cls_hidden.float(), non_digit_mask)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().tolist()

    pred_op = int(logits.argmax(-1).item())
    gt_op = sample["synth_op"]
    return {
        "gt_op": gt_op,
        "pred_op": pred_op,
        "correct": pred_op == gt_op,
        "probs": probs,
        "logits": logits.squeeze(0).cpu().tolist(),
    }


def run_multi_seed(model, tokenizer, encoder, template, device, n_seeds=8):
    """Run a template with multiple random seeds to get robust accuracy."""
    results = []
    for seed in range(9999, 9999 + n_seeds):
        sample = build_synthetic_sample(
            encoder, random.Random(seed), templates=[template], training=False,
        )
        r = classify_one(model, tokenizer, sample, device)
        if r:
            results.append(r)
    return results


def main():
    setup_environment()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    encoder = GeneralArithmeticEncoder(tokenizer)

    early_layer = 4
    late_layer = 10
    base_model = ArithmeticHybridGPT2(early_layer=early_layer, late_layer=late_layer)
    checkpoint_path = MODELS_ROOT / "word_arithmetic" / "best.pt"
    print(f"Loading checkpoint: {checkpoint_path}")

    model = ArithmeticModel(base_model, classifier_layer=6).to(device)
    model.load_checkpoint(checkpoint_path)
    model.set_digit_token_ids(
        [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
    )
    model.eval()

    N_SEEDS = 8
    all_failures = []

    # ── Run hard OOD templates ──────────────────────────────────────
    categories = [
        ("HARD MUL — 'each'/'per' asking TOTAL", HARD_MUL_TEMPLATES[:5]),
        ("HARD MUL — Embedded digits in text", HARD_MUL_TEMPLATES[5:8]),
        ("HARD MUL — Conversational / informal", HARD_MUL_TEMPLATES[8:10]),
        ("HARD MUL — Adversarial (DIV keywords, asks total)", HARD_MUL_TEMPLATES[10:12]),
        ("HARD MUL — Reversed / minimal context", HARD_MUL_TEMPLATES[12:15]),
        ("HARD ADD — OOD control", HARD_ADD_TEMPLATES),
        ("HARD SUB — OOD control", HARD_SUB_TEMPLATES),
        ("HARD DIV — OOD control (incl. MUL-like)", HARD_DIV_TEMPLATES),
    ]

    print(f"\nStress-testing classifier on {len(ALL_HARD_TEMPLATES)} hard OOD templates ({N_SEEDS} seeds each)...\n")

    overall_correct = 0
    overall_total = 0

    for cat_name, templates in categories:
        print(f"{'─'*80}")
        print(f"  {cat_name}")
        print(f"{'─'*80}")
        cat_correct = 0
        cat_total = 0

        for t in templates:
            results = run_multi_seed(model, tokenizer, encoder, t, device, N_SEEDS)
            n_correct = sum(r["correct"] for r in results)
            n_total = len(results)
            cat_correct += n_correct
            cat_total += n_total

            # Average probabilities across seeds
            avg_probs = [0.0] * 4
            for r in results:
                for i in range(4):
                    avg_probs[i] += r["probs"][i] / n_total

            gt_name = OP_NAMES[t[0]]
            snippet = f"{t[1]}__{t[2]}__{t[3]}"
            if len(snippet) > 70:
                snippet = snippet[:70] + "..."

            mark = "OK" if n_correct == n_total else f"FAIL ({n_total - n_correct}/{n_total})"
            print(f"  [{gt_name}] {snippet}")
            print(f"    acc={n_correct}/{n_total}  P(ADD)={avg_probs[0]:.1%} P(SUB)={avg_probs[1]:.1%} "
                  f"P(MUL)={avg_probs[2]:.1%} P(DIV)={avg_probs[3]:.1%}  [{mark}]")

            if n_correct < n_total:
                for r in results:
                    if not r["correct"]:
                        all_failures.append({
                            "template": t,
                            "gt": gt_name,
                            "pred": OP_NAMES[r["pred_op"]],
                            "probs": r["probs"],
                        })

        cat_acc = cat_correct / cat_total if cat_total else 0
        print(f"  Category accuracy: {cat_correct}/{cat_total} ({cat_acc:.0%})\n")
        overall_correct += cat_correct
        overall_total += cat_total

    # ── Baseline: novel templates ──────────────────────────────────
    print(f"{'─'*80}")
    print(f"  BASELINE: Original novel templates")
    print(f"{'─'*80}")
    novel_correct = 0
    novel_total = 0
    for t in SYNTH_NOVEL_TEMPLATES:
        results = run_multi_seed(model, tokenizer, encoder, t, device, N_SEEDS)
        n_correct = sum(r["correct"] for r in results)
        n_total = len(results)
        novel_correct += n_correct
        novel_total += n_total
        avg_probs = [0.0] * 4
        for r in results:
            for i in range(4):
                avg_probs[i] += r["probs"][i] / n_total
        gt_name = OP_NAMES[t[0]]
        snippet = f"{t[1]}__{t[2]}"[:60]
        mark = "OK" if n_correct == n_total else f"FAIL ({n_total - n_correct}/{n_total})"
        print(f"  [{gt_name}] {snippet}")
        print(f"    acc={n_correct}/{n_total}  P(ADD)={avg_probs[0]:.1%} P(SUB)={avg_probs[1]:.1%} "
              f"P(MUL)={avg_probs[2]:.1%} P(DIV)={avg_probs[3]:.1%}  [{mark}]")
    print(f"  Novel accuracy: {novel_correct}/{novel_total} ({novel_correct/max(novel_total,1):.0%})\n")

    # ── Summary ────────────────────────────────────────────────────
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"  Hard OOD accuracy: {overall_correct}/{overall_total} ({overall_correct/max(overall_total,1):.0%})")
    print(f"  Novel accuracy:    {novel_correct}/{novel_total} ({novel_correct/max(novel_total,1):.0%})")

    if not all_failures:
        print("\n  No failures found!")
    else:
        print(f"\n  {len(all_failures)} total misclassifications across all seeds:\n")
        seen = set()
        for f in all_failures:
            key = f["template"][1][:40]
            if key not in seen:
                seen.add(key)
                same = [x for x in all_failures if x["template"][1][:40] == key]
                pred_counts = {}
                for x in same:
                    pred_counts[x["pred"]] = pred_counts.get(x["pred"], 0) + 1
                print(f"  [{f['gt']}] \"{f['template'][1]}{f['template'][2]}...\"")
                print(f"    Misclassified as: {pred_counts}")
                avg_p = [sum(x["probs"][i] for x in same)/len(same) for i in range(4)]
                print(f"    Avg probs on failures: ADD={avg_p[0]:.1%} SUB={avg_p[1]:.1%} MUL={avg_p[2]:.1%} DIV={avg_p[3]:.1%}")


if __name__ == "__main__":
    main()

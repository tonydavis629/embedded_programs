"""
Deep probe of OperationClassifier failures on MUL-novel templates.

Analyzes classifier logits, per-token contributions, confusion matrices,
and nearest-neighbor representations to understand why MUL-novel templates
are misclassified while DIV-novel generalizes.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast

from embedded_programs.constants import MODELS_ROOT, DTYPE, GPT2_DIM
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
from embedded_programs.compiled_models.arithmetic.gpt2_expression_detector import (
    ROLE_DIGIT,
)
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2
from embedded_programs.models.arithmetic.arithmetic_model import ArithmeticModel
from embedded_programs.runtime import setup_environment, load_tokenizer

OP_NAMES = {OP_ADD: "ADD", OP_SUB: "SUB", OP_MUL: "MUL", OP_DIV: "DIV"}
OP_FROM_NAME = {v: k for k, v in OP_NAMES.items()}


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def make_sample_fixed_operands(
    encoder: GeneralArithmeticEncoder,
    template: tuple[int, str, str, str, str],
    a: int,
    b: int,
) -> dict:
    """Build a sample with fixed operands for controlled comparison."""
    rng = random.Random(9999)
    sample = build_synthetic_sample(encoder, rng, templates=[template], training=False)
    # The template is fixed (single choice), but operands are random.
    # We need to rebuild with specific operands. The simplest way is to
    # just generate and use as-is — for the confusion matrix we care about
    # the template language, not the specific numbers.
    return sample


def classify_sample(
    model: ArithmeticModel,
    tokenizer: GPT2TokenizerFast,
    sample: dict,
    device: torch.device,
) -> dict:
    """Run sample through classifier and extract detailed diagnostics."""
    batch = collate_word_arithmetic([sample])
    batch = move_batch(batch, device)

    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        model(batch)

    cls_hidden = model.state.classifier_hidden_states  # deeper layer
    early_hidden = model.state.early_hidden_states  # early layer for role detection
    if cls_hidden is None:
        cls_hidden = early_hidden  # fallback
    if cls_hidden is None:
        return {"error": "no hidden states"}
    hidden = cls_hidden  # use for classifier

    # Get role predictions for masking (from early layer)
    with torch.no_grad():
        role_logits, _, _ = model.encoder.expression_detector(early_hidden)

    pred_roles = role_logits.argmax(-1)  # (1, T)
    attn_mask = batch["attention_mask"].bool()  # (1, T)
    non_digit_mask = (pred_roles != ROLE_DIGIT) & attn_mask  # (1, T)

    # Classifier forward — use the module's forward() directly
    classifier = model.operation_classifier
    with torch.no_grad():
        logits = classifier(hidden.float(), non_digit_mask)  # (1, 4)
        probs = F.softmax(logits, dim=-1)  # (1, 4)

    gt_op = sample["synth_op"]
    pred_op = int(logits.argmax(-1).item())

    # Extract attention weights from pool_attn for token-level analysis
    # Re-run the forward internals to capture attention weights
    with torch.no_grad():
        B, T, _ = hidden.shape
        x = classifier.proj(hidden.float())
        positions = torch.arange(T, device=hidden.device)
        x = x + classifier.pos_embed(positions).unsqueeze(0)

        key_padding_mask = ~non_digit_mask

        # Run through all transformer layers
        for layer in classifier.layers:
            attn_out, _ = layer['self_attn'](x, x, x, key_padding_mask=key_padding_mask)
            x = layer['norm1'](x + attn_out)
            x = layer['norm2'](x + layer['ffn'](x))
        context = x

        query = classifier.pool_query.expand(B, -1, -1)
        _, pool_attn_weights = classifier.pool_attn(
            query, context, context,
            key_padding_mask=key_padding_mask,
            average_attn_weights=True,
        )  # pool_attn_weights: (B, 1, T)

    attn_weights = pool_attn_weights.squeeze(0).squeeze(0)  # (T,)
    mask_1d = non_digit_mask.squeeze(0)  # (T,)

    # Decode tokens for display — use attention weights as token importance
    input_ids = batch["input_ids"].squeeze(0).cpu().tolist()
    seq_len = int(attn_mask.sum().item())

    # Compute per-token contribution via attention weight * classifier projection
    # This shows how much each token contributes to the final logits
    W = classifier.classifier.weight.detach().float()  # (4, internal_dim)
    context_squeezed = context.squeeze(0)  # (T, internal_dim)

    token_info = []
    for t in range(seq_len):
        if mask_1d[t]:
            tok_str = tokenizer.decode([input_ids[t]])
            # Contribution = attn_weight[t] * W @ context[t]
            weight = attn_weights[t].item()
            contribs = (weight * (context_squeezed[t] @ W.T)).cpu().tolist()
            token_info.append({
                "pos": t,
                "token": tok_str,
                "contribs": contribs,  # [ADD, SUB, MUL, DIV]
                "attn_weight": weight,
            })

    # Get pooled representation for nearest-neighbor analysis
    pooled, _ = classifier.pool_attn(
        query, context, context, key_padding_mask=key_padding_mask,
    )

    return {
        "gt_op": gt_op,
        "pred_op": pred_op,
        "correct": pred_op == gt_op,
        "logits": logits.squeeze(0).cpu().tolist(),
        "probs": probs.squeeze(0).cpu().tolist(),
        "pooled": pooled.squeeze(0).squeeze(0).cpu(),  # (128,) tensor
        "token_info": token_info,
    }


def get_template_label(template: tuple, idx: int, novel: bool) -> str:
    """Short label for a template."""
    op_name = OP_NAMES[template[0]]
    prefix = "novel" if novel else "train"
    # Use first few words of the template
    snippet = template[1][:30].strip()
    return f"{op_name}-{prefix}[{idx}] \"{snippet}...\""


def print_confusion_matrix(results_by_template: list[dict]) -> None:
    """Print confusion matrix across all templates."""
    print("\n" + "=" * 80)
    print("CONFUSION MATRIX — ALL TEMPLATES")
    print("=" * 80)
    print(f"{'Template':<55} {'GT':>4} {'Pred':>4} {'P(ADD)':>7} {'P(SUB)':>7} {'P(MUL)':>7} {'P(DIV)':>7}")
    print("-" * 100)

    # Group by operation
    for op in [OP_ADD, OP_SUB, OP_MUL, OP_DIV]:
        op_results = [r for r in results_by_template if r["gt_op"] == op]
        for r in op_results:
            mark = "OK" if r["correct"] else "MISS"
            probs = r["probs"]
            label = r["label"]
            print(f"  {label:<53} {OP_NAMES[r['gt_op']]:>4} {OP_NAMES[r['pred_op']]:>4} "
                  f"{probs[0]:>6.1%} {probs[1]:>6.1%} {probs[2]:>6.1%} {probs[3]:>6.1%}  [{mark}]")
        print()


def print_logit_analysis(mul_results: list[dict]) -> None:
    """Compare MUL-train vs MUL-novel classifier outputs."""
    print("\n" + "=" * 80)
    print("LOGIT ANALYSIS — MUL TEMPLATES ONLY")
    print("=" * 80)

    train = [r for r in mul_results if not r["novel"]]
    novel = [r for r in mul_results if r["novel"]]

    for group_name, group in [("MUL-train", train), ("MUL-novel", novel)]:
        print(f"\n  {group_name}:")
        for r in group:
            probs = r["probs"]
            pred_name = OP_NAMES[r["pred_op"]]
            mark = "CORRECT" if r["correct"] else f"WRONG→{pred_name}"
            print(f"    {r['label']:<50}")
            print(f"      Logits:  ADD={r['logits'][0]:+.2f}  SUB={r['logits'][1]:+.2f}  "
                  f"MUL={r['logits'][2]:+.2f}  DIV={r['logits'][3]:+.2f}")
            print(f"      Probs:   ADD={probs[0]:.1%}  SUB={probs[1]:.1%}  "
                  f"MUL={probs[2]:.1%}  DIV={probs[3]:.1%}  [{mark}]")

    # Summary stats
    if novel:
        pred_counts = {}
        for r in novel:
            name = OP_NAMES[r["pred_op"]]
            pred_counts[name] = pred_counts.get(name, 0) + 1
        print(f"\n  MUL-novel prediction distribution: {pred_counts}")
        avg_mul_prob_train = sum(r["probs"][OP_MUL] for r in train) / len(train) if train else 0
        avg_mul_prob_novel = sum(r["probs"][OP_MUL] for r in novel) / len(novel) if novel else 0
        print(f"  Avg P(MUL) on train: {avg_mul_prob_train:.1%}")
        print(f"  Avg P(MUL) on novel: {avg_mul_prob_novel:.1%}")


def print_token_contributions(mul_results: list[dict]) -> None:
    """Show per-token contributions for MUL failures vs successes."""
    print("\n" + "=" * 80)
    print("PER-TOKEN CONTRIBUTION ANALYSIS")
    print("=" * 80)

    # Show one train success and all novel failures
    train_examples = [r for r in mul_results if not r["novel"] and r["correct"]]
    novel_failures = [r for r in mul_results if r["novel"] and not r["correct"]]

    examples_to_show = []
    if train_examples:
        examples_to_show.append(("MUL-train (correct)", train_examples[0]))
    for r in novel_failures:
        examples_to_show.append((f"MUL-novel (WRONG→{OP_NAMES[r['pred_op']]})", r))

    for title, r in examples_to_show:
        print(f"\n  {title}: {r['label']}")
        tokens = r["token_info"]

        # Sort by contribution to MUL (class 2)
        mul_class = OP_MUL
        pred_class = r["pred_op"]

        # Top 5 tokens pushing FOR MUL
        by_mul = sorted(tokens, key=lambda t: t["contribs"][mul_class], reverse=True)
        print(f"    Top-5 tokens pushing FOR MUL:")
        for t in by_mul[:5]:
            c = t["contribs"]
            print(f"      {t['token']:>15}  MUL={c[mul_class]:+.4f}  "
                  f"ADD={c[OP_ADD]:+.4f}  SUB={c[OP_SUB]:+.4f}  DIV={c[OP_DIV]:+.4f}")

        # Top 5 tokens pushing AGAINST MUL (toward predicted op if wrong)
        if not r["correct"]:
            print(f"    Top-5 tokens pushing FOR {OP_NAMES[pred_class]} (wrong prediction):")
            by_pred = sorted(tokens, key=lambda t: t["contribs"][pred_class], reverse=True)
            for t in by_pred[:5]:
                c = t["contribs"]
                print(f"      {t['token']:>15}  {OP_NAMES[pred_class]}={c[pred_class]:+.4f}  "
                      f"MUL={c[mul_class]:+.4f}  diff={c[pred_class]-c[mul_class]:+.4f}")

        # Token contribution difference (MUL - predicted) for failures
        if not r["correct"]:
            print(f"    Tokens with largest MUL-{OP_NAMES[pred_class]} gap (negative = pushing away from MUL):")
            by_gap = sorted(tokens, key=lambda t: t["contribs"][mul_class] - t["contribs"][pred_class])
            for t in by_gap[:5]:
                c = t["contribs"]
                gap = c[mul_class] - c[pred_class]
                print(f"      {t['token']:>15}  gap={gap:+.4f}  MUL={c[mul_class]:+.4f}  {OP_NAMES[pred_class]}={c[pred_class]:+.4f}")


def print_nearest_neighbor(mul_results: list[dict], all_train_results: list[dict]) -> None:
    """Find nearest train template to each MUL-novel sample in projected space."""
    print("\n" + "=" * 80)
    print("NEAREST-NEIGHBOR ANALYSIS (projected space)")
    print("=" * 80)

    novel = [r for r in mul_results if r["novel"]]
    if not novel or not all_train_results:
        print("  No data.")
        return

    # Stack all train pooled vectors
    train_labels = [r["label"] for r in all_train_results]
    train_ops = [OP_NAMES[r["gt_op"]] for r in all_train_results]
    train_pooled = torch.stack([r["pooled"] for r in all_train_results])  # (N_train, 128)
    train_pooled_norm = F.normalize(train_pooled, dim=-1)

    for r in novel:
        q = F.normalize(r["pooled"].unsqueeze(0), dim=-1)  # (1, 128)
        sims = (q @ train_pooled_norm.T).squeeze(0)  # (N_train,)
        topk = sims.topk(5)

        print(f"\n  {r['label']} (pred={OP_NAMES[r['pred_op']]}, correct={r['correct']}):")
        for i, (sim, idx) in enumerate(zip(topk.values.tolist(), topk.indices.tolist())):
            print(f"    {i+1}. sim={sim:.4f}  [{train_ops[idx]}] {train_labels[idx]}")


def print_div_novel_comparison(div_results: list[dict], mul_results: list[dict]) -> None:
    """Compare DIV-novel (generalizes) with MUL-novel (doesn't)."""
    print("\n" + "=" * 80)
    print("DIV-NOVEL vs MUL-NOVEL COMPARISON")
    print("=" * 80)

    div_novel = [r for r in div_results if r["novel"]]
    mul_novel = [r for r in mul_results if r["novel"]]

    print(f"\n  DIV-novel accuracy: {sum(r['correct'] for r in div_novel)}/{len(div_novel)}")
    print(f"  MUL-novel accuracy: {sum(r['correct'] for r in mul_novel)}/{len(mul_novel)}")

    print(f"\n  DIV-novel logit distributions:")
    for r in div_novel:
        probs = r["probs"]
        print(f"    {r['label']:<50}")
        print(f"      Probs: ADD={probs[0]:.1%}  SUB={probs[1]:.1%}  "
              f"MUL={probs[2]:.1%}  DIV={probs[3]:.1%}  [pred={OP_NAMES[r['pred_op']]}]")

    print(f"\n  MUL-novel logit distributions:")
    for r in mul_novel:
        probs = r["probs"]
        print(f"    {r['label']:<50}")
        print(f"      Probs: ADD={probs[0]:.1%}  SUB={probs[1]:.1%}  "
              f"MUL={probs[2]:.1%}  DIV={probs[3]:.1%}  [pred={OP_NAMES[r['pred_op']]}]")


def main():
    setup_environment()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()
    encoder = GeneralArithmeticEncoder(tokenizer)

    # Load model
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

    # Generate one sample per template with fixed seed
    rng = random.Random(9999)
    all_templates = []
    for idx, t in enumerate(SYNTH_TRAIN_TEMPLATES):
        all_templates.append((t, idx, False))
    for idx, t in enumerate(SYNTH_NOVEL_TEMPLATES):
        all_templates.append((t, idx, True))

    print(f"\nClassifying {len(all_templates)} templates...")
    all_results = []
    mul_results = []
    div_results = []
    all_train_results = []

    for template, idx, novel in all_templates:
        sample = build_synthetic_sample(
            encoder, random.Random(9999), templates=[template], training=False,
        )
        result = classify_sample(model, tokenizer, sample, device)
        result["novel"] = novel
        result["template"] = template
        result["label"] = get_template_label(template, idx, novel)
        all_results.append(result)

        if template[0] == OP_MUL:
            mul_results.append(result)
        if template[0] == OP_DIV:
            div_results.append(result)
        if not novel:
            all_train_results.append(result)

    # Print all analyses
    print_confusion_matrix(all_results)
    print_logit_analysis(mul_results)
    print_token_contributions(mul_results)
    print_nearest_neighbor(mul_results, all_train_results)
    print_div_novel_comparison(div_results, mul_results)

    # Summary
    print("\n" + "=" * 80)
    print("SUMMARY")
    print("=" * 80)
    train_correct = sum(1 for r in all_results if not r["novel"] and r["correct"])
    train_total = sum(1 for r in all_results if not r["novel"])
    novel_correct = sum(1 for r in all_results if r["novel"] and r["correct"])
    novel_total = sum(1 for r in all_results if r["novel"])
    print(f"  Train templates: {train_correct}/{train_total} correct")
    print(f"  Novel templates: {novel_correct}/{novel_total} correct")

    for op in [OP_ADD, OP_SUB, OP_MUL, OP_DIV]:
        op_name = OP_NAMES[op]
        op_novel = [r for r in all_results if r["novel"] and r["gt_op"] == op]
        if op_novel:
            correct = sum(r["correct"] for r in op_novel)
            print(f"    {op_name}-novel: {correct}/{len(op_novel)}")


if __name__ == "__main__":
    main()

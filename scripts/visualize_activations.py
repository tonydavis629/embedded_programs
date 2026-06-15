"""
Visualize LLM activations for language vs arithmetic inputs.

Compares hidden state activations across all 12 GPT-2 layers for:
1. A pure language input (no arithmetic)
2. An arithmetic expression input (symbolic engine active)

Shows how the arithmetic encoder (layer 4) and decoder (layer 10) modify
the activation landscape compared to standard language processing.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import random
import torch
import torch.nn.functional as F
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch
from mpl_toolkits.axes_grid1 import make_axes_locatable

from transformers import GPT2TokenizerFast

from embedded_programs.constants import MODELS_ROOT, SEQ_LEN, DTYPE
from embedded_programs.data.arithmetic import (
    GeneralArithmeticEncoder,
    ARITH_TRAIN_TEMPLATES,
    InferenceContextParser,
    OUT_WIDTH, MAX_OPERANDS, MAX_DIGITS_PER_OPERAND, MAX_OPS, OP_NOP,
)
from embedded_programs.models.arithmetic.arithmetic_base_model import ArithmeticHybridGPT2
from embedded_programs.runtime import setup_environment


def load_model(device: torch.device) -> tuple[ArithmeticHybridGPT2, GPT2TokenizerFast]:
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    model = ArithmeticHybridGPT2(early_layer=4, late_layer=10)
    ckpt_path = MODELS_ROOT / "arithmetic" / "phase2_best.pt"
    model.load_checkpoint(ckpt_path)
    model.to(device)
    model.eval()

    digit_ids = [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
    model.set_digit_token_ids(digit_ids)
    model.set_boost_rampdown(0.0)  # no boost at inference

    return model, tokenizer


def build_language_batch(tokenizer: GPT2TokenizerFast) -> tuple[dict, str, list[str]]:
    """Build a pure language input batch."""
    text = "The quick brown fox jumps over the lazy dog near the river bank."
    enc = tokenizer(text, return_tensors="pt", padding=False, truncation=True, max_length=SEQ_LEN)
    input_ids = enc["input_ids"]
    attention_mask = enc["attention_mask"]
    labels = input_ids.clone()
    bs = 1
    tokens = [tokenizer.decode([t]) for t in input_ids[0]]

    batch = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": torch.zeros_like(input_ids),
        "is_general_arithmetic": torch.zeros(bs, dtype=torch.bool),
        "input_positions": torch.full((bs, MAX_OPERANDS * MAX_DIGITS_PER_OPERAND), -1, dtype=torch.long),
        "input_abacus": torch.zeros((bs, MAX_OPERANDS * MAX_DIGITS_PER_OPERAND), dtype=torch.long),
        "prediction_positions": torch.full((bs, OUT_WIDTH), -1, dtype=torch.long),
        "expression_ops": torch.full((bs, MAX_OPS, 4), OP_NOP, dtype=torch.long),
        "num_operands": torch.zeros(bs, dtype=torch.long),
        "num_ops": torch.zeros(bs, dtype=torch.long),
        "operator_positions": torch.full((bs, MAX_OPS), -1, dtype=torch.long),
        "operator_types": torch.full((bs, MAX_OPS), -1, dtype=torch.long),
        "result_abacus": torch.zeros((bs, OUT_WIDTH), dtype=torch.long),
    }
    return batch, text, tokens


def build_arithmetic_batch(
    tokenizer: GPT2TokenizerFast,
) -> tuple[dict, str, list[str], list[int], list[int]]:
    """Build an arithmetic expression batch with metadata."""
    enc = GeneralArithmeticEncoder(tokenizer)
    rng = random.Random(42)
    sample = enc.build_sample(rng, num_operands=4, templates=ARITH_TRAIN_TEMPLATES, training=False)

    from embedded_programs.data.arithmetic import collate_general_arithmetic
    batch = collate_general_arithmetic([sample])

    text = tokenizer.decode(batch["input_ids"][0])
    tokens = [tokenizer.decode([t]) for t in batch["input_ids"][0]]

    # Get operand and result positions for annotation
    input_pos = batch["input_positions"][0].tolist()
    pred_pos = batch["prediction_positions"][0].tolist()
    operand_positions = [p for p in input_pos if p >= 0]
    result_positions = [p for p in pred_pos if p >= 0]

    return batch, text, tokens, operand_positions, result_positions


def capture_layer_activations(
    model: ArithmeticHybridGPT2,
    batch: dict,
    device: torch.device,
) -> dict:
    """Run forward pass and capture hidden states at every layer via hooks."""
    layer_activations = {}
    hooks = []

    # Hook into each transformer layer to capture output hidden states
    for i, layer in enumerate(model.model.transformer.h):
        def hook_fn(module, input, output, layer_idx=i):
            if isinstance(output, tuple):
                h = output[0]
            else:
                h = output
            layer_activations[layer_idx] = h.detach().cpu().float()
        hooks.append(layer.register_forward_hook(hook_fn))

    # Also capture embedding output
    def embed_hook(module, input, output):
        layer_activations[-1] = output.detach().cpu().float()
    hooks.append(model.model.transformer.wte.register_forward_hook(embed_hook))

    # Forward pass
    batch_dev = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
        outputs = model(batch_dev)

    for h in hooks:
        h.remove()

    # Capture program state
    state_info = {
        "encoder_logits": dict(model.state.encoder_logits),
        "decoder_digits": dict(model.state.decoder_digits),
        "output_digits": dict(model.state.output_digits),
        "min_confidence": dict(model.state.min_confidence),
        "logit_scale": model.decoder_module.logit_scale.item(),
    }

    return {
        "layer_activations": layer_activations,
        "logits": outputs.logits.detach().cpu().float(),
        "state": state_info,
    }


def plot_activation_comparison(
    lang_data: dict,
    arith_data: dict,
    lang_tokens: list[str],
    arith_tokens: list[str],
    operand_positions: list[int],
    result_positions: list[int],
    output_path: Path,
    tokenizer: GPT2TokenizerFast | None = None,
    early_layer: int = 4,
    late_layer: int = 10,
):
    """Create a multi-panel visualization comparing language vs arithmetic activations."""

    fig = plt.figure(figsize=(24, 28))
    gs = gridspec.GridSpec(5, 2, figure=fig, hspace=0.35, wspace=0.25,
                           height_ratios=[1.2, 1.2, 1.0, 1.0, 0.8])

    lang_acts = lang_data["layer_activations"]
    arith_acts = arith_data["layer_activations"]

    # --- Panel 1: Per-layer activation norms (line plot) ---
    ax_norms = fig.add_subplot(gs[0, :])

    lang_norms_by_layer = []
    arith_norms_by_layer = []
    layers = sorted(k for k in lang_acts.keys() if k >= 0)

    for li in layers:
        lang_norms_by_layer.append(lang_acts[li][0].norm(dim=-1).mean().item())
        arith_norms_by_layer.append(arith_acts[li][0].norm(dim=-1).mean().item())

    ax_norms.plot(layers, lang_norms_by_layer, 'o-', color='#2196F3', linewidth=2.5,
                  markersize=8, label='Language input', zorder=3)
    ax_norms.plot(layers, arith_norms_by_layer, 's-', color='#FF5722', linewidth=2.5,
                  markersize=8, label='Arithmetic input', zorder=3)

    # Mark encoder and decoder layers
    ax_norms.axvline(early_layer, color='#4CAF50', linestyle='--', alpha=0.7, linewidth=1.5,
                     label=f'Encoder (layer {early_layer})')
    ax_norms.axvline(late_layer, color='#9C27B0', linestyle='--', alpha=0.7, linewidth=1.5,
                     label=f'Decoder (layer {late_layer})')

    ax_norms.set_xlabel('Transformer Layer', fontsize=12)
    ax_norms.set_ylabel('Mean Hidden State L2 Norm', fontsize=12)
    ax_norms.set_title('Hidden State Norms Across Layers: Language vs Arithmetic', fontsize=14, fontweight='bold')
    ax_norms.legend(fontsize=11)
    ax_norms.set_xticks(layers)
    ax_norms.grid(True, alpha=0.3)

    # --- Panel 2: Token-level activation heatmaps at key layers ---
    key_layers = [0, early_layer - 1, early_layer, early_layer + 1,
                  late_layer - 1, late_layer, late_layer + 1, 11]
    key_layers = sorted(set(l for l in key_layers if 0 <= l <= 11))

    # Truncate tokens for readability
    max_tok = min(len(arith_tokens), 45)
    arith_tok_display = [t.replace('\n', '\\n').strip() or '???' for t in arith_tokens[:max_tok]]

    # Build heatmap: layers x tokens, showing L2 norm per token
    arith_heatmap = np.zeros((len(key_layers), max_tok))
    for i, li in enumerate(key_layers):
        norms = arith_acts[li][0, :max_tok].norm(dim=-1).numpy()
        arith_heatmap[i] = norms

    ax_heat = fig.add_subplot(gs[1, :])
    im = ax_heat.imshow(arith_heatmap, aspect='auto', cmap='YlOrRd', interpolation='nearest')

    # Annotate operand and result positions
    for pos in operand_positions:
        if pos < max_tok:
            for i, li in enumerate(key_layers):
                if li == early_layer:
                    ax_heat.plot(pos, i, 'v', color='#4CAF50', markersize=6, zorder=5)

    for pos in result_positions:
        if pos < max_tok:
            for i, li in enumerate(key_layers):
                if li == late_layer:
                    ax_heat.plot(pos, i, '^', color='#9C27B0', markersize=6, zorder=5)

    ax_heat.set_yticks(range(len(key_layers)))
    ax_heat.set_yticklabels([f'L{l}' for l in key_layers], fontsize=10)
    ax_heat.set_xticks(range(max_tok))
    ax_heat.set_xticklabels(arith_tok_display, rotation=90, fontsize=7, fontfamily='monospace')
    ax_heat.set_title('Arithmetic Input: Per-Token Activation Norms at Key Layers', fontsize=14, fontweight='bold')
    ax_heat.set_xlabel('Token', fontsize=11)

    divider = make_axes_locatable(ax_heat)
    cax = divider.append_axes("right", size="1.5%", pad=0.1)
    plt.colorbar(im, cax=cax, label='L2 Norm')

    # Add legend for markers
    ax_heat.plot([], [], 'v', color='#4CAF50', markersize=8, label=f'Encoder reads (L{early_layer})')
    ax_heat.plot([], [], '^', color='#9C27B0', markersize=8, label=f'Decoder injects (L{late_layer})')
    ax_heat.legend(loc='upper right', fontsize=9, framealpha=0.9)

    # --- Panel 3: Decoder injection effect ---
    # Compare activation norms at layer 10 (decoder layer) between language and arithmetic
    ax_inj_lang = fig.add_subplot(gs[2, 0])
    ax_inj_arith = fig.add_subplot(gs[2, 1])

    max_lang_tok = min(len(lang_tokens), 30)
    lang_tok_display = [t.replace('\n', '\\n').strip() or '???' for t in lang_tokens[:max_lang_tok]]

    # Language: norms at decoder layer
    lang_dec_norms = lang_acts[late_layer][0, :max_lang_tok].norm(dim=-1).numpy()
    colors_lang = ['#2196F3'] * max_lang_tok
    ax_inj_lang.bar(range(max_lang_tok), lang_dec_norms, color=colors_lang, alpha=0.8, edgecolor='none')
    ax_inj_lang.set_xticks(range(max_lang_tok))
    ax_inj_lang.set_xticklabels(lang_tok_display, rotation=90, fontsize=7, fontfamily='monospace')
    ax_inj_lang.set_ylabel('L2 Norm', fontsize=11)
    ax_inj_lang.set_title(f'Language: Layer {late_layer} Activation Norms', fontsize=12, fontweight='bold')
    ax_inj_lang.grid(True, alpha=0.2, axis='y')

    # Arithmetic: norms at decoder layer, highlighting result positions
    arith_dec_norms = arith_acts[late_layer][0, :max_tok].norm(dim=-1).numpy()
    colors_arith = ['#FF5722'] * max_tok
    for pos in result_positions:
        if pos < max_tok:
            colors_arith[pos] = '#9C27B0'
    for pos in operand_positions:
        if pos < max_tok and colors_arith[pos] != '#9C27B0':
            colors_arith[pos] = '#4CAF50'

    ax_inj_arith.bar(range(max_tok), arith_dec_norms, color=colors_arith, alpha=0.8, edgecolor='none')
    ax_inj_arith.set_xticks(range(max_tok))
    ax_inj_arith.set_xticklabels(arith_tok_display, rotation=90, fontsize=7, fontfamily='monospace')
    ax_inj_arith.set_ylabel('L2 Norm', fontsize=11)
    ax_inj_arith.set_title(f'Arithmetic: Layer {late_layer} Activation Norms (decoder injection)', fontsize=12, fontweight='bold')
    ax_inj_arith.grid(True, alpha=0.2, axis='y')

    # Legend patches
    from matplotlib.patches import Patch
    ax_inj_arith.legend(handles=[
        Patch(color='#FF5722', label='Standard tokens'),
        Patch(color='#4CAF50', label='Operand digits'),
        Patch(color='#9C27B0', label='Result positions (injected)'),
    ], fontsize=9, loc='upper right')

    # --- Panel 4: Activation difference at encoder/decoder layers ---
    # Show how much the arithmetic hidden states differ from language at each position
    # Use cosine similarity between same-position activations across layers
    ax_cos = fig.add_subplot(gs[3, 0])

    # Compare per-layer: take the mean cosine similarity across all shared positions
    shared_len = min(lang_acts[0].shape[1], arith_acts[0].shape[1], 30)
    cos_sims = []
    for li in layers:
        lang_h = lang_acts[li][0, :shared_len]  # (T, 768)
        arith_h = arith_acts[li][0, :shared_len]
        cos = F.cosine_similarity(lang_h, arith_h, dim=-1).mean().item()
        cos_sims.append(cos)

    ax_cos.bar(layers, cos_sims, color=['#4CAF50' if l == early_layer else '#9C27B0' if l == late_layer else '#607D8B' for l in layers],
               alpha=0.8, edgecolor='none')
    ax_cos.set_xlabel('Transformer Layer', fontsize=11)
    ax_cos.set_ylabel('Mean Cosine Similarity', fontsize=11)
    ax_cos.set_title('Language vs Arithmetic: Hidden State Similarity per Layer', fontsize=12, fontweight='bold')
    ax_cos.set_xticks(layers)
    ax_cos.set_ylim(0, 1.05)
    ax_cos.grid(True, alpha=0.2, axis='y')

    # --- Panel 5: Digit classifier confidence visualization ---
    ax_conf = fig.add_subplot(gs[3, 1])

    state = arith_data["state"]
    if state["encoder_logits"] and 0 in state["encoder_logits"]:
        logits_map = state["encoder_logits"][0]
        keys = sorted(logits_map.keys())
        if keys:
            # Each key is pos*1000 + abacus_pos; extract probabilities
            all_probs = []
            digit_labels = []
            for key in keys:
                logits_tensor = logits_map[key]
                if isinstance(logits_tensor, torch.Tensor):
                    probs = F.softmax(logits_tensor.float().cpu(), dim=-1).numpy()
                else:
                    probs = np.zeros(10)
                all_probs.append(probs)
                digit_labels.append(f'pos={key // 1000}')

            if all_probs:
                prob_matrix = np.array(all_probs)  # (n_digits, 10)
                im2 = ax_conf.imshow(prob_matrix.T, aspect='auto', cmap='Blues', vmin=0, vmax=1,
                                      interpolation='nearest')
                ax_conf.set_yticks(range(10))
                ax_conf.set_yticklabels([str(d) for d in range(10)], fontsize=10)
                ax_conf.set_xticks(range(len(digit_labels)))
                ax_conf.set_xticklabels(digit_labels, rotation=45, fontsize=8)
                ax_conf.set_xlabel('Operand Digit Position', fontsize=11)
                ax_conf.set_ylabel('Digit Class', fontsize=11)
                ax_conf.set_title('Digit Classifier Softmax Probabilities', fontsize=12, fontweight='bold')

                divider2 = make_axes_locatable(ax_conf)
                cax2 = divider2.append_axes("right", size="3%", pad=0.1)
                plt.colorbar(im2, cax=cax2, label='Probability')
            else:
                ax_conf.text(0.5, 0.5, 'No digit classifications captured',
                            ha='center', va='center', fontsize=12)
                ax_conf.set_title('Digit Classifier', fontsize=12, fontweight='bold')
        else:
            ax_conf.text(0.5, 0.5, 'No encoder logits', ha='center', va='center', fontsize=12)
            ax_conf.set_title('Digit Classifier', fontsize=12, fontweight='bold')
    else:
        ax_conf.text(0.5, 0.5, 'No encoder logits captured', ha='center', va='center', fontsize=12)
        ax_conf.set_title('Digit Classifier', fontsize=12, fontweight='bold')

    # --- Panel 6: Summary text ---
    ax_text = fig.add_subplot(gs[4, :])
    ax_text.axis('off')

    # Build summary
    logit_scale = state.get("logit_scale", "N/A")
    min_conf = state.get("min_confidence", {}).get(0, "N/A")
    decoder_digits = state.get("decoder_digits", {}).get(0, {})
    output_digits = state.get("output_digits", {}).get(0, [])

    summary_lines = [
        f"Computed Result Digits: {output_digits}",
        f"Decoder logit_scale: {logit_scale:.3f}" if isinstance(logit_scale, float) else f"Decoder logit_scale: {logit_scale}",
        f"Min Classifier Confidence: {min_conf:.4f}" if isinstance(min_conf, float) else f"Min Classifier Confidence: {min_conf}",
        f"Injection Positions: {sorted(decoder_digits.keys()) if decoder_digits else 'none'}",
        "",
        f"Architecture: GPT-2 + ArithmeticEncoder@L{early_layer} + ArithmeticDecoder@L{late_layer}",
        "Green markers = encoder reads operand digits | Purple markers = decoder injects result digits",
    ]
    summary = '\n'.join(summary_lines)
    ax_text.text(0.02, 0.95, summary, transform=ax_text.transAxes, fontsize=11,
                 verticalalignment='top', fontfamily='monospace',
                 bbox=dict(boxstyle='round,pad=0.5', facecolor='#F5F5F5', edgecolor='#BDBDBD'))

    fig.suptitle('Hybrid LLM Activation Analysis: Language vs Symbolic Arithmetic',
                 fontsize=16, fontweight='bold', y=0.98)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved visualization to {output_path}")


def main():
    setup_environment()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    print("Loading model...")
    model, tokenizer = load_model(device)

    print("Building language batch...")
    lang_batch, lang_text, lang_tokens = build_language_batch(tokenizer)
    print(f"  Language input: {lang_text}")

    print("Building arithmetic batch...")
    arith_batch, arith_text, arith_tokens, op_pos, res_pos = build_arithmetic_batch(tokenizer)
    print(f"  Arithmetic input: {arith_text}")
    print(f"  Operand positions: {op_pos}")
    print(f"  Result positions: {res_pos}")

    print("Capturing language activations...")
    lang_data = capture_layer_activations(model, lang_batch, device)

    print("Capturing arithmetic activations...")
    arith_data = capture_layer_activations(model, arith_batch, device)

    output_path = Path("results/arithmetic/activation_comparison.png")
    print("Generating visualization...")
    plot_activation_comparison(
        lang_data, arith_data,
        lang_tokens, arith_tokens,
        op_pos, res_pos,
        output_path,
        tokenizer=tokenizer,
        early_layer=4, late_layer=10,
    )
    print("Done!")


if __name__ == "__main__":
    main()

"""Quick experiment: sweep SlotEncoder input layer depth (1-5) for horn clause.

Runs 200 steps of phase2 training at each layer, reports extraction accuracy.
Uses the phase1 baseline checkpoint for all experiments.
"""
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import math
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import GPT2TokenizerFast

from embedded_programs.runtime import setup_environment, load_tokenizer, set_global_seed
from embedded_programs.data.language import load_or_prepare_language_chunks, LanguageBatchSource
from embedded_programs.models.reasoning.horn_clause_model import HornClauseHybridGPT2
from embedded_programs.compiled_models.reasoning.horn_clause_program import LABELS
from embedded_programs.data.nli import collate_nli_examples, move_nli_batch

# Reuse imports from the training script
sys.path.insert(0, str(REPO_ROOT / "scripts" / "train" / "reasoning"))
from train_horn_clause import (
    MixedBatchGenerator,
    evaluate_proofwriter,
    evaluate_perplexity,
    hybrid_param_groups,
    get_beta,
    pw_focus_loss,
    build_language_only_batch,
    DTYPE,
)

PHASE1_CKPT = Path("/home/data/models/embedded_programs/horn_clause/phase1_final.pt")
STEPS = 200
EVAL_EVERY = 100
BATCH_SIZE = 96
LM_LR = 3e-6
INTERFACE_LR = 1e-3
WARMUP = 50
SEED = 2026
LAYERS_TO_TEST = [1, 2, 3, 4, 5]


def run_layer_experiment(layer_index: int, device: torch.device, tokenizer: GPT2TokenizerFast,
                         lang_train: torch.Tensor, lang_val: torch.Tensor) -> dict:
    print(f"\n{'='*60}")
    print(f"  LAYER {layer_index}")
    print(f"{'='*60}")

    set_global_seed(SEED)
    model = HornClauseHybridGPT2(layer_index=layer_index)
    model.load_baseline_checkpoint(PHASE1_CKPT)
    model.to(device)

    label_token_ids = {label: tokenizer.encode(f" {label}", add_special_tokens=False)[0] for label in LABELS}
    model.set_label_tokens(label_token_ids)

    # Freeze all layers except the encoder layer
    model.model.transformer.wte.requires_grad_(False)
    model.model.transformer.wpe.requires_grad_(False)
    for i, block in enumerate(model.model.transformer.h):
        if i != layer_index:
            block.requires_grad_(False)

    interface_params, base_params = hybrid_param_groups(model)
    trainable = base_params + interface_params
    optimizer = AdamW(
        [
            {"params": base_params, "lr": LM_LR, "weight_decay": 0.01},
            {"params": interface_params, "lr": INTERFACE_LR, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.999),
        fused=torch.cuda.is_available(),
    )

    def schedule(step: int) -> float:
        if step < WARMUP:
            return max(step, 1) / max(WARMUP, 1)
        progress = (step - WARMUP) / max(STEPS - WARMUP, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = LambdaLR(optimizer, schedule)

    generator = MixedBatchGenerator(
        tokenizer=tokenizer,
        language_chunks=lang_train,
        target_fraction=0.50,
        seed=SEED + 22,
    )

    # Initial eval
    init_probe = evaluate_proofwriter(model, tokenizer, device, split="validation", max_records=1000, desc="init")
    init_ppl = evaluate_perplexity(model, lang_val[:64], device)
    print(f"  [INIT] extract={init_probe['extraction_accuracy']:.3f} acc={init_probe['accuracy']:.3f} ppl={init_ppl:.2f}")

    best_extract = init_probe['extraction_accuracy']

    for step in range(1, STEPS + 1):
        model.train()
        batch = move_nli_batch(generator.next_batch(BATCH_SIZE), device)
        optimizer.zero_grad(set_to_none=True)
        model.ep_layer.beta = get_beta(2, step, STEPS)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            pw_loss = pw_focus_loss(outputs.logits, batch)
            soft_loss = model.ep_layer.soft_answer_loss(batch.get("_oracle_answers", {}))
            slot_attn_loss = model.ep_layer.slot_attention_loss(batch.get("_entity_positions_for_slots", {}))
            tt_loss = model.ep_layer.truth_table_loss(batch.get("_oracle_tt_targets", {}))
            query_loss = model.ep_layer.query_supervision_loss(batch.get("_query_targets", {}))
            pred_attn_loss = model.ep_layer.pred_slot_attention_loss(batch.get("_predicate_positions_for_slots", {}))

        iface_only = torch.tensor(0.0, device=device)
        if pw_loss.requires_grad:
            iface_only = iface_only + pw_loss
        if soft_loss.requires_grad:
            iface_only = iface_only + 2.0 * soft_loss
        if slot_attn_loss.requires_grad:
            iface_only = iface_only + 1.0 * slot_attn_loss
        if tt_loss.requires_grad:
            iface_only = iface_only + 5.0 * tt_loss
        if query_loss.requires_grad:
            iface_only = iface_only + 5.0 * query_loss
        if pred_attn_loss.requires_grad:
            iface_only = iface_only + 0.2 * pred_attn_loss

        retain = bool(iface_only.requires_grad)
        main_grads = torch.autograd.grad(main_loss, trainable, retain_graph=retain, allow_unused=True)
        for param, grad in zip(trainable, main_grads):
            param.grad = grad
        if iface_only.requires_grad:
            iface_grads = torch.autograd.grad(iface_only, interface_params, allow_unused=True)
            for param, grad in zip(interface_params, iface_grads):
                if grad is None:
                    continue
                if param.grad is None:
                    param.grad = grad
                else:
                    param.grad.add_(grad)

        optimizer.step()
        scheduler.step()

        if step % 50 == 0:
            print(f"  [step {step}] lm={main_loss.item():.4f} tt={tt_loss.item():.4f} query={query_loss.item():.4f} pred_attn={pred_attn_loss.item():.4f}")

        if step % EVAL_EVERY == 0:
            probe = evaluate_proofwriter(model, tokenizer, device, split="validation", max_records=1000, desc=f"layer{layer_index}")
            ppl = evaluate_perplexity(model, lang_val[:64], device)
            by_label_str = " ".join(
                f"{label}={probe['by_label'][label]['accuracy']:.2f}({probe['by_label'][label]['count']})"
                for label in LABELS
            )
            print(f"  [EVAL step {step}] extract={probe['extraction_accuracy']:.3f} acc={probe['accuracy']:.3f} ppl={ppl:.2f} | {by_label_str}")
            best_extract = max(best_extract, probe['extraction_accuracy'])

    # Final eval
    final_probe = evaluate_proofwriter(model, tokenizer, device, split="validation", max_records=1000, desc=f"layer{layer_index}_final")
    final_ppl = evaluate_perplexity(model, lang_val[:64], device)
    print(f"  [FINAL] extract={final_probe['extraction_accuracy']:.3f} acc={final_probe['accuracy']:.3f} ppl={final_ppl:.2f}")

    del model, optimizer, scheduler, generator
    torch.cuda.empty_cache()

    return {
        "layer": layer_index,
        "init_extract": init_probe['extraction_accuracy'],
        "final_extract": final_probe['extraction_accuracy'],
        "best_extract": best_extract,
        "final_acc": final_probe['accuracy'],
        "final_ppl": final_ppl,
    }


def main():
    setup_environment()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()

    print("Loading language data...")
    lang_train = load_or_prepare_language_chunks(tokenizer, "train")
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation")
    print(f"  train={len(lang_train)} val={len(lang_val)} chunks")

    results = []
    for layer in LAYERS_TO_TEST:
        result = run_layer_experiment(layer, device, tokenizer, lang_train, lang_val)
        results.append(result)

    print(f"\n{'='*60}")
    print("  SUMMARY")
    print(f"{'='*60}")
    print(f"{'Layer':>6} {'Init Extract':>13} {'Final Extract':>14} {'Best Extract':>13} {'Final Acc':>10} {'Final PPL':>10}")
    for r in results:
        print(f"{r['layer']:>6} {r['init_extract']:>13.3f} {r['final_extract']:>14.3f} {r['best_extract']:>13.3f} {r['final_acc']:>10.3f} {r['final_ppl']:>10.2f}")


if __name__ == "__main__":
    main()

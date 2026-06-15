"""Ablation training for physics: full hybrid architecture with trainable solver.

Mirrors scripts/train/qwen_physics/train_qwen_physics.py (and GPT2/Llama
variants) but replaces PhysicsProgram.solve() with a trainable solver.

Usage:
    uv run python scripts/ablation/ablation_physics.py --model qwen --config scripts/ablation/configs/ablation_qwen_physics.yaml
    uv run python scripts/ablation/ablation_physics.py --model gpt2 --config scripts/ablation/configs/ablation_gpt2_physics.yaml
    uv run python scripts/ablation/ablation_physics.py --model llama --config scripts/ablation/configs/ablation_llama_physics.yaml
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from embedded_programs.config_loader import load_config
from embedded_programs.constants import MODELS_ROOT, SEQ_LEN, DTYPE
from embedded_programs.compiled_models.physics.physics import ALL_EQ_TYPES, EQ_NAMES
from embedded_programs.data.physics import (
    PhysicsMixedBatchGenerator,
    move_batch, evaluate_perplexity, evaluate_physics,
)
from embedded_programs.data.language import load_or_prepare_language_chunks
from embedded_programs.runtime import set_global_seed, setup_environment
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

from embedded_programs.ablation.models import (
    AblationPhysicsGPT2, AblationPhysicsLlama, AblationPhysicsQwen,
)

RESULTS_DIR: Path
PLOT_EVERY: int = 100


def focus_loss(logits, batch):
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = batch["labels"][:, 1:].contiguous()
    mask = batch.get("program_mask", torch.zeros_like(batch["labels"]))[:, :-1]
    target_mask = mask.bool() & (shift_labels != -100)
    if not target_mask.any():
        return torch.tensor(0.0, device=logits.device)
    token_losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    ).view_as(shift_labels)
    return token_losses[target_mask].mean()


def _build_model(model_name: str, cfg: dict):
    if model_name == "gpt2":
        enc = cfg.get("encoder_layer", 1)
        dec = cfg.get("decoder_layer", 11)
        return AblationPhysicsGPT2(encoder_layer=enc, decoder_layer=dec)
    elif model_name == "llama":
        enc = cfg.get("encoder_layer", 4)
        dec = cfg.get("decoder_layer", 15)
        return AblationPhysicsLlama(encoder_layer=enc, decoder_layer=dec)
    elif model_name == "qwen":
        enc = cfg.get("encoder_layer", 2)
        dec = cfg.get("decoder_layer", 25)
        return AblationPhysicsQwen(encoder_layer=enc, decoder_layer=dec)
    else:
        raise ValueError(f"Unknown model: {model_name}")


def _get_tokenizer(model_name: str):
    if model_name == "gpt2":
        from transformers import GPT2Tokenizer
        tok = GPT2Tokenizer.from_pretrained("gpt2")
        tok.pad_token = tok.eos_token
        return tok
    elif model_name == "llama":
        from embedded_programs.runtime import load_llama_tokenizer
        return load_llama_tokenizer()
    else:
        from embedded_programs.runtime import load_qwen_tokenizer
        return load_qwen_tokenizer()


def _tokenizer_name(model_name: str) -> str:
    return {"gpt2": "gpt2", "llama": "llama", "qwen": "qwen3"}.get(model_name, "qwen3")


def train_ablation(model, generator, device, tokenizer, val_chunks, cfg, seed,
                   models_dir, results_dir, digit_token_ids):
    """Single-phase ablation training for physics."""
    total_steps = cfg.get("total_steps", 5000)
    batch_size = cfg.get("batch_size", 24)
    base_lr = cfg.get("base_lr", 3e-6)
    interface_lr = cfg.get("interface_lr", 3e-4)
    warmup_steps = cfg.get("warmup_steps", 300)
    eval_every = cfg.get("eval_every", 300)
    eval_examples = cfg.get("eval_examples", 8)
    patience_steps = cfg.get("patience_steps", 1500)
    log_every = cfg.get("log_every", 100)
    weight_decay = cfg.get("weight_decay", 0.05)

    model.to(device)
    model.train()

    # Freeze middle layers
    if hasattr(model._base, 'freeze_middle_layers'):
        model._base.freeze_middle_layers()

    interface_params, llm_params = model.trainable_parameter_groups()

    param_groups = [
        {"params": interface_params, "lr": interface_lr, "weight_decay": weight_decay},
    ]
    if llm_params and base_lr > 0:
        param_groups.append({"params": llm_params, "lr": base_lr, "weight_decay": weight_decay})

    optimizer = AdamW(param_groups, betas=(0.9, 0.999), fused=torch.cuda.is_available())

    def schedule(step):
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = LambdaLR(optimizer, schedule)
    patience = PatienceTracker(patience_steps) if patience_steps else None
    best_metric = -1.0
    best_path = models_dir / "ablation_best.pt"

    solver_param_count = sum(p.numel() for p in model.solver_parameters())
    print(f"Trainable solver parameters: {solver_param_count:,}")

    for step in range(1, total_steps + 1):
        batch = generator.next_batch(batch_size)
        batch = move_batch(batch, device)

        with torch.autocast("cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            foc = focus_loss(outputs.logits, batch)
            # Router + role losses
            rtr_loss = model.router_loss(batch) if hasattr(model, 'router_loss') else torch.tensor(0.0, device=device)
            enc_loss = model.encoder_loss(batch) if hasattr(model, 'encoder_loss') else torch.tensor(0.0, device=device)
            loss = main_loss + foc + rtr_loss + enc_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % log_every == 0:
            print(f"[step {step}/{total_steps}] loss={loss.item():.4f} main={main_loss.item():.4f}")
            append_jsonl(results_dir / "train_log.jsonl", {
                "step": step, "loss": loss.item(), "main_loss": main_loss.item(),
            })

        if step % eval_every == 0:
            model.eval()
            ppl = evaluate_perplexity(model, val_chunks[:64], device)

            eq_results = {}
            total_exact, n_eq = 0.0, 0
            for eq in ALL_EQ_TYPES:
                r = evaluate_physics(model, tokenizer, device, eval_examples, eq, seed + step + eq)
                eq_results[EQ_NAMES[eq]] = r.get("exact_match", 0.0)
                total_exact += r.get("exact_match", 0.0)
                n_eq += 1

            avg_exact = total_exact / max(n_eq, 1)
            print(f"  eval: ppl={ppl:.2f} avg_exact={avg_exact:.3f}")

            append_jsonl(results_dir / "eval_log.jsonl", {
                "step": step, "ppl": ppl, "avg_exact_match": avg_exact,
                **{f"eq_{k}": v for k, v in eq_results.items()},
            })

            if avg_exact > best_metric:
                best_metric = avg_exact
                model.save_checkpoint(best_path)
                print(f"  New best: {avg_exact:.3f}")

            if patience:
                patience.update(step, avg_exact_match=avg_exact)
                if patience.should_stop():
                    print(f"  Early stopping at step {step}")
                    break
            model.train()

    model.save_checkpoint(models_dir / "ablation_final.pt")
    return best_metric


def main():
    global RESULTS_DIR, PLOT_EVERY
    parser = argparse.ArgumentParser(description="Ablation: physics with trainable solver")
    parser.add_argument("--model", choices=["gpt2", "llama", "qwen"], required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, {"seed": args.seed})
    seed = cfg.get("seed", 2026)
    PLOT_EVERY = cfg.get("plot_every", 100)
    paths = cfg.get("paths", {})
    models_dir = Path(paths.get("models_dir", MODELS_ROOT / f"ablation_{args.model}_physics"))
    models_dir.mkdir(parents=True, exist_ok=True)

    setup_environment()
    set_global_seed(seed)
    RESULTS_DIR = timestamped_results_dir(f"ablation/{args.model}_physics")
    setup_log_tee(RESULTS_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = _get_tokenizer(args.model)
    digit_token_ids = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]

    tok_name = _tokenizer_name(args.model)
    lang_train = load_or_prepare_language_chunks(tokenizer, "train", max_chunks=50_000, tokenizer_name=tok_name)
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256, tokenizer_name=tok_name)

    print(f"\n{'='*70}")
    print(f"ABLATION: {args.model} physics with trainable solver")
    print(f"{'='*70}")

    model = _build_model(args.model, cfg)

    phase_cfg = cfg.get("phase3", cfg)  # Use phase3-equivalent (all 15 eqs)
    physics_frac = phase_cfg.get("physics_fraction", 0.7)
    generator = PhysicsMixedBatchGenerator(
        tokenizer, lang_train, target_fraction=physics_frac, seed=seed + 1000,
    )

    best = train_ablation(
        model, generator, device, tokenizer, lang_val,
        cfg=phase_cfg, seed=seed, models_dir=models_dir,
        results_dir=RESULTS_DIR, digit_token_ids=digit_token_ids,
    )

    # Final evaluation
    print(f"\n{'='*70}")
    print("FINAL EVALUATION")
    print(f"{'='*70}")

    eval_cfg = cfg.get("eval", {})
    n_eval = eval_cfg.get("final_num_examples", 256)

    ppl = evaluate_perplexity(model, lang_val[:256], device)
    print(f"Perplexity: {ppl:.2f}")

    total_exact, n_eq = 0.0, 0
    eq_results = {}
    for eq in ALL_EQ_TYPES:
        r = evaluate_physics(model, tokenizer, device, n_eval, eq, seed + 9000 + eq)
        exact = r.get("exact_match", 0.0)
        eq_results[EQ_NAMES[eq]] = exact
        total_exact += exact
        n_eq += 1
        print(f"  {EQ_NAMES[eq]}: exact={exact:.3f}")

    avg_exact = total_exact / max(n_eq, 1)
    print(f"avg_exact_match: {avg_exact:.3f}")

    results = {
        "model": args.model,
        "task": "physics",
        "ablation": "trainable_solver",
        "perplexity": ppl,
        "avg_exact_match": avg_exact,
        "per_equation": eq_results,
        "solver_param_count": sum(p.numel() for p in model.solver_parameters()),
    }
    results_path = RESULTS_DIR / "final_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")
    plot_training_summary(RESULTS_DIR)


if __name__ == "__main__":
    main()

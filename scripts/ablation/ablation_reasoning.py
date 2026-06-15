"""Ablation training for reasoning (horn clause): full hybrid architecture with trainable solver.

Mirrors scripts/train/qwen_horn_clause/train_qwen_horn_clause.py (and GPT2/Llama
variants) but replaces SoftBCPEngine + HardMatrixEngine with a trainable solver.

Usage:
    uv run python scripts/ablation/ablation_reasoning.py --model qwen --config scripts/ablation/configs/ablation_qwen_reasoning.yaml
    uv run python scripts/ablation/ablation_reasoning.py --model gpt2 --config scripts/ablation/configs/ablation_gpt2_reasoning.yaml
    uv run python scripts/ablation/ablation_reasoning.py --model llama --config scripts/ablation/configs/ablation_llama_reasoning.yaml
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from embedded_programs.config_loader import load_config
from embedded_programs.constants import MODELS_ROOT, DTYPE
from embedded_programs.data.language import load_or_prepare_language_chunks
from embedded_programs.data.nli import build_nli_language_example, move_nli_batch
from embedded_programs.data.proofwriter import load_proofwriter_records
from embedded_programs.data.proofwriter_curriculum import (
    CurriculumPWBatchGenerator, build_language_only_batch,
    build_eval_batch, pw_focus_loss, build_oracle_targets,
)
from embedded_programs.runtime import set_global_seed, setup_environment
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

from embedded_programs.ablation.models import (
    AblationReasoningGPT2, AblationReasoningLlama, AblationReasoningQwen,
)

SEQ_LEN = 256
RESULTS_DIR: Path
PLOT_EVERY: int = 100
LABELS = ("Yes", "No", "Unknown")


def get_beta(phase, step, total_steps):
    if phase == 2:
        return 1.0 + (15.0 - 1.0) * min(step / total_steps, 1.0)
    elif phase == 3:
        return 15.0 + (25.0 - 15.0) * min(step / total_steps, 1.0)
    elif phase >= 4:
        return 25.0 + (30.0 - 25.0) * min(step / total_steps, 1.0)
    return 1.0


def _build_model(model_name: str, cfg: dict):
    if model_name == "gpt2":
        ext = cfg.get("extract_layer", 4)
        inf = cfg.get("infer_layer", 10)
        return AblationReasoningGPT2(extract_layer=ext, infer_layer=inf)
    elif model_name == "llama":
        ext = cfg.get("extract_layer", 4)
        inf = cfg.get("infer_layer", 15)
        return AblationReasoningLlama(extract_layer=ext, infer_layer=inf)
    elif model_name == "qwen":
        ext = cfg.get("extract_layer", 12)
        inf = cfg.get("infer_layer", 25)
        return AblationReasoningQwen(extract_layer=ext, infer_layer=inf)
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


def evaluate_perplexity(model, chunks, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(chunks), 48):
            bc = chunks[start:start + 48]
            batch = build_language_only_batch(bc, torch.ones_like(bc), bc.clone())
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            with torch.autocast("cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                outputs = model(batch)
            valid = int((batch["labels"] != -100).sum().item())
            total_loss += float(outputs.loss.item()) * valid
            total_tokens += valid
    model.train()
    return math.exp(total_loss / max(total_tokens, 1))


def evaluate_proofwriter(model, tokenizer, device, split="validation", max_records=200):
    """Evaluate reasoning accuracy on ProofWriter."""
    model.eval()
    records = load_proofwriter_records(split, max_records=max_records)
    correct, total = 0, 0
    by_label = {l: {"correct": 0, "total": 0} for l in LABELS}

    for record in records:
        batch = build_eval_batch(tokenizer, record, seq_len=SEQ_LEN)
        if batch is None:
            continue
        batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

        with torch.no_grad(), torch.autocast("cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)

        # Get answer from hard engine
        answers = model.ep_layer.last_answers if hasattr(model, 'ep_layer') else model._base.ep_layer.last_answers
        if not answers:
            continue

        pred_idx = list(answers.values())[0][0]
        pred_label = LABELS[pred_idx] if 0 <= pred_idx < 3 else "Unknown"
        true_label = record.get("label", record.get("answer", "Unknown"))

        total += 1
        if pred_label == true_label:
            correct += 1
        if true_label in by_label:
            by_label[true_label]["total"] += 1
            if pred_label == true_label:
                by_label[true_label]["correct"] += 1

    model.train()
    return {
        "accuracy": correct / max(total, 1),
        "total": total,
        "by_label": {k: v["correct"] / max(v["total"], 1) for k, v in by_label.items()},
    }


def train_ablation(model, generator, language_source, device, tokenizer,
                   val_chunks, cfg, seed, models_dir, results_dir, phase_number=2):
    """Single-phase ablation training for reasoning."""
    total_steps = cfg.get("total_steps", 5000)
    batch_size = cfg.get("batch_size", 24)
    lm_lr = cfg.get("lm_lr", 3e-6)
    interface_lr = cfg.get("interface_lr", 1e-3)
    warmup_steps = cfg.get("warmup_steps", 100)
    eval_every = cfg.get("eval_every", 200)
    patience_steps = cfg.get("patience_steps", 3000)
    log_every = cfg.get("log_every", 100)
    weight_decay = cfg.get("weight_decay", 0.01)
    known_gate_pos_weight = cfg.get("known_gate_pos_weight", 1.0)

    model.to(device)
    model.train()

    # Set label tokens
    label_token_ids = {}
    for label in LABELS:
        ids = tokenizer.encode(label, add_special_tokens=False)
        label_token_ids[label] = ids[0]
    if hasattr(model, 'set_label_tokens'):
        model.set_label_tokens(label_token_ids)
    elif hasattr(model._base, 'set_label_tokens'):
        model._base.set_label_tokens(label_token_ids)

    # Freeze middle layers
    if hasattr(model._base, 'freeze_middle_layers'):
        model._base.freeze_middle_layers()

    interface_params, llm_params = model.trainable_parameter_groups()

    param_groups = []
    if llm_params and lm_lr > 0:
        param_groups.append({"params": llm_params, "lr": lm_lr, "weight_decay": weight_decay})
    if interface_params:
        param_groups.append({"params": interface_params, "lr": interface_lr, "weight_decay": weight_decay})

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

    ep_layer = model._base.ep_layer

    for step in range(1, total_steps + 1):
        beta = get_beta(phase_number, step, total_steps)
        ep_layer.beta = beta

        batch = generator.next_batch(batch_size)
        batch = move_nli_batch(batch, device)

        with torch.autocast("cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            pw_loss = pw_focus_loss(outputs.logits, batch)

            # Soft answer loss
            oracle_answers = batch.get("_oracle_answers", {})
            soft_loss = ep_layer.soft_answer_loss(oracle_answers)

            # Fact classification loss
            oracle_fact_targets = batch.get("_oracle_fact_targets", {})
            fact_loss = ep_layer.fact_classification_loss(oracle_fact_targets, pos_weight=known_gate_pos_weight)

            # Query classification loss
            query_targets = batch.get("_query_targets", {})
            query_loss = ep_layer.query_classification_loss(query_targets)

            loss = main_loss + pw_loss + 2.0 * soft_loss + 5.0 * fact_loss + 5.0 * query_loss

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % log_every == 0:
            print(f"[step {step}/{total_steps}] loss={loss.item():.4f} main={main_loss.item():.4f} "
                  f"soft={soft_loss.item():.4f} fact={fact_loss.item():.4f} beta={beta:.1f}")
            append_jsonl(results_dir / "train_log.jsonl", {
                "step": step, "loss": loss.item(), "main_loss": main_loss.item(),
                "soft_loss": soft_loss.item(), "fact_loss": fact_loss.item(),
            })

        if step % eval_every == 0:
            ppl = evaluate_perplexity(model, val_chunks[:64], device)
            pw_eval = evaluate_proofwriter(model, tokenizer, device, "validation", max_records=200)

            metric = pw_eval["accuracy"]
            print(f"  eval: ppl={ppl:.2f} pw_acc={metric:.3f} by_label={pw_eval['by_label']}")

            append_jsonl(results_dir / "eval_log.jsonl", {
                "step": step, "ppl": ppl, "pw_accuracy": metric,
                **{f"pw_{k}": v for k, v in pw_eval["by_label"].items()},
            })

            if metric > best_metric:
                best_metric = metric
                model.save_checkpoint(best_path)
                print(f"  New best: {metric:.3f}")

            if patience:
                patience.update(step, pw_accuracy=metric)
                if patience.should_stop():
                    print(f"  Early stopping at step {step}")
                    break
            model.train()

    model.save_checkpoint(models_dir / "ablation_final.pt")
    return best_metric


def main():
    global RESULTS_DIR, PLOT_EVERY
    parser = argparse.ArgumentParser(description="Ablation: reasoning with trainable solver")
    parser.add_argument("--model", choices=["gpt2", "llama", "qwen"], required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, {"seed": args.seed})
    seed = cfg.get("seed", 2026)
    PLOT_EVERY = cfg.get("plot_every", 100)
    paths = cfg.get("paths", {})
    models_dir = Path(paths.get("models_dir", MODELS_ROOT / f"ablation_{args.model}_reasoning"))
    models_dir.mkdir(parents=True, exist_ok=True)

    setup_environment()
    set_global_seed(seed)
    RESULTS_DIR = timestamped_results_dir(f"ablation/{args.model}_reasoning")
    setup_log_tee(RESULTS_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = _get_tokenizer(args.model)
    tok_name = _tokenizer_name(args.model)
    lang_train = load_or_prepare_language_chunks(tokenizer, "train", max_chunks=50_000, tokenizer_name=tok_name)
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256, tokenizer_name=tok_name)

    print(f"\n{'='*70}")
    print(f"ABLATION: {args.model} reasoning with trainable solver")
    print(f"{'='*70}")

    model = _build_model(args.model, cfg)

    phase_cfg = cfg.get("phase2", cfg)  # Use phase2-equivalent (synthetic training)
    target_frac = phase_cfg.get("target_fraction", 0.5)

    generator = CurriculumPWBatchGenerator(
        tokenizer=tokenizer,
        language_chunks=lang_train,
        seed=seed + 1000,
    )
    generator.set_target_fraction(target_frac)

    best = train_ablation(
        model, generator, None, device, tokenizer, lang_val,
        cfg=phase_cfg, seed=seed, models_dir=models_dir, results_dir=RESULTS_DIR,
    )

    # Final evaluation
    print(f"\n{'='*70}")
    print("FINAL EVALUATION")
    print(f"{'='*70}")

    eval_cfg = cfg.get("eval", {})
    n_eval = eval_cfg.get("final_num_examples", 256)

    ppl = evaluate_perplexity(model, lang_val[:256], device)
    print(f"Perplexity: {ppl:.2f}")

    pw_val = evaluate_proofwriter(model, tokenizer, device, "validation", max_records=n_eval)
    print(f"ProofWriter val accuracy: {pw_val['accuracy']:.3f}")
    print(f"  by_label: {pw_val['by_label']}")

    results = {
        "model": args.model,
        "task": "reasoning",
        "ablation": "trainable_solver",
        "perplexity": ppl,
        "pw_accuracy": pw_val["accuracy"],
        "pw_by_label": pw_val["by_label"],
        "solver_param_count": sum(p.numel() for p in model.solver_parameters()),
    }
    results_path = RESULTS_DIR / "final_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")
    plot_training_summary(RESULTS_DIR)


if __name__ == "__main__":
    main()

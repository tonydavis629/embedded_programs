"""Ablation training for arithmetic: full hybrid architecture with trainable solver.

Mirrors scripts/train/qwen_arithmetic/train_qwen_arithmetic.py (and GPT2/Llama
variants) but replaces the compiled solver with a trainable one via ablation
model wrappers. Skips Phase 1 (base LLM pre-training) since that doesn't
involve the solver.

Usage:
    uv run python scripts/ablation/ablation_arithmetic.py --model qwen --config scripts/ablation/configs/ablation_qwen_arithmetic.yaml
    uv run python scripts/ablation/ablation_arithmetic.py --model gpt2 --config scripts/ablation/configs/ablation_gpt2_arithmetic.yaml
    uv run python scripts/ablation/ablation_arithmetic.py --model llama --config scripts/ablation/configs/ablation_llama_arithmetic.yaml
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
from embedded_programs.constants import (
    MODELS_ROOT, SEQ_LEN, DTYPE,
    ENCODER_SUP_WEIGHT, DECODER_SUP_WEIGHT, DETECTOR_SUP_WEIGHT,
    ARITHMETIC_FOCUS_WEIGHT,
)
from embedded_programs.data.arithmetic import (
    ARITH_TRAIN_TEMPLATES, ARITH_NOVEL_TEMPLATES,
    GeneralArithmeticEncoder,
    OUT_WIDTH, MAX_OPERANDS, MAX_DIGITS_PER_OPERAND, MAX_OPS,
)
from embedded_programs.data.arithmetic_wp import (
    SYNTH_TRAIN_TEMPLATES, SYNTH_NOVEL_TEMPLATES,
    SYNTH_MULTI_TRAIN_TEMPLATES, SYNTH_MULTI_NOVEL_TEMPLATES,
    WordArithmeticBatchGenerator,
)
from embedded_programs.data.language import load_or_prepare_language_chunks
from embedded_programs.data.word_problems import load_word_problem_records
from embedded_programs.runtime import set_global_seed, setup_environment
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import arithmetic_focus_loss, append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

from embedded_programs.ablation.models import (
    AblationArithmeticGPT2, AblationArithmeticLlama, AblationArithmeticQwen,
)

EVAL_BATCH_SIZE = 32
INPUT_POS_SIZE = MAX_OPERANDS * MAX_DIGITS_PER_OPERAND
RESULTS_DIR: Path
PLOT_EVERY: int = 100


def move_batch(batch, device):
    return {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()}


def focus_loss(logits, batch):
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = batch["labels"][:, 1:].contiguous()
    target_mask = batch.get("program_mask", torch.zeros_like(batch["labels"]))[:, :-1].bool() & (shift_labels != -100)
    if not target_mask.any():
        return torch.tensor(0.0, device=logits.device)
    token_losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    ).view_as(shift_labels)
    return token_losses[target_mask].mean()


def build_language_only_batch(input_ids, attention_mask, labels):
    batch_size, seq_len = input_ids.shape
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": torch.zeros(batch_size, seq_len, dtype=torch.long),
        "is_general_arithmetic": torch.zeros(batch_size, dtype=torch.bool),
        "input_positions": torch.full((batch_size, INPUT_POS_SIZE), -1, dtype=torch.long),
        "input_abacus": torch.zeros(batch_size, INPUT_POS_SIZE, dtype=torch.long),
        "prediction_positions": torch.full((batch_size, OUT_WIDTH), -1, dtype=torch.long),
        "expression_ops": torch.zeros(batch_size, MAX_OPS, 4, dtype=torch.long),
        "num_operands": torch.zeros(batch_size, dtype=torch.long),
        "num_ops": torch.zeros(batch_size, dtype=torch.long),
    }


def evaluate_perplexity(model, chunks, device):
    model.eval()
    total_loss, total_tokens = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(chunks), EVAL_BATCH_SIZE):
            bc = chunks[start:start + EVAL_BATCH_SIZE]
            batch = build_language_only_batch(bc, torch.ones_like(bc), bc.clone())
            batch = move_batch(batch, device)
            with torch.autocast("cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                outputs = model(batch)
            valid = int((batch["labels"] != -100).sum().item())
            total_loss += float(outputs.loss.item()) * valid
            total_tokens += valid
    model.train()
    return math.exp(total_loss / max(total_tokens, 1))


def evaluate_arithmetic(model, tokenizer, device, num_examples, templates, seed=42):
    """Evaluate raw arithmetic (template-based, no word problems)."""
    model.eval()
    encoder = GeneralArithmeticEncoder(tokenizer)
    rng = random.Random(seed)
    correct, total, digit_correct, digit_total = 0, 0, 0, 0

    for _ in range(num_examples):
        sample = encoder.build_sample(rng, templates=templates, training=False)
        if sample is None:
            continue
        expected = [d for d in sample["output_digits"] if d >= 0]
        first_result = next((p for p in sample["result_positions"] if p >= 0), len(sample["input_ids"]))
        input_ids = torch.tensor(sample["input_ids"][:first_result], dtype=torch.long).unsqueeze(0).to(device)
        attn_mask = torch.ones_like(input_ids)
        prompt_len = first_result

        tokens_per_digit = len(tokenizer.encode(" 0", add_special_tokens=False))
        max_new = len(expected) * tokens_per_digit

        with torch.no_grad(), torch.autocast("cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            generated = model._base.model.generate(
                input_ids,
                attention_mask=attn_mask,
                max_new_tokens=max_new,
                do_sample=False,
            )
        gen_text = tokenizer.decode(generated[0, prompt_len:], skip_special_tokens=True).strip()
        gen_digits = [int(c) for c in gen_text if c.isdigit()][:len(expected)]
        if gen_digits == expected:
            correct += 1
        for g, e in zip(gen_digits, expected):
            digit_total += 1
            if g == e:
                digit_correct += 1
        total += 1

    model.train()
    return {
        "exact_match": correct / max(total, 1),
        "digit_accuracy": digit_correct / max(digit_total, 1),
    }


def _build_model(model_name: str, cfg: dict):
    """Instantiate the ablation model for the given model name."""
    if model_name == "gpt2":
        early = cfg.get("early_layer", 4)
        late = cfg.get("late_layer", 10)
        return AblationArithmeticGPT2(early_layer=early, late_layer=late)
    elif model_name == "llama":
        enc = cfg.get("encoder_layer", 4)
        dec = cfg.get("decoder_layer", 15)
        return AblationArithmeticLlama(encoder_layer=enc, decoder_layer=dec)
    elif model_name == "qwen":
        enc = cfg.get("encoder_layer", 5)
        dec = cfg.get("decoder_layer", 25)
        return AblationArithmeticQwen(encoder_layer=enc, decoder_layer=dec)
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


def train_ablation(model, batch_gen, device, tokenizer, val_chunks, cfg, seed,
                   digit_token_ids, models_dir, results_dir):
    """Single-phase ablation training (mirrors Phase 2 of hybrid training)."""
    total_steps = cfg.get("total_steps", 5000)
    batch_size = cfg.get("batch_size", 24)
    lm_lr = cfg.get("lm_lr", 3e-6)
    interface_lr = cfg.get("interface_lr", 3e-4)
    warmup_steps = cfg.get("warmup_steps", 300)
    eval_every = cfg.get("eval_every", 300)
    patience_steps = cfg.get("patience_steps", 3000)
    log_every = cfg.get("log_every", 100)
    weight_decay = cfg.get("weight_decay", 0.01)

    model.to(device)
    model.train()

    # Set digit token IDs for logit boost
    if hasattr(model, 'set_digit_token_ids'):
        model.set_digit_token_ids(digit_token_ids)
    elif hasattr(model, '_base') and hasattr(model._base, 'set_digit_token_ids'):
        model._base.set_digit_token_ids(digit_token_ids)

    # Parameter groups: interface + solver params at higher LR, base LLM at lower LR
    interface_params, base_params = model.trainable_parameter_groups()

    param_groups = []
    if base_params and lm_lr > 0:
        param_groups.append({"params": base_params, "lr": lm_lr, "weight_decay": weight_decay})
    if interface_params:
        param_groups.append({"params": interface_params, "lr": interface_lr, "weight_decay": weight_decay})
    if not param_groups:
        param_groups.append({"params": list(model.parameters()), "lr": interface_lr})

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
    print(f"Total trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    for step in range(1, total_steps + 1):
        batch = batch_gen.next_batch(batch_size)
        batch = move_batch(batch, device)

        with torch.autocast("cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            foc = focus_loss(outputs.logits, batch)
            loss = main_loss + ARITHMETIC_FOCUS_WEIGHT * foc

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if step % log_every == 0:
            print(f"[step {step}/{total_steps}] loss={loss.item():.4f} main={main_loss.item():.4f} focus={foc.item():.4f} lr={scheduler.get_last_lr()[0]:.2e}")
            append_jsonl(results_dir / "train_log.jsonl", {
                "step": step, "loss": loss.item(), "main_loss": main_loss.item(),
                "focus_loss": foc.item(),
            })

        if step % eval_every == 0:
            ppl = evaluate_perplexity(model, val_chunks[:64], device)
            arith = evaluate_arithmetic(model, tokenizer, device, 32, ARITH_TRAIN_TEMPLATES, seed=seed + step)
            arith_novel = evaluate_arithmetic(model, tokenizer, device, 32, ARITH_NOVEL_TEMPLATES, seed=seed + step + 1)

            metric = arith_novel["exact_match"]
            print(f"  eval: ppl={ppl:.2f} arith_train={arith['exact_match']:.3f} arith_novel={arith_novel['exact_match']:.3f}")

            append_jsonl(results_dir / "eval_log.jsonl", {
                "step": step, "ppl": ppl,
                "arith_train_exact": arith["exact_match"],
                "arith_novel_exact": arith_novel["exact_match"],
            })

            if metric > best_metric:
                best_metric = metric
                model.save_checkpoint(best_path)
                print(f"  New best: {metric:.3f} -> {best_path}")

            if patience:
                patience.update(step, arith_novel_exact=arith_novel["exact_match"])
                if patience.should_stop():
                    print(f"  Early stopping at step {step}")
                    break

            model.train()

    model.save_checkpoint(models_dir / "ablation_final.pt")
    return best_metric


def main():
    global RESULTS_DIR, PLOT_EVERY
    parser = argparse.ArgumentParser(description="Ablation: arithmetic with trainable solver")
    parser.add_argument("--model", choices=["gpt2", "llama", "qwen"], required=True)
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, {"seed": args.seed})
    seed = cfg.get("seed", 2026)
    PLOT_EVERY = cfg.get("plot_every", 100)
    paths = cfg.get("paths", {})
    models_dir = Path(paths.get("models_dir", MODELS_ROOT / f"ablation_{args.model}_arithmetic"))
    models_dir.mkdir(parents=True, exist_ok=True)

    setup_environment()
    set_global_seed(seed)
    RESULTS_DIR = timestamped_results_dir(f"ablation/{args.model}_arithmetic")
    setup_log_tee(RESULTS_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = _get_tokenizer(args.model)
    digit_token_ids = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]

    tok_name = _tokenizer_name(args.model)
    lang_train = load_or_prepare_language_chunks(tokenizer, "train", max_chunks=50_000, tokenizer_name=tok_name)
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256, tokenizer_name=tok_name)

    print(f"\n{'='*70}")
    print(f"ABLATION: {args.model} arithmetic with trainable solver")
    print(f"{'='*70}")

    model = _build_model(args.model, cfg)

    phase_cfg = cfg.get("phase2", cfg)  # Use phase2-equivalent config
    arith_frac = phase_cfg.get("arith_fraction", 0.5)
    batch_gen = WordArithmeticBatchGenerator(
        tokenizer, lang_train, arith_frac, 0.0, seed + 1000,
    )

    best = train_ablation(
        model, batch_gen, device, tokenizer, lang_val,
        cfg=phase_cfg, seed=seed, digit_token_ids=digit_token_ids,
        models_dir=models_dir, results_dir=RESULTS_DIR,
    )

    # Final evaluation
    print(f"\n{'='*70}")
    print("FINAL EVALUATION")
    print(f"{'='*70}")

    eval_cfg = cfg.get("eval", {})
    n_eval = eval_cfg.get("final_num_examples", 256)

    ppl = evaluate_perplexity(model, lang_val[:256], device)
    arith_train = evaluate_arithmetic(model, tokenizer, device, n_eval, ARITH_TRAIN_TEMPLATES, seed=6666)
    arith_novel = evaluate_arithmetic(model, tokenizer, device, n_eval, ARITH_NOVEL_TEMPLATES, seed=6667)

    print(f"Perplexity: {ppl:.2f}")
    print(f"arith_train: exact={arith_train['exact_match']:.3f}")
    print(f"arith_novel: exact={arith_novel['exact_match']:.3f}")

    results = {
        "model": args.model,
        "task": "arithmetic",
        "ablation": "trainable_solver",
        "perplexity": ppl,
        "arith_train_exact": arith_train["exact_match"],
        "arith_novel_exact": arith_novel["exact_match"],
        "arith_train_digit": arith_train["digit_accuracy"],
        "arith_novel_digit": arith_novel["digit_accuracy"],
        "solver_param_count": sum(p.numel() for p in model.solver_parameters()),
    }
    results_path = RESULTS_DIR / "final_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")
    plot_training_summary(RESULTS_DIR)


if __name__ == "__main__":
    main()

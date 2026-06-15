"""Benchmark: pure-LLM baseline on arithmetic task.

Trains a baseline model (GPT-2 / Llama / Qwen) on the same data distribution
and phase structure as the hybrid arithmetic training, but without any symbolic
solver.  Produces pretrained + finetuned eval results for fair comparison.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from embedded_programs.config_loader import load_config
from embedded_programs.constants import DTYPE, SEQ_LEN
from embedded_programs.data.arithmetic import (
    ARITH_TRAIN_TEMPLATES,
    ARITH_NOVEL_TEMPLATES,
)
from embedded_programs.data.arithmetic_wp import (
    SYNTH_TRAIN_TEMPLATES,
    SYNTH_NOVEL_TEMPLATES,
    SYNTH_MULTI_TRAIN_TEMPLATES,
    SYNTH_MULTI_NOVEL_TEMPLATES,
    WordArithmeticBatchGenerator,
)
from embedded_programs.data.language import load_or_prepare_language_chunks
from embedded_programs.data.word_problems import load_word_problem_records
from embedded_programs.evaluation_arithmetic import (
    evaluate_arithmetic,
    evaluate_word_problems,
    evaluate_multi_op_word_problems,
    evaluate_asdiv,
    evaluate_perplexity,
    move_batch,
)
from embedded_programs.models.baseline import load_baseline
from embedded_programs.runtime import setup_environment, set_global_seed
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

RESULTS_DIR: Path
PLOT_EVERY: int = 200


def run_eval(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    val_chunks: torch.Tensor,
    num_examples: int,
    asdiv_records: list | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full arithmetic evaluation suite."""
    metrics: dict[str, Any] = {}

    # Regular arithmetic
    arith_train = evaluate_arithmetic(model, tokenizer, device, num_examples, ARITH_TRAIN_TEMPLATES, seed)
    arith_novel = evaluate_arithmetic(model, tokenizer, device, num_examples, ARITH_NOVEL_TEMPLATES, seed)
    metrics["arith_exact"] = arith_train["exact_match"]
    metrics["arith_digit"] = arith_train["digit_accuracy"]
    metrics["arith_novel_exact"] = arith_novel["exact_match"]
    metrics["arith_novel_digit"] = arith_novel["digit_accuracy"]

    # Synthetic word problems
    synth_train = evaluate_word_problems(model, tokenizer, device, num_examples, SYNTH_TRAIN_TEMPLATES, seed)
    synth_novel = evaluate_word_problems(model, tokenizer, device, num_examples, SYNTH_NOVEL_TEMPLATES, seed)
    metrics["synth_train_exact"] = synth_train["exact_match"]
    metrics["synth_train_digit"] = synth_train["digit_accuracy"]
    metrics["synth_novel_exact"] = synth_novel["exact_match"]
    metrics["synth_novel_digit"] = synth_novel["digit_accuracy"]

    # Multi-op word problems
    multi_train = evaluate_multi_op_word_problems(
        model, tokenizer, device, num_examples, SYNTH_MULTI_TRAIN_TEMPLATES, seed,
    )
    multi_novel = evaluate_multi_op_word_problems(
        model, tokenizer, device, num_examples, SYNTH_MULTI_NOVEL_TEMPLATES, seed,
    )
    metrics["multi_op_train_exact"] = multi_train["exact_match"]
    metrics["multi_op_novel_exact"] = multi_novel["exact_match"]

    # ASDIV real word problems
    if asdiv_records:
        asdiv = evaluate_asdiv(model, tokenizer, device, num_examples, asdiv_records, seed)
        metrics["asdiv_val_exact"] = asdiv["exact_match"]
        metrics["asdiv_val_digit"] = asdiv["digit_accuracy"]

    # Perplexity
    metrics["ppl"] = evaluate_perplexity(model, val_chunks, device)

    return metrics


def train_phase(
    model: nn.Module,
    batch_gen: WordArithmeticBatchGenerator,
    device: torch.device,
    tokenizer,
    val_chunks: torch.Tensor,
    phase_cfg: dict,
    phase_name: str,
    seed: int,
    asdiv_records: list | None = None,
    grad_accum: int = 1,
) -> None:
    """Train one phase with standard CE loss, all params trainable."""
    total_steps = phase_cfg["total_steps"]
    batch_size = phase_cfg["batch_size"]
    lr = phase_cfg["lr"]
    warmup_steps = phase_cfg.get("warmup_steps", 100)
    eval_every = phase_cfg.get("eval_every", 200)
    eval_examples = phase_cfg.get("eval_examples", 32)
    log_every = phase_cfg.get("log_every", 50)
    weight_decay = phase_cfg.get("weight_decay", 0.01)

    model.to(device)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"{phase_name}: {sum(p.numel() for p in trainable):,} trainable params, lr={lr}")

    optimizer = AdamW(trainable, lr=lr, weight_decay=weight_decay)

    def lr_schedule(step: int) -> float:
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_schedule)

    metrics_path = RESULTS_DIR / phase_name / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path = RESULTS_DIR / phase_name / "eval_probe.jsonl"

    patience = PatienceTracker(
        patience_steps=phase_cfg.get("patience_steps", total_steps),
        eval_every=eval_every,
    )

    optimizer.zero_grad(set_to_none=True)
    for step in range(1, total_steps + 1):
        batch = move_batch(batch_gen.next_batch(batch_size), device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            loss = outputs.loss / grad_accum

        loss.backward()

        if step % grad_accum == 0:
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if step % log_every == 0:
            append_jsonl(metrics_path, {
                "step": step,
                "loss": float(outputs.loss.item()),
                "lr": optimizer.param_groups[0]["lr"],
            })

        if step % eval_every == 0:
            metrics = run_eval(model, tokenizer, device, val_chunks, eval_examples,
                               asdiv_records=asdiv_records)
            metrics["step"] = step
            append_jsonl(eval_path, metrics)
            print(f"  [{phase_name} step {step}] "
                  f"arith={metrics['arith_exact']:.3f} "
                  f"synth_train={metrics['synth_train_exact']:.3f} "
                  f"synth_novel={metrics['synth_novel_exact']:.3f} "
                  f"ppl={metrics['ppl']:.1f}")
            model.train()

            if patience.update(step, synth_novel_exact=metrics["synth_novel_exact"]):
                if patience.should_stop():
                    print(f"  [{phase_name}] Early stop at step {step}")
                    break

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)


def main():
    setup_environment()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gpt2", "llama", "qwen"], required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "scripts/benchmark/configs/benchmark_arithmetic.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed or cfg.get("seed", 2026)
    set_global_seed(seed)

    global RESULTS_DIR, PLOT_EVERY
    RESULTS_DIR = timestamped_results_dir(f"benchmark/{args.model}_arithmetic")
    PLOT_EVERY = cfg.get("plot_every", 200)
    setup_log_tee(RESULTS_DIR)
    print(f"Benchmark arithmetic: model={args.model}, results={RESULTS_DIR}")

    # Load model and tokenizer — uses the same tokenizer as hybrid training
    model, tokenizer, info = load_baseline(args.model, task="arithmetic")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Per-model batch adjustments
    model_cfg = cfg.get("models", {}).get(args.model, {})
    bs_mult = model_cfg.get("batch_size_multiplier", 1.0)
    grad_accum = model_cfg.get("grad_accum", 1)

    # Load language chunks with same tokenizer_name as hybrid training
    lang_train = load_or_prepare_language_chunks(
        tokenizer, "train",
        max_chunks=info["max_train_chunks"],
        tokenizer_name=info["lang_tokenizer_name"],
    )
    lang_val = load_or_prepare_language_chunks(
        tokenizer, "validation", max_chunks=256,
        tokenizer_name=info["lang_tokenizer_name"],
    )

    # Load ASDIV records for real word problem eval
    try:
        asdiv_records = load_word_problem_records("asdiv", split="validation")
    except Exception:
        asdiv_records = None
        print("Warning: Could not load ASDIV records, skipping ASDIV eval")

    # All params trainable for baseline
    for p in model.parameters():
        p.requires_grad = True

    # ---- Pre-training eval ----
    model.to(device)
    print("Running pretrained eval...")
    pretrained_metrics = run_eval(
        model, tokenizer, device, lang_val,
        cfg["eval"]["final_num_examples"],
        asdiv_records=asdiv_records,
    )
    with open(RESULTS_DIR / "pretrained_eval.json", "w") as f:
        json.dump(pretrained_metrics, f, indent=2)
    print(f"Pretrained: arith={pretrained_metrics['arith_exact']:.3f}, "
          f"synth_novel={pretrained_metrics['synth_novel_exact']:.3f}, "
          f"ppl={pretrained_metrics['ppl']:.1f}")

    # ---- Phase 1: Basic arithmetic ----
    if "phase1" in cfg:
        phase_cfg = dict(cfg["phase1"])
        phase_cfg["batch_size"] = max(1, int(phase_cfg["batch_size"] * bs_mult))
        batch_gen = WordArithmeticBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            arith_fraction=phase_cfg.get("arith_fraction", 0.20),
            synth_fraction=0.0,
            seed=seed,
        )
        batch_gen.set_synth_probability(0.0)
        batch_gen.set_multi_op_fraction(0.0)
        batch_gen.set_asdiv_fraction(0.0)
        train_phase(model, batch_gen, device, tokenizer, lang_val,
                     phase_cfg, "phase1", seed, asdiv_records, grad_accum)

    # ---- Phase 2: More arithmetic ----
    if "phase2" in cfg:
        phase_cfg = dict(cfg["phase2"])
        phase_cfg["batch_size"] = max(1, int(phase_cfg["batch_size"] * bs_mult))
        batch_gen = WordArithmeticBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            arith_fraction=phase_cfg.get("arith_fraction", 0.50),
            synth_fraction=0.0,
            seed=seed + 1,
        )
        batch_gen.set_synth_probability(0.0)
        batch_gen.set_multi_op_fraction(0.0)
        batch_gen.set_asdiv_fraction(0.0)
        train_phase(model, batch_gen, device, tokenizer, lang_val,
                     phase_cfg, "phase2", seed, asdiv_records, grad_accum)

    # ---- Phase 3: Word problems + curriculum ----
    if "phase3" in cfg:
        phase_cfg = dict(cfg["phase3"])
        phase_cfg["batch_size"] = max(1, int(phase_cfg["batch_size"] * bs_mult))
        synth_frac = phase_cfg.get("synth_fraction", 0.30)
        batch_gen = WordArithmeticBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            arith_fraction=phase_cfg.get("arith_fraction", 0.20),
            synth_fraction=synth_frac,
            seed=seed + 2,
        )
        batch_gen.set_synth_probability(synth_frac)
        batch_gen.set_multi_op_fraction(0.0)
        batch_gen.set_asdiv_fraction(0.0)

        # Curriculum: gradually ramp up WP and multi-op fractions
        cur = phase_cfg.get("curriculum", {})
        total_steps = phase_cfg["total_steps"]
        batch_size = phase_cfg["batch_size"]
        lr = phase_cfg["lr"]
        warmup_steps = phase_cfg.get("warmup_steps", 100)
        eval_every = phase_cfg.get("eval_every", 200)
        eval_examples = phase_cfg.get("eval_examples", 32)
        log_every = phase_cfg.get("log_every", 50)
        weight_decay = phase_cfg.get("weight_decay", 0.01)

        model.to(device)
        model.train()
        trainable = [p for p in model.parameters() if p.requires_grad]

        optimizer = AdamW(trainable, lr=lr, weight_decay=weight_decay)

        def lr_schedule(step: int) -> float:
            if step < warmup_steps:
                return step / max(warmup_steps, 1)
            progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_schedule)

        metrics_path = RESULTS_DIR / "phase3" / "train_metrics.jsonl"
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        eval_path = RESULTS_DIR / "phase3" / "eval_probe.jsonl"

        patience = PatienceTracker(
            patience_steps=phase_cfg.get("patience_steps", total_steps),
            eval_every=eval_every,
        )

        synth_ramp_start = cur.get("synth_ramp_start", 500)
        synth_ramp_end = cur.get("synth_ramp_end", 1000)
        multi_op_from = cur.get("multi_op_from", 1500)
        multi_op_ramp_steps = cur.get("multi_op_ramp_steps", 500)
        asdiv_from = cur.get("asdiv_from", 3500)
        asdiv_ramp_steps = cur.get("asdiv_ramp_steps", 500)

        optimizer.zero_grad(set_to_none=True)
        for step in range(1, total_steps + 1):
            # Curriculum: ramp synth fraction
            if step < synth_ramp_start:
                batch_gen.set_synth_probability(0.0)
            elif step < synth_ramp_end:
                frac = synth_frac * (step - synth_ramp_start) / max(synth_ramp_end - synth_ramp_start, 1)
                batch_gen.set_synth_probability(frac)
            else:
                batch_gen.set_synth_probability(synth_frac)

            # Curriculum: ramp multi-op
            if step >= multi_op_from:
                mf = min(0.30, 0.30 * (step - multi_op_from) / max(multi_op_ramp_steps, 1))
                batch_gen.set_multi_op_fraction(mf)

            # Curriculum: ramp ASDIV
            if asdiv_records and step >= asdiv_from:
                af = min(0.30, 0.30 * (step - asdiv_from) / max(asdiv_ramp_steps, 1))
                batch_gen.set_asdiv_fraction(af)

            batch = move_batch(batch_gen.next_batch(batch_size), device)
            with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                outputs = model(batch)
                loss = outputs.loss / grad_accum

            loss.backward()

            if step % grad_accum == 0:
                nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % log_every == 0:
                append_jsonl(metrics_path, {
                    "step": step,
                    "loss": float(outputs.loss.item()),
                    "lr": optimizer.param_groups[0]["lr"],
                })

            if step % eval_every == 0:
                metrics = run_eval(model, tokenizer, device, lang_val, eval_examples,
                                   asdiv_records=asdiv_records)
                metrics["step"] = step
                append_jsonl(eval_path, metrics)
                print(f"  [phase3 step {step}] "
                      f"arith={metrics['arith_exact']:.3f} "
                      f"synth_train={metrics['synth_train_exact']:.3f} "
                      f"synth_novel={metrics['synth_novel_exact']:.3f} "
                      f"ppl={metrics['ppl']:.1f}")
                model.train()

                if patience.update(step, synth_novel_exact=metrics["synth_novel_exact"]):
                    if patience.should_stop():
                        print(f"  [phase3] Early stop at step {step}")
                        break

            if step % PLOT_EVERY == 0:
                plot_training_summary(RESULTS_DIR)

    # ---- Final evaluation ----
    print("Running final evaluation...")
    final_metrics = run_eval(
        model, tokenizer, device, lang_val,
        cfg["eval"]["final_num_examples"],
        asdiv_records=asdiv_records,
    )
    with open(RESULTS_DIR / "training_results.json", "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"Final: arith={final_metrics['arith_exact']:.3f}, "
          f"synth_novel={final_metrics['synth_novel_exact']:.3f}, "
          f"ppl={final_metrics['ppl']:.1f}")

    # Save checkpoint
    model.save_checkpoint(RESULTS_DIR / "final_model.pt")

    # Final plots
    plot_training_summary(RESULTS_DIR)
    print(f"Done. Results: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

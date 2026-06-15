"""Benchmark: pure-LLM baseline on physics task.

Trains a baseline model (GPT-2 / Llama / Qwen) on the same data distribution
and phase structure as the hybrid physics training, but without any symbolic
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

import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from embedded_programs.compiled_models.physics.physics import SCI_EQ_TYPES, EQ_NAMES
from embedded_programs.compiled_models.physics.gpt2_physics_program import SIMPLE_EQ_TYPES
from embedded_programs.config_loader import load_config
from embedded_programs.constants import DTYPE, SEQ_LEN
from embedded_programs.data.language import load_or_prepare_language_chunks, LanguageBatchSource
from embedded_programs.data.physics import (
    PhysicsDataEncoder,
    TRAIN_TEMPLATES,
    NOVEL_TEMPLATES,
    SYNTH_TRAIN_TEMPLATES,
    SYNTH_NOVEL_TEMPLATES,
    collate_sci_examples,
    build_sci_language_example,
    move_batch,
    evaluate_physics_sci,
)
from embedded_programs.models.baseline import load_baseline
from embedded_programs.runtime import setup_environment, set_global_seed
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

EVAL_EQ_TYPES = SCI_EQ_TYPES
SCI_SIMPLE_EQ_TYPES = [eq for eq in SIMPLE_EQ_TYPES if eq in SCI_EQ_TYPES]

RESULTS_DIR: Path
PLOT_EVERY: int = 100


class BaselineSciFilteredBatchGenerator:
    """Batch generator for sci-format physics examples.

    Same data distribution as SciFilteredBatchGenerator from the hybrid training
    script, using the same PhysicsDataEncoder and language chunk mixing.
    """

    def __init__(
        self,
        tokenizer,
        language_chunks: torch.Tensor,
        target_fraction: float,
        seed: int,
        allowed_eq_types: list[int] | None = None,
        synth_fraction: float = 0.0,
    ):
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.rng = random.Random(seed)
        self.tokenizer = tokenizer
        self.encoder = PhysicsDataEncoder(tokenizer)
        self.allowed_eq_types = allowed_eq_types
        self.synth_fraction = synth_fraction
        probe = [
            sum(self.encoder.build_sample_sci(random.Random(seed + i))["attention_mask"])
            for i in range(64)
        ]
        avg_tokens = int(np.mean(probe))
        numerator = target_fraction * SEQ_LEN
        denominator = avg_tokens + target_fraction * (SEQ_LEN - avg_tokens)
        self.prob = max(0.0, min(1.0, numerator / denominator))

    def _pick_eq_type(self) -> int:
        if self.allowed_eq_types:
            return self.rng.choice(self.allowed_eq_types)
        return self.rng.choice(SCI_EQ_TYPES)

    def next_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        examples = []
        for _ in range(batch_size):
            if self.rng.random() < self.prob:
                eq = self._pick_eq_type()
                use_synth = self.synth_fraction > 0 and self.rng.random() < self.synth_fraction
                tpls = SYNTH_TRAIN_TEMPLATES if use_synth else None
                examples.append(self.encoder.build_sample_sci(
                    self.rng, eq_type=eq, templates=tpls, training=True,
                ))
            else:
                examples.append(build_sci_language_example(self.language_source.next_chunk()))
        return collate_sci_examples(examples)


@torch.no_grad()
def evaluate_perplexity(model: nn.Module, chunks: torch.Tensor, device: torch.device) -> float:
    from embedded_programs.data.physics import build_sci_language_example, collate_sci_examples, EVAL_BATCH_SIZE
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(chunks), EVAL_BATCH_SIZE):
        bc = chunks[start:start + EVAL_BATCH_SIZE]
        examples = [build_sci_language_example(bc[i]) for i in range(bc.shape[0])]
        batch = collate_sci_examples(examples)
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
        valid = int((batch["labels"] != -100).sum().item())
        total_loss += float(outputs.loss.item()) * valid
        total_tokens += valid
    return math.exp(total_loss / max(total_tokens, 1))


def run_eval(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    val_chunks: torch.Tensor,
    num_examples: int,
    eval_eq_types: list[int] | None = None,
    eval_wp: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Run physics evaluation on all equation types."""
    metrics: dict[str, Any] = {}
    eq_types = eval_eq_types or EVAL_EQ_TYPES

    exact_scores = []
    for eq in eq_types:
        result = evaluate_physics_sci(model, tokenizer, device, num_examples, eq, seed)
        key = f"eq{eq}_exact"
        metrics[key] = result["exact_match"]
        exact_scores.append(result["exact_match"])

    metrics["avg_exact_match"] = sum(exact_scores) / max(len(exact_scores), 1)

    if eval_wp:
        synth_scores = []
        for eq in eq_types:
            result = evaluate_physics_sci(
                model, tokenizer, device, num_examples, eq, seed,
                templates=SYNTH_TRAIN_TEMPLATES,
            )
            key = f"eq{eq}_synth_exact"
            metrics[key] = result["exact_match"]
            synth_scores.append(result["exact_match"])
        metrics["synth_avg_exact_match"] = sum(synth_scores) / max(len(synth_scores), 1)

        novel_scores = []
        for eq in eq_types:
            result = evaluate_physics_sci(
                model, tokenizer, device, num_examples, eq, seed,
                templates=NOVEL_TEMPLATES,
            )
            key = f"eq{eq}_novel_exact"
            metrics[key] = result["exact_match"]
            novel_scores.append(result["exact_match"])
        metrics["novel_avg_exact_match"] = sum(novel_scores) / max(len(novel_scores), 1)

    metrics["ppl"] = evaluate_perplexity(model, val_chunks, device)
    return metrics


def train_phase(
    model: nn.Module,
    generator: BaselineSciFilteredBatchGenerator,
    device: torch.device,
    tokenizer,
    val_chunks: torch.Tensor,
    phase_cfg: dict,
    phase_name: str,
    eval_eq_types: list[int] | None = None,
    eval_wp: bool = False,
    grad_accum: int = 1,
) -> None:
    """Train one phase with standard CE loss."""
    total_steps = phase_cfg["total_steps"]
    batch_size = phase_cfg["batch_size"]
    lr = phase_cfg["lr"]
    warmup_steps = phase_cfg.get("warmup_steps", 100)
    eval_every = phase_cfg.get("eval_every", 300)
    eval_examples = phase_cfg.get("eval_examples", 8)
    log_every = phase_cfg.get("log_every", 100)
    weight_decay = phase_cfg.get("weight_decay", 0.05)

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

    optimizer.zero_grad(set_to_none=True)
    for step in range(1, total_steps + 1):
        batch = move_batch(generator.next_batch(batch_size), device)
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
                               eval_eq_types=eval_eq_types, eval_wp=eval_wp)
            metrics["step"] = step
            append_jsonl(eval_path, metrics)
            print(f"  [{phase_name} step {step}] "
                  f"avg_exact={metrics['avg_exact_match']:.3f} "
                  f"ppl={metrics['ppl']:.1f}")
            model.train()

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)


def main():
    setup_environment()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gpt2", "llama", "qwen"], required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "scripts/benchmark/configs/benchmark_physics.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed or cfg.get("seed", 2026)
    set_global_seed(seed)

    global RESULTS_DIR, PLOT_EVERY
    RESULTS_DIR = timestamped_results_dir(f"benchmark/{args.model}_physics")
    PLOT_EVERY = cfg.get("plot_every", 100)
    setup_log_tee(RESULTS_DIR)
    print(f"Benchmark physics: model={args.model}, results={RESULTS_DIR}")

    model, tokenizer, info = load_baseline(args.model, task="physics")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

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

    for p in model.parameters():
        p.requires_grad = True

    # ---- Pre-training eval ----
    model.to(device)
    print("Running pretrained eval...")
    pretrained_metrics = run_eval(
        model, tokenizer, device, lang_val,
        cfg["eval"]["final_num_examples"],
        eval_wp=True,
    )
    with open(RESULTS_DIR / "pretrained_eval.json", "w") as f:
        json.dump(pretrained_metrics, f, indent=2)
    print(f"Pretrained: avg_exact={pretrained_metrics['avg_exact_match']:.3f}, "
          f"ppl={pretrained_metrics['ppl']:.1f}")

    # ---- Phase 1: Baseline LM + physics (no solver) ----
    if "phase1" in cfg:
        pcfg = dict(cfg["phase1"])
        pcfg["batch_size"] = max(1, int(pcfg["batch_size"] * bs_mult))
        gen = BaselineSciFilteredBatchGenerator(
            tokenizer, lang_train, pcfg["physics_fraction"], seed,
        )
        train_phase(model, gen, device, tokenizer, lang_val, pcfg, "phase1",
                     grad_accum=grad_accum)

    # ---- Phase 2: Simple equations ----
    if "phase2" in cfg:
        pcfg = dict(cfg["phase2"])
        pcfg["batch_size"] = max(1, int(pcfg["batch_size"] * bs_mult))
        allowed = SCI_SIMPLE_EQ_TYPES if pcfg.get("equations") == "simple" else None
        gen = BaselineSciFilteredBatchGenerator(
            tokenizer, lang_train, pcfg["physics_fraction"], seed + 1,
            allowed_eq_types=allowed,
        )
        train_phase(model, gen, device, tokenizer, lang_val, pcfg, "phase2",
                     eval_eq_types=allowed, grad_accum=grad_accum)

    # ---- Phase 3: All equations ----
    if "phase3" in cfg:
        pcfg = dict(cfg["phase3"])
        pcfg["batch_size"] = max(1, int(pcfg["batch_size"] * bs_mult))
        gen = BaselineSciFilteredBatchGenerator(
            tokenizer, lang_train, pcfg["physics_fraction"], seed + 2,
        )
        train_phase(model, gen, device, tokenizer, lang_val, pcfg, "phase3",
                     grad_accum=grad_accum)

    # ---- Phase 4: WP ramp-in ----
    if "phase4" in cfg:
        pcfg = dict(cfg["phase4"])
        pcfg["batch_size"] = max(1, int(pcfg["batch_size"] * bs_mult))
        ramp_stages = pcfg.get("ramp_stages", 5)
        wp_start = pcfg.get("synth_fraction_start", 0.0)
        wp_end = pcfg.get("synth_fraction_end", 0.5)
        steps_per_stage = pcfg["total_steps"] // max(ramp_stages, 1)

        for stage_idx in range(ramp_stages):
            frac = wp_start + (wp_end - wp_start) * (stage_idx + 1) / ramp_stages
            gen = BaselineSciFilteredBatchGenerator(
                tokenizer, lang_train, pcfg["physics_fraction"], seed + 3 + stage_idx,
                synth_fraction=frac,
            )
            stage_cfg = dict(pcfg)
            stage_cfg["total_steps"] = steps_per_stage
            train_phase(model, gen, device, tokenizer, lang_val, stage_cfg,
                         f"phase4_stage{stage_idx}", eval_wp=True, grad_accum=grad_accum)

    # ---- Phase 5: Real WP ramp-in ----
    if "phase5" in cfg:
        pcfg = dict(cfg["phase5"])
        pcfg["batch_size"] = max(1, int(pcfg["batch_size"] * bs_mult))
        gen = BaselineSciFilteredBatchGenerator(
            tokenizer, lang_train, pcfg["physics_fraction"], seed + 10,
            synth_fraction=pcfg.get("synth_fraction", 0.30),
        )
        train_phase(model, gen, device, tokenizer, lang_val, pcfg, "phase5",
                     eval_wp=True, grad_accum=grad_accum)

    # ---- Final evaluation ----
    print("Running final evaluation...")
    final_metrics = run_eval(
        model, tokenizer, device, lang_val,
        cfg["eval"]["final_num_examples"],
        eval_wp=True,
    )
    with open(RESULTS_DIR / "training_results.json", "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"Final: avg_exact={final_metrics['avg_exact_match']:.3f}, ppl={final_metrics['ppl']:.1f}")

    model.save_checkpoint(RESULTS_DIR / "final_model.pt")
    plot_training_summary(RESULTS_DIR)
    print(f"Done. Results: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

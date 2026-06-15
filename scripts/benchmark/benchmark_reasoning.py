"""Benchmark: pure-LLM baseline on reasoning (ProofWriter) task.

Trains a baseline model (GPT-2 / Llama / Qwen) on the same data distribution
and phase structure as the hybrid horn clause training, but without any symbolic
solver.  Produces pretrained + finetuned eval results for fair comparison.

Phase structure (matches updated train_qwen_horn_clause.py):
  Phase 1: WikiText + real ProofWriter NLI
  Phase 2: 100% synthetic with curriculum (depth/rule/entity/distractor ramp)
  Phase 3: Real data ramp-in (synthetic 100% → 30%)
  Phase 4: Mostly real (synthetic 30% → 10%)
  Phase 5: Self-supervised on 100% real ProofWriter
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
from embedded_programs.constants import DTYPE
from embedded_programs.data.language import load_or_prepare_language_chunks, LanguageBatchSource
from embedded_programs.data.nli import move_nli_batch
from embedded_programs.data.proofwriter_curriculum import (
    CurriculumPWBatchGenerator,
    build_language_only_batch,
    pw_focus_loss,
)
from embedded_programs.evaluation_reasoning import (
    evaluate_perplexity,
    evaluate_proofwriter,
    evaluate_synthetic,
    maybe_empty_cache,
)
from embedded_programs.models.baseline import load_baseline
from embedded_programs.runtime import setup_environment, set_global_seed
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

RESULTS_DIR: Path
PLOT_EVERY: int = 100


def run_eval(
    model: nn.Module,
    tokenizer,
    device: torch.device,
    val_chunks: torch.Tensor,
    num_examples: int = 256,
    val_probe_records: int = 5000,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full reasoning evaluation suite."""
    metrics: dict[str, Any] = {}

    # ProofWriter real data
    pw_val = evaluate_proofwriter(model, tokenizer, device, "validation", max_records=val_probe_records)
    metrics["accuracy"] = pw_val["accuracy"]
    metrics["solver_accuracy"] = pw_val["solver_accuracy"]
    metrics["extraction_accuracy"] = pw_val["extraction_accuracy"]

    # Per-label accuracy
    for label, stats in pw_val.get("by_label", {}).items():
        metrics[f"{label.lower()[:3]}_acc"] = stats["accuracy"]

    # Synthetic eval
    synth = evaluate_synthetic(model, tokenizer, device, max_records=1000, max_depth=3)
    metrics["synth_accuracy"] = synth["accuracy"]
    metrics["synth_extraction_accuracy"] = synth["extraction_accuracy"]

    # Perplexity
    metrics["ppl"] = evaluate_perplexity(model, val_chunks, device)

    return metrics


def _apply_baseline_curriculum(
    step: int,
    total_steps: int,
    generator: CurriculumPWBatchGenerator,
    curriculum: dict[str, Any],
) -> None:
    """Apply step-dependent curriculum controls — same logic as hybrid training."""
    def _ramp(start_val: float, end_val: float, ramp_start: int, ramp_end: int) -> float:
        if step < ramp_start:
            return start_val
        if step >= ramp_end:
            return end_val
        progress = (step - ramp_start) / max(ramp_end - ramp_start, 1)
        return start_val + (end_val - start_val) * progress

    # Rule count ramp
    max_rules_start = curriculum.get("max_rules_start")
    max_rules_end = curriculum.get("max_rules_end")
    rules_ramp_steps = curriculum.get("rules_ramp_steps", total_steps)
    if max_rules_start is not None and max_rules_end is not None:
        cur_rules = int(_ramp(max_rules_start, max_rules_end, 0, rules_ramp_steps))
        generator.synthetic_source.set_max_rules(cur_rules)

    # Entity count ramp
    max_entities_start = curriculum.get("max_entities_start")
    max_entities_end = curriculum.get("max_entities_end")
    entities_ramp_steps = curriculum.get("entities_ramp_steps", total_steps)
    if max_entities_start is not None and max_entities_end is not None:
        cur_entities = int(_ramp(max_entities_start, max_entities_end, 0, entities_ramp_steps))
        generator.synthetic_source.set_max_entities(cur_entities)

    # Distractor probability ramp
    distractor_ramp_start = curriculum.get("distractor_ramp_start")
    distractor_ramp_end = curriculum.get("distractor_ramp_end")
    if distractor_ramp_start is not None and distractor_ramp_end is not None:
        cur_prob = _ramp(0.0, generator.synthetic_source.distractor_prob, distractor_ramp_start, distractor_ramp_end)
        generator.synthetic_source.distractor_prob = cur_prob

    # Depth stages
    depth_stages = curriculum.get("depth_stages")
    if depth_stages:
        n_stages = len(depth_stages)
        stage_idx = min(int(step / max(total_steps / n_stages, 1)), n_stages - 1)
        generator.set_max_depth(depth_stages[stage_idx])


def train_phase(
    model: nn.Module,
    generator: CurriculumPWBatchGenerator,
    language_source: LanguageBatchSource | None,
    device: torch.device,
    tokenizer,
    val_chunks: torch.Tensor,
    phase_cfg: dict,
    phase_name: str,
    seed: int,
    val_probe_records: int = 5000,
    grad_accum: int = 1,
    curriculum: dict[str, Any] | None = None,
    synthetic_start: float | None = None,
    synthetic_end: float | None = None,
) -> None:
    """Train one phase with standard CE loss, all params trainable."""
    total_steps = phase_cfg["total_steps"]
    batch_size = phase_cfg["batch_size"]
    lr = phase_cfg["lr"]
    warmup_steps = phase_cfg.get("warmup_steps", 100)
    eval_every = phase_cfg.get("eval_every", 200)
    log_every = phase_cfg.get("log_every", 100)
    weight_decay = phase_cfg.get("weight_decay", 0.01)

    model.to(device)
    maybe_empty_cache()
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
        # Synthetic fraction annealing
        if synthetic_start is not None and synthetic_end is not None and generator is not None:
            frac = synthetic_start + (synthetic_end - synthetic_start) * (step / total_steps)
            generator.set_synthetic_fraction(frac)

        # Curriculum controls (Phase 2 curriculum)
        if curriculum and generator is not None:
            _apply_baseline_curriculum(step, total_steps, generator, curriculum)

        # Build batch
        if generator is not None:
            batch = move_nli_batch(generator.next_batch(batch_size), device)
        else:
            # Language-only fallback
            chunks = []
            for _ in range(batch_size):
                chunks.append(language_source.next_chunk())
            chunk_tensor = torch.stack(chunks)
            batch = build_language_only_batch(chunk_tensor, torch.ones_like(chunk_tensor), chunk_tensor.clone())
            batch = move_nli_batch(batch, device)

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
            metrics = run_eval(model, tokenizer, device, val_chunks,
                               val_probe_records=val_probe_records)
            metrics["step"] = step
            append_jsonl(eval_path, metrics)
            print(f"  [{phase_name} step {step}] "
                  f"acc={metrics['accuracy']:.3f} "
                  f"synth={metrics['synth_accuracy']:.3f} "
                  f"ppl={metrics['ppl']:.1f}")
            model.train()

            if patience.update(step, accuracy=metrics["accuracy"]):
                if patience.should_stop():
                    print(f"  [{phase_name}] Early stop at step {step}")
                    break

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)


def main():
    setup_environment()

    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["gpt2", "llama", "qwen"], required=True)
    parser.add_argument("--config", default=str(REPO_ROOT / "scripts/benchmark/configs/benchmark_reasoning.yaml"))
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = args.seed or cfg.get("seed", 2026)
    set_global_seed(seed)

    global RESULTS_DIR, PLOT_EVERY
    RESULTS_DIR = timestamped_results_dir(f"benchmark/{args.model}_reasoning")
    PLOT_EVERY = cfg.get("plot_every", 100)
    setup_log_tee(RESULTS_DIR)
    print(f"Benchmark reasoning: model={args.model}, results={RESULTS_DIR}")

    model, tokenizer, info = load_baseline(args.model, task="reasoning")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_cfg = cfg.get("models", {}).get(args.model, {})
    bs_mult = model_cfg.get("batch_size_multiplier", 1.0)
    grad_accum = model_cfg.get("grad_accum", 1)

    val_probe_records = cfg.get("data", {}).get("val_probe_records", 5000)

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
    pretrained_metrics = run_eval(model, tokenizer, device, lang_val,
                                  val_probe_records=val_probe_records)
    with open(RESULTS_DIR / "pretrained_eval.json", "w") as f:
        json.dump(pretrained_metrics, f, indent=2)
    print(f"Pretrained: acc={pretrained_metrics['accuracy']:.3f}, "
          f"synth={pretrained_metrics['synth_accuracy']:.3f}, "
          f"ppl={pretrained_metrics['ppl']:.1f}")

    lang_source = LanguageBatchSource(lang_train, seed)

    # ---- Phase 1: WikiText + real ProofWriter ----
    if "phase1" in cfg:
        pcfg = dict(cfg["phase1"])
        pcfg["batch_size"] = max(1, int(pcfg["batch_size"] * bs_mult))
        gen = CurriculumPWBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            seed=seed + 11,
        )
        gen.set_synthetic_fraction(0.0)  # 100% real
        gen.set_target_fraction(pcfg.get("target_fraction", 0.20))
        train_phase(model, gen, lang_source, device, tokenizer, lang_val,
                     pcfg, "phase1", seed, val_probe_records, grad_accum)

    # ---- Phase 2: 100% synthetic with curriculum ----
    if "phase2" in cfg:
        pcfg = dict(cfg["phase2"])
        pcfg["batch_size"] = max(1, int(pcfg["batch_size"] * bs_mult))
        gen = CurriculumPWBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            seed=seed + 22,
        )
        gen.set_synthetic_fraction(1.0)
        gen.set_max_depth(pcfg.get("max_depth", 0))
        gen.set_target_fraction(pcfg.get("target_fraction", 0.50))
        gen.synthetic_source.distractor_prob = pcfg.get("distractor_prob", 0.3)

        p2_curriculum = pcfg.get("curriculum", {})
        train_phase(model, gen, lang_source, device, tokenizer, lang_val,
                     pcfg, "phase2", seed, val_probe_records, grad_accum,
                     curriculum=p2_curriculum)

    # ---- Phase 3: Real data ramp-in (synthetic 100% → 30%) ----
    if "phase3" in cfg:
        pcfg = dict(cfg["phase3"])
        pcfg["batch_size"] = max(1, int(pcfg["batch_size"] * bs_mult))
        gen = CurriculumPWBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            seed=seed + 33,
        )
        gen.set_target_fraction(pcfg.get("target_fraction", 0.50))
        gen.synthetic_source.distractor_prob = pcfg.get("distractor_prob", 0.3)
        train_phase(model, gen, lang_source, device, tokenizer, lang_val,
                     pcfg, "phase3", seed, val_probe_records, grad_accum,
                     synthetic_start=pcfg.get("synthetic_start", 1.0),
                     synthetic_end=pcfg.get("synthetic_end", 0.30))

    # ---- Phase 4: Mostly real (synthetic 30% → 10%) ----
    if "phase4" in cfg:
        pcfg = dict(cfg["phase4"])
        pcfg["batch_size"] = max(1, int(pcfg["batch_size"] * bs_mult))
        gen = CurriculumPWBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            seed=seed + 44,
        )
        gen.set_target_fraction(pcfg.get("target_fraction", 0.50))
        gen.synthetic_source.distractor_prob = pcfg.get("distractor_prob", 0.3)
        train_phase(model, gen, lang_source, device, tokenizer, lang_val,
                     pcfg, "phase4", seed, val_probe_records, grad_accum,
                     synthetic_start=pcfg.get("synthetic_start", 0.30),
                     synthetic_end=pcfg.get("synthetic_end", 0.10))

    # ---- Phase 5: Self-supervised on 100% real ----
    if "phase5" in cfg:
        pcfg = dict(cfg["phase5"])
        pcfg["batch_size"] = max(1, int(pcfg["batch_size"] * bs_mult))
        gen = CurriculumPWBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            seed=seed + 55,
        )
        gen.set_synthetic_fraction(0.0)  # 100% real
        gen.set_target_fraction(pcfg.get("target_fraction", 0.50))
        train_phase(model, gen, lang_source, device, tokenizer, lang_val,
                     pcfg, "phase5", seed, val_probe_records, grad_accum)

    # ---- Final evaluation ----
    print("Running final evaluation...")
    final_metrics = run_eval(model, tokenizer, device, lang_val,
                             val_probe_records=val_probe_records)
    with open(RESULTS_DIR / "training_results.json", "w") as f:
        json.dump(final_metrics, f, indent=2)
    print(f"Final: acc={final_metrics['accuracy']:.3f}, "
          f"synth={final_metrics['synth_accuracy']:.3f}, "
          f"ppl={final_metrics['ppl']:.1f}")

    model.save_checkpoint(RESULTS_DIR / "final_model.pt")
    plot_training_summary(RESULTS_DIR)
    print(f"Done. Results: {RESULTS_DIR}")


if __name__ == "__main__":
    main()

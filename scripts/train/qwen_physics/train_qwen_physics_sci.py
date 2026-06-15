"""
5-phase multi-equation physics solver training with Qwen3-0.6B (sci format).

Mirrors train_qwen_physics.py but uses:
- Sci-format data generation (mantissa + exponent per number)
- Wider role nets (77 input roles, 20 output roles)
- PhysicsSciProgram solver (dual mantissa/exponent tracks)
- 11 equations (multiplicative, chained, division, additive)
"""

import argparse
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import PreTrainedTokenizerBase

from embedded_programs.compiled_models.physics.physics import (
    SCI_EQ_TYPES,
    EQ_NAMES,
    SCI_OUT_WIDTH,
    SIMPLE_EQ_TYPES,
    SCI_DIGITS_PER_GROUP,
    SCI_MAX_INPUT_GROUPS,
    MAX_MANTISSA_DIGITS,
    EXPONENT_SIGN,
    MAX_EXPONENT_DIGITS,
)
from embedded_programs.compiled_models.physics.qwen_physics_program import (
    SCI_NUM_INPUT_ROLES,
    SCI_NUM_OUTPUT_ROLES,
)
from embedded_programs.config_loader import load_config
from embedded_programs.constants import SEQ_LEN, DTYPE
from embedded_programs.data.language import (
    load_or_prepare_language_chunks,
    LanguageBatchSource,
)
from embedded_programs.data.physics import (
    PhysicsDataEncoder,
    SCI_INPUT_POS_SIZE,
    TRAIN_TEMPLATES,
    NOVEL_TEMPLATES,
    SYNTH_TRAIN_TEMPLATES,
    SYNTH_NOVEL_TEMPLATES,
    WP_TEMPLATE_TO_EQ_TYPE,
    SUPPORTED_WP_TEMPLATES,
    collate_sci_examples,
    build_sci_language_example,
    build_real_wp_sample_sci,
    move_batch,
    evaluate_perplexity,
    evaluate_physics_sci,
    evaluate_real_wp,
)
from embedded_programs.data.word_problems import (
    load_word_problem_records,
    prepare_word_problem_datasets,
)
from embedded_programs.models.physics.physics_model_qwen import (
    PhysicsSciHybridQwenLM,
    BaselineQwenLM,
)
from embedded_programs.runtime import setup_environment, load_qwen_tokenizer, set_global_seed
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

# Sci format: only 11 equations supported
EVAL_EQ_TYPES = SCI_EQ_TYPES
# Simple equations that are also in SCI_EQ_TYPES
SCI_SIMPLE_EQ_TYPES = [eq for eq in SIMPLE_EQ_TYPES if eq in SCI_EQ_TYPES]
ENCODER_LAYER = 2
DECODER_LAYER = 25

RESULTS_DIR: Path
PLOT_EVERY: int = 100


# ---------------------------------------------------------------------------
# Sci-format mixed batch generator (with real WP support)
# ---------------------------------------------------------------------------

class SciFilteredBatchGenerator:
    """Batch generator using sci format (mantissa+exponent) for Qwen.

    Supports real word problem samples for phase 5.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        language_chunks: torch.Tensor,
        target_fraction: float,
        seed: int,
        allowed_eq_types: list[int] | None = None,
        eq_weights: dict[int, float] | None = None,
        router_all_equations: bool = False,
        router_fraction: float = 0.30,
        synth_fraction: float = 0.0,
        real_wp_records: list[dict] | None = None,
        real_wp_fraction: float = 0.0,
    ):
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.rng = random.Random(seed)
        self.tokenizer = tokenizer
        self.encoder = PhysicsDataEncoder(tokenizer)
        self.allowed_eq_types = allowed_eq_types
        self.eq_weights = eq_weights
        self.router_all_equations = router_all_equations
        self.router_fraction = router_fraction
        self.synth_fraction = synth_fraction
        self.real_wp_records = real_wp_records or []
        self.real_wp_fraction = real_wp_fraction if self.real_wp_records else 0.0
        probe = [
            sum(self.encoder.build_sample_sci(random.Random(seed + i))["attention_mask"])
            for i in range(64)
        ]
        avg_tokens = int(np.mean(probe))
        numerator = target_fraction * SEQ_LEN
        denominator = avg_tokens + target_fraction * (SEQ_LEN - avg_tokens)
        self.prob = max(0.0, min(1.0, numerator / denominator))

    def _pick_eq_type(self) -> int:
        if self.eq_weights:
            eqs = list(self.eq_weights.keys())
            wts = [self.eq_weights[e] for e in eqs]
            return self.rng.choices(eqs, weights=wts, k=1)[0]
        if self.allowed_eq_types:
            return self.rng.choice(self.allowed_eq_types)
        return self.rng.choice(SCI_EQ_TYPES)

    def next_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        examples = []
        solver_eligible = []
        for _ in range(batch_size):
            if self.rng.random() < self.prob:
                # Real word problem sample (solver-ineligible)
                if (self.real_wp_fraction > 0
                        and self.real_wp_records
                        and self.rng.random() < self.real_wp_fraction):
                    rec = self.rng.choice(self.real_wp_records)
                    eq = WP_TEMPLATE_TO_EQ_TYPE[rec["program_template"]]
                    examples.append(build_real_wp_sample_sci(self.tokenizer, rec, eq))
                    solver_eligible.append(False)
                elif (self.router_all_equations and self.allowed_eq_types
                        and self.rng.random() < self.router_fraction):
                    eq = self.rng.choice(SCI_EQ_TYPES)
                    examples.append(self.encoder.build_sample_sci(self.rng, eq_type=eq, training=True))
                    solver_eligible.append(eq in self.allowed_eq_types)
                else:
                    eq = self._pick_eq_type()
                    use_synth = self.synth_fraction > 0 and self.rng.random() < self.synth_fraction
                    tpls = SYNTH_TRAIN_TEMPLATES if use_synth else None
                    examples.append(self.encoder.build_sample_sci(
                        self.rng, eq_type=eq, templates=tpls, training=True
                    ))
                    solver_eligible.append(True)
            else:
                examples.append(build_sci_language_example(self.language_source.next_chunk()))
                solver_eligible.append(True)
        batch = collate_sci_examples(examples)
        batch["solver_eligible"] = torch.tensor(solver_eligible, dtype=torch.bool)
        return batch


# ---------------------------------------------------------------------------
# Diagnostic probes
# ---------------------------------------------------------------------------

@torch.no_grad()
def _probe_router(model: PhysicsSciHybridQwenLM, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
    logits = model.encoder.last_router_logits
    if logits is None:
        return {}
    is_phys = batch["is_physics"]
    eq_type = batch["equation_type"]
    pred = logits.argmax(dim=-1)
    targets = torch.where(is_phys, eq_type + 1, torch.zeros_like(eq_type)).clamp(0, 15)
    phys_mask = is_phys.bool()
    if not phys_mask.any():
        return {}
    correct = (pred[phys_mask] == targets[phys_mask]).sum().item()
    total = phys_mask.sum().item()
    return {"router_acc": correct / total, "router_n": total}


@torch.no_grad()
def _probe_encoder(model: PhysicsSciHybridQwenLM, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
    source = model.encoder.last_gt_encoder_logits if model.encoder.last_gt_encoder_logits else model.encoder.last_encoder_logits
    if not source:
        return {}

    correct_total = [0, 0]
    for bi, logits_map in source.items():
        for gi in range(SCI_MAX_INPUT_GROUPS):
            base = gi * SCI_DIGITS_PER_GROUP
            val = int(batch["input_vals"][bi, gi].item()) if gi < batch["input_vals"].shape[1] else -1
            if val < 0:
                continue
            m_str = str(val)
            for di, ch in enumerate(m_str):
                p = int(batch["input_positions"][bi, base + di].item())
                ab = int(batch["input_abacus"][bi, base + di].item())
                if p >= 0:
                    key = p * 1000 + ab
                    if key in logits_map:
                        pred_digit = int(logits_map[key].argmax().item())
                        correct_total[0] += int(pred_digit == int(ch))
                        correct_total[1] += 1

            if "input_exponents" not in batch:
                continue
            exp_val = int(batch["input_exponents"][bi, gi].item())
            e_str = str(abs(exp_val)) if exp_val != 0 else "0"
            exp_start = base + MAX_MANTISSA_DIGITS + EXPONENT_SIGN
            for di, ch in enumerate(e_str):
                p = int(batch["input_positions"][bi, exp_start + di].item())
                ab = int(batch["input_abacus"][bi, exp_start + di].item())
                if p >= 0:
                    key = p * 1000 + ab
                    if key in logits_map:
                        pred_digit = int(logits_map[key].argmax().item())
                        correct_total[0] += int(pred_digit == int(ch))
                        correct_total[1] += 1

    if correct_total[1] == 0:
        return {}
    return {"enc_acc": correct_total[0] / correct_total[1], "enc_n": correct_total[1]}


def focus_loss(logits: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = batch["labels"][:, 1:].contiguous()
    target_mask = batch["program_mask"][:, :-1].bool() & (shift_labels != -100)
    if not target_mask.any():
        return torch.tensor(0.0, device=logits.device)
    token_losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    ).view_as(shift_labels)
    return token_losses[target_mask].mean()


def _freeze_for_phase(model: PhysicsSciHybridQwenLM, phase: int):
    for p in model.parameters():
        p.requires_grad = True
    if phase == 1:
        for name, p in model.named_parameters():
            if "encoder." in name or "solver_decoder." in name:
                p.requires_grad = False
    else:
        model.freeze_middle_layers()


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_phase(
    model: PhysicsSciHybridQwenLM,
    generator: SciFilteredBatchGenerator,
    device: torch.device,
    tokenizer: PreTrainedTokenizerBase,
    val_chunks: torch.Tensor,
    total_steps: int,
    batch_size: int,
    base_lr: float,
    interface_lr: float | None,
    warmup_steps: int,
    eval_every: int,
    phase_name: str,
    phase_num: int,
    patience_steps: int | None = None,
    checkpoint_path: Path | None = None,
    eval_examples: int = 64,
    log_every: int = 100,
    dec_sup_weight: float = 0.0,
    dec_sup_anneal_start: int = 0,
    dec_sup_anneal_end: int = 0,
    weight_decay: float = 0.01,
    eval_wp: bool = False,
):
    model.to(device)
    hybrid = phase_num >= 2

    _freeze_for_phase(model, phase_num)

    if hybrid:
        iface_params, llm_params = model.trainable_parameter_groups()
        trainable = iface_params + llm_params
        optimizer = AdamW(
            [
                {"params": iface_params, "lr": interface_lr or base_lr, "weight_decay": weight_decay},
                {"params": llm_params, "lr": base_lr, "weight_decay": weight_decay},
            ],
            betas=(0.9, 0.999),
            fused=torch.cuda.is_available(),
        )
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = AdamW(
            trainable, lr=base_lr, betas=(0.9, 0.999),
            weight_decay=weight_decay, fused=torch.cuda.is_available(),
        )
        iface_params = []

    def schedule(step):
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = LambdaLR(optimizer, schedule)

    digit_token_ids: list[int] = []
    if hybrid:
        for d in range(10):
            digit_token_ids.append(tokenizer.encode(f" {d}", add_special_tokens=False)[-1])

    metrics_path = RESULTS_DIR / phase_name / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    patience: PatienceTracker | None = None
    if patience_steps is not None:
        patience = PatienceTracker(patience_steps, eval_every)

    for step in range(1, total_steps + 1):
        model.train()
        batch = move_batch(generator.next_batch(batch_size), device)
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            rtr_loss = torch.tensor(0.0, device=device)
            input_role_loss_val = torch.tensor(0.0, device=device)
            output_role_loss_val = torch.tensor(0.0, device=device)
            enc_loss = torch.tensor(0.0, device=device)
            dec_res_loss = torch.tensor(0.0, device=device)
            foc_loss = torch.tensor(0.0, device=device)
            dec_sup_loss = torch.tensor(0.0, device=device)

            if hybrid:
                rtr_loss = model.encoder.router_loss(batch)
                input_role_loss_val = model.encoder.input_role_loss(batch)
                output_role_loss_val = model.encoder.output_role_loss(batch)
                eligible = batch.get("solver_eligible")
                enc_loss = model.encoder.encoder_supervision_loss(batch, eligible_mask=eligible)
                dec_res_loss = model.decoder_residual_loss(digit_token_ids, eligible_mask=eligible)
                foc_loss = focus_loss(outputs.logits, batch)
                dec_sup_loss = model.decoder_supervision_loss(digit_token_ids, eligible_mask=eligible)

        if hybrid and trainable:
            if dec_sup_anneal_end > dec_sup_anneal_start and dec_sup_weight > 0:
                if step < dec_sup_anneal_start:
                    dec_sup_w = dec_sup_weight
                elif step >= dec_sup_anneal_end:
                    dec_sup_w = 0.0
                else:
                    frac = (step - dec_sup_anneal_start) / (dec_sup_anneal_end - dec_sup_anneal_start)
                    dec_sup_w = dec_sup_weight * (1.0 - frac)
            else:
                dec_sup_w = dec_sup_weight

            interface_loss = (rtr_loss + input_role_loss_val + output_role_loss_val
                              + enc_loss + dec_res_loss + foc_loss
                              + dec_sup_w * dec_sup_loss)
            main_grads = torch.autograd.grad(main_loss, trainable, retain_graph=True, allow_unused=True)
            for param, grad in zip(trainable, main_grads):
                if grad is not None:
                    param.grad = grad

            if interface_loss.requires_grad:
                iface_grads = torch.autograd.grad(interface_loss, iface_params, allow_unused=True)
                for param, grad in zip(iface_params, iface_grads):
                    if grad is not None:
                        param.grad = (param.grad + grad) if param.grad is not None else grad

            loss = main_loss + interface_loss
        else:
            loss = main_loss
            loss.backward()

        optimizer.step()
        scheduler.step()

        lrs = scheduler.get_last_lr()
        record = {
            "step": step,
            "loss": float(loss.item()),
            "lm_loss": float(main_loss.item()),
            "router_loss": float(rtr_loss.item()),
            "input_role_loss": float(input_role_loss_val.item()),
            "output_role_loss": float(output_role_loss_val.item()),
            "enc_loss": float(enc_loss.item()),
            "dec_res_loss": float(dec_res_loss.item()),
            "focus_loss": float(foc_loss.item()),
            "dec_sup_loss": float(dec_sup_loss.item()),
            "lr": float(lrs[0]),
        }
        if hybrid:
            record["dec_scale"] = float(model.solver_decoder.scale.item())
            record["dec_sup_w"] = dec_sup_w if hybrid and trainable else 0.0
        append_jsonl(metrics_path, record)

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % log_every == 0 or step == 1:
            scale_info = f" dec_scale={record['dec_scale']:.3f}" if hybrid else ""
            print(
                f"[{phase_name} step {step}] loss={record['loss']:.4f} lm={record['lm_loss']:.4f} "
                f"rtr={record['router_loss']:.4f} irole={record['input_role_loss']:.4f} "
                f"orole={record['output_role_loss']:.4f} "
                f"enc={record['enc_loss']:.4f} dec_res={record['dec_res_loss']:.4f} "
                f"foc={record['focus_loss']:.4f} dsup={record['dec_sup_loss']:.4f}"
                f"{scale_info}",
                flush=True,
            )

        if hybrid and step % 50 == 0:
            rtr_probe = _probe_router(model, batch)
            enc_probe = _probe_encoder(model, batch)
            if rtr_probe:
                print(f"  [ROUTER probe @ {phase_name} step {step}] acc={rtr_probe['router_acc']:.4f}", flush=True)
            if enc_probe:
                print(f"  [ENCODER probe @ {phase_name} step {step}] acc={enc_probe['enc_acc']:.4f}", flush=True)

        if step % eval_every == 0 or step == total_steps:
            eval_metrics = _run_eval(
                model, tokenizer, device, val_chunks, phase_name, step, total_steps,
                eval_examples=eval_examples,
                generator=generator if hybrid else None,
                batch_size=batch_size,
                eval_wp=eval_wp,
            )
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(checkpoint_path)
            if patience is not None:
                patience.update(step, **{k: v for k, v in eval_metrics.items() if k != "ppl"})
                if patience.should_stop():
                    print(f"Patience early stop at step {step}")
                    break
            plot_training_summary(RESULTS_DIR)


def _run_eval(
    model, tokenizer, device, val_chunks, phase_name, step, total_steps,
    eval_examples: int = 64,
    generator=None,
    batch_size: int = 32,
    eval_wp: bool = False,
) -> dict[str, float]:
    results = []
    for eq in EVAL_EQ_TYPES:
        r = evaluate_physics_sci(
            model, tokenizer, device, num_examples=eval_examples,
            eq_type=eq, seed=total_steps + step + eq,
        )
        results.append(r)
    avg_exact = sum(r["exact_match"] for r in results) / len(results)
    ppl = evaluate_perplexity(model, val_chunks[:64], device)

    synth_results = []
    if eval_wp:
        for eq in EVAL_EQ_TYPES:
            if eq in SYNTH_TRAIN_TEMPLATES:
                r = evaluate_physics_sci(
                    model, tokenizer, device, num_examples=eval_examples,
                    eq_type=eq, seed=total_steps + step + eq + 1000,
                    templates=SYNTH_TRAIN_TEMPLATES,
                )
                synth_results.append(r)

    metrics = {"avg_exact_match": avg_exact, "ppl": ppl}
    if synth_results:
        synth_avg = sum(r["exact_match"] for r in synth_results) / len(synth_results)
        metrics["synth_avg_exact_match"] = synth_avg

    if generator is not None:
        model.eval()
        rtr_correct, rtr_total = 0, 0
        enc_correct, enc_total = 0, 0
        for _ in range(4):
            with torch.no_grad():
                probe_batch = move_batch(generator.next_batch(batch_size), device)
                with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                    model(probe_batch)
                rtr_probe = _probe_router(model, probe_batch)
                enc_probe = _probe_encoder(model, probe_batch)
            if rtr_probe:
                rtr_correct += int(rtr_probe["router_acc"] * rtr_probe["router_n"])
                rtr_total += rtr_probe["router_n"]
            if enc_probe:
                enc_correct += int(enc_probe["enc_acc"] * enc_probe["enc_n"])
                enc_total += enc_probe["enc_n"]
        if rtr_total > 0:
            metrics["router_acc"] = rtr_correct / rtr_total
        if enc_total > 0:
            metrics["enc_acc"] = enc_correct / enc_total
        model.train()

    summary = " ".join(f"{k}={v:.3f}" for k, v in metrics.items())
    print(f"  [EVAL {phase_name} step {step}] {summary}", flush=True)

    eval_record = {"step": step, **metrics}
    for eq, r in zip(EVAL_EQ_TYPES, results):
        eval_record[f"eq{eq}_exact"] = r["exact_match"]
    append_jsonl(RESULTS_DIR / phase_name / "eval_probe.jsonl", eval_record)
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train Qwen3-0.6B + sci physics hybrid.")
    parser.add_argument("--config", type=str, default="scripts/train/configs/train_qwen_physics_sci.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, {"seed": args.seed})
    seed = cfg.get("seed", 2026)
    default_wd = cfg.get("weight_decay", 0.01)
    p1 = cfg.get("phase1", {})
    p2 = cfg.get("phase2", {})
    p3 = cfg.get("phase3", {})

    global RESULTS_DIR, PLOT_EVERY
    PLOT_EVERY = cfg.get("plot_every", 100)
    setup_environment()
    set_global_seed(seed)
    tokenizer = load_qwen_tokenizer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Verify digit tokenization
    for d in range(10):
        ids = tokenizer.encode(f"{d}", add_special_tokens=False)
        assert len(ids) == 1, (
            f"Qwen tokenizer encodes '{d}' as {ids} ({len(ids)} tokens), "
            f"expected single token."
        )
    digit_token_ids_check = [tokenizer.encode(f" {d}", add_special_tokens=False)[-1] for d in range(10)]
    print(f"Digit tokenization check passed. Digit token IDs: {digit_token_ids_check}")

    RESULTS_DIR = timestamped_results_dir("qwen_physics_sci")
    setup_log_tee(RESULTS_DIR)
    paths_cfg = cfg.get("paths", {})
    models_dir = Path(paths_cfg.get("models_dir", "/home/data/models/embedded_programs/qwen_physics_sci"))
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Loading language data...")
    lang_train = load_or_prepare_language_chunks(tokenizer, "train", tokenizer_name="qwen3")
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256, tokenizer_name="qwen3")

    # -----------------------------------------------------------------------
    # Phase 1: Baseline Qwen (no program, sci templates)
    # -----------------------------------------------------------------------
    phase1_ckpt = models_dir / "phase1_baseline.pt"
    if not phase1_ckpt.exists():
        print("\n=== Phase 1: Baseline Qwen3-0.6B on sci physics + language ===")
        baseline = PhysicsSciHybridQwenLM(encoder_layer=ENCODER_LAYER, decoder_layer=DECODER_LAYER)
        gen1 = SciFilteredBatchGenerator(
            tokenizer, lang_train,
            target_fraction=p1.get("physics_fraction", 0.30),
            seed=seed + 11,
        )
        train_phase(
            model=baseline, generator=gen1, device=device,
            tokenizer=tokenizer, val_chunks=lang_val,
            total_steps=p1.get("total_steps", 3000),
            batch_size=p1.get("batch_size", 48),
            base_lr=p1.get("lm_lr", 3e-5),
            interface_lr=None,
            warmup_steps=p1.get("warmup_steps", 300),
            eval_every=p1.get("eval_every", 300),
            phase_name="phase1", phase_num=1,
            patience_steps=p1.get("patience_steps"),
            eval_examples=p1.get("eval_examples", 8),
            log_every=cfg.get("log_every", 100),
            weight_decay=p1.get("weight_decay", default_wd),
        )
        phase1_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"qwen_state_dict": baseline.model.state_dict()}, phase1_ckpt)
        print(f"  Phase 1 checkpoint saved to {phase1_ckpt}")
    else:
        print(f"\n=== Phase 1 checkpoint found at {phase1_ckpt}, skipping ===")

    # -----------------------------------------------------------------------
    # Phase 2: Warm-start on simple sci equations
    # -----------------------------------------------------------------------
    phase2_ckpt = models_dir / "phase2_warmstart.pt"
    if not phase2_ckpt.exists():
        print(f"\n=== Phase 2: Warm-start on {len(SCI_SIMPLE_EQ_TYPES)} simple sci equations ===")
        model = PhysicsSciHybridQwenLM(encoder_layer=ENCODER_LAYER, decoder_layer=DECODER_LAYER)
        model.load_baseline_checkpoint(phase1_ckpt)
        # Free disk: phase 1 baseline loaded into model, no longer needed on disk
        if phase1_ckpt.exists() and phase1_ckpt.stat().st_size > 0:
            phase1_ckpt.unlink()
            print(f"  Deleted {phase1_ckpt} to free disk space")
        gen2 = SciFilteredBatchGenerator(
            tokenizer, lang_train,
            target_fraction=p2.get("physics_fraction", 0.50),
            seed=seed + 22,
            allowed_eq_types=SCI_SIMPLE_EQ_TYPES,
            router_all_equations=True,
        )
        train_phase(
            model=model, generator=gen2, device=device,
            tokenizer=tokenizer, val_chunks=lang_val,
            total_steps=p2.get("total_steps", 1500),
            batch_size=p2.get("batch_size", 16),
            base_lr=p2.get("base_lr", 3e-6),
            interface_lr=p2.get("interface_lr", 3e-4),
            warmup_steps=p2.get("warmup_steps", 300),
            eval_every=p2.get("eval_every", 150),
            phase_name="phase2", phase_num=2,
            patience_steps=p2.get("patience_steps"),
            checkpoint_path=phase2_ckpt,
            eval_examples=p2.get("eval_examples", 8),
            log_every=cfg.get("log_every", 100),
            dec_sup_weight=p2.get("dec_sup_weight", 0.0),
            dec_sup_anneal_start=p2.get("dec_sup_anneal_start", 0),
            dec_sup_anneal_end=p2.get("dec_sup_anneal_end", 0),
            weight_decay=p2.get("weight_decay", default_wd),
        )
        model.save_checkpoint(phase2_ckpt)
        print(f"  Phase 2 checkpoint saved to {phase2_ckpt}")
    else:
        print(f"\n=== Phase 2 checkpoint found at {phase2_ckpt}, skipping ===")

    # -----------------------------------------------------------------------
    # Phase 3: Full training (all 11 sci equations + hard-example mining)
    # -----------------------------------------------------------------------
    phase3_ckpt = models_dir / "phase3_final.pt"
    eq_weights: dict[int, float] = {}

    if phase3_ckpt.exists():
        print(f"\n=== Phase 3 checkpoint found at {phase3_ckpt}, skipping ===")
        model = PhysicsSciHybridQwenLM(encoder_layer=ENCODER_LAYER, decoder_layer=DECODER_LAYER)
        model.load_checkpoint(phase3_ckpt)
        model.to(device)
    else:
        print(f"\n=== Phase 3: Full training ({len(SCI_EQ_TYPES)} sci equations) ===")
        model = PhysicsSciHybridQwenLM(encoder_layer=ENCODER_LAYER, decoder_layer=DECODER_LAYER)
        model.load_checkpoint(phase2_ckpt)
        model.to(device)
        # Free disk: phase 2 loaded into model, no longer needed
        if phase2_ckpt.exists() and phase2_ckpt.stat().st_size > 0:
            phase2_ckpt.unlink()
            print(f"  Deleted {phase2_ckpt} to free disk space")

        total_steps_p3 = p3.get("total_steps", 5000)
        half_steps = total_steps_p3 // 2

        digit_token_ids = [tokenizer.encode(f" {d}", add_special_tokens=False)[-1] for d in range(10)]

        gen3_first = SciFilteredBatchGenerator(
            tokenizer, lang_train,
            target_fraction=p3.get("physics_fraction", 0.70),
            seed=seed + 33,
        )
        train_phase(
            model=model, generator=gen3_first, device=device,
            tokenizer=tokenizer, val_chunks=lang_val,
            total_steps=half_steps,
            batch_size=p3.get("batch_size", 12),
            base_lr=p3.get("base_lr", 2e-6),
            interface_lr=p3.get("interface_lr", 1e-4),
            warmup_steps=p3.get("warmup_steps", 500),
            eval_every=p3.get("eval_every", 300),
            phase_name="phase3a", phase_num=3,
            patience_steps=p3.get("patience_steps"),
            eval_examples=p3.get("eval_examples", 8),
            log_every=cfg.get("log_every", 100),
            dec_sup_weight=p3.get("dec_sup_weight", 0.0),
            dec_sup_anneal_start=p3.get("dec_sup_anneal_start", 0),
            dec_sup_anneal_end=p3.get("dec_sup_anneal_end", 0),
            weight_decay=p3.get("weight_decay", default_wd),
        )

        # Second half: hard-example mining
        print("  Measuring per-equation accuracy for hard-example mining...")
        model.eval()
        with torch.no_grad():
            for eq in SCI_EQ_TYPES:
                r = evaluate_physics_sci(model, tokenizer, device, 64, eq, seed + 600 + eq)
                acc = r["exact_match"]
                eq_weights[eq] = max(1.0, 5.0 * (1.0 - acc))
                print(f"    {EQ_NAMES[eq]}: exact={acc:.3f} -> weight={eq_weights[eq]:.2f}")
                torch.cuda.empty_cache()
        model.train()

        gen3_hard = SciFilteredBatchGenerator(
            tokenizer, lang_train,
            target_fraction=p3.get("physics_fraction", 0.70),
            seed=seed + 44,
            eq_weights=eq_weights,
        )
        train_phase(
            model=model, generator=gen3_hard, device=device,
            tokenizer=tokenizer, val_chunks=lang_val,
            total_steps=total_steps_p3 - half_steps,
            batch_size=p3.get("batch_size", 12),
            base_lr=p3.get("base_lr", 2e-6),
            interface_lr=p3.get("interface_lr", 1e-4),
            warmup_steps=p3.get("warmup_steps", 500) // 2,
            eval_every=p3.get("eval_every", 300),
            phase_name="phase3b", phase_num=3,
            patience_steps=p3.get("patience_steps"),
            checkpoint_path=phase3_ckpt,
            eval_examples=p3.get("eval_examples", 8),
            log_every=cfg.get("log_every", 100),
            weight_decay=p3.get("weight_decay", default_wd),
        )

        model.save_checkpoint(phase3_ckpt)
        print(f"  Phase 3 checkpoint saved to {phase3_ckpt}")

    # -----------------------------------------------------------------------
    # Phase 4: Word problem ramp-in (sci format)
    # -----------------------------------------------------------------------
    p4 = cfg.get("phase4", {})
    phase4_ckpt = models_dir / "phase4_wp.pt"
    total_steps_p4 = p4.get("total_steps", 0)
    if total_steps_p4 > 0 and not phase4_ckpt.exists():
        print("\n=== Phase 4: Word problem ramp-in (sci format) ===")
        # Free disk: phase 3 model is in memory
        if phase3_ckpt.exists() and phase3_ckpt.stat().st_size > 0:
            phase3_ckpt.unlink()
            print(f"  Deleted {phase3_ckpt} to free disk space")
        synth_fraction_start = p4.get("synth_fraction_start", 0.0)
        synth_fraction_end = p4.get("synth_fraction_end", 0.5)
        n_ramp_stages = p4.get("ramp_stages", 5)
        steps_per_stage = total_steps_p4 // n_ramp_stages

        for stage_i in range(n_ramp_stages):
            t = stage_i / max(1, n_ramp_stages - 1)
            synth_frac = synth_fraction_start + t * (synth_fraction_end - synth_fraction_start)
            print(f"  Stage {stage_i + 1}/{n_ramp_stages}: synth_fraction={synth_frac:.2f}")

            gen4 = SciFilteredBatchGenerator(
                tokenizer, lang_train,
                target_fraction=p4.get("physics_fraction", 0.70),
                seed=seed + 55 + stage_i,
                eq_weights=eq_weights if eq_weights else None,
                synth_fraction=synth_frac,
            )
            train_phase(
                model=model, generator=gen4, device=device,
                tokenizer=tokenizer, val_chunks=lang_val,
                total_steps=steps_per_stage,
                batch_size=p4.get("batch_size", 12),
                base_lr=p4.get("base_lr", 2e-6),
                interface_lr=p4.get("interface_lr", 1e-4),
                warmup_steps=p4.get("warmup_steps", 100),
                eval_every=p4.get("eval_every", 500),
                phase_name=f"phase4_s{stage_i}", phase_num=4,
                patience_steps=p4.get("patience_steps"),
                eval_examples=p4.get("eval_examples", 8),
                log_every=cfg.get("log_every", 100),
                weight_decay=p4.get("weight_decay", default_wd),
                eval_wp=True,
            )

        model.save_checkpoint(phase4_ckpt)
        print(f"  Phase 4 checkpoint saved to {phase4_ckpt}")
    elif phase4_ckpt.exists():
        print(f"\n=== Phase 4 checkpoint found at {phase4_ckpt}, skipping ===")
        model = PhysicsSciHybridQwenLM(encoder_layer=ENCODER_LAYER, decoder_layer=DECODER_LAYER)
        model.load_checkpoint(phase4_ckpt)
        model.to(device)

    # -----------------------------------------------------------------------
    # Phase 5: Real word problem ramp-in
    # -----------------------------------------------------------------------
    p5 = cfg.get("phase5", {})
    phase5_ckpt = models_dir / "phase5_real_wp.pt"
    total_steps_p5 = p5.get("total_steps", 0)
    if total_steps_p5 > 0 and not phase5_ckpt.exists():
        print("\n=== Phase 5: Real word problem ramp-in (sci format) ===")
        # Free disk: phase 4 model is in memory
        if phase4_ckpt.exists() and phase4_ckpt.stat().st_size > 0:
            phase4_ckpt.unlink()
            print(f"  Deleted {phase4_ckpt} to free disk space")

        print("  Preparing word problem datasets...")
        prepare_word_problem_datasets()
        all_wp_records = load_word_problem_records(
            split="train", datasets=["physics"], domains=["physics"],
        )
        # Filter to sci-supported equations only
        sci_supported_templates = {
            tpl for tpl, eq in WP_TEMPLATE_TO_EQ_TYPE.items() if eq in SCI_EQ_TYPES
        }
        wp_records = [
            r for r in all_wp_records
            if r.get("program_template") in sci_supported_templates
        ]
        print(f"  Loaded {len(wp_records)} sci-compatible word problems")
        if wp_records:
            real_wp_start = p5.get("real_wp_fraction_start", 0.0)
            real_wp_end = p5.get("real_wp_fraction_end", 0.3)
            n_ramp_stages = p5.get("ramp_stages", 5)
            steps_per_stage = total_steps_p5 // n_ramp_stages

            for stage_i in range(n_ramp_stages):
                t = stage_i / max(1, n_ramp_stages - 1)
                real_wp_frac = real_wp_start + t * (real_wp_end - real_wp_start)
                synth_frac = p5.get("synth_fraction", 0.3)
                print(f"  Stage {stage_i + 1}/{n_ramp_stages}: "
                      f"real_wp={real_wp_frac:.2f} synth={synth_frac:.2f}")

                gen5 = SciFilteredBatchGenerator(
                    tokenizer, lang_train,
                    target_fraction=p5.get("physics_fraction", 0.70),
                    seed=seed + 66 + stage_i,
                    eq_weights=eq_weights if eq_weights else None,
                    synth_fraction=synth_frac,
                    real_wp_records=wp_records,
                    real_wp_fraction=real_wp_frac,
                )
                train_phase(
                    model=model, generator=gen5, device=device,
                    tokenizer=tokenizer, val_chunks=lang_val,
                    total_steps=steps_per_stage,
                    batch_size=p5.get("batch_size", 12),
                    base_lr=p5.get("base_lr", 2e-6),
                    interface_lr=p5.get("interface_lr", 1e-4),
                    warmup_steps=p5.get("warmup_steps", 100),
                    eval_every=p5.get("eval_every", 500),
                    phase_name=f"phase5_s{stage_i}", phase_num=5,
                    patience_steps=p5.get("patience_steps"),
                    eval_examples=p5.get("eval_examples", 8),
                    log_every=cfg.get("log_every", 100),
                    weight_decay=p5.get("weight_decay", default_wd),
                    eval_wp=True,
                )

            model.save_checkpoint(phase5_ckpt)
            print(f"  Phase 5 checkpoint saved to {phase5_ckpt}")
    elif phase5_ckpt.exists():
        print(f"\n=== Phase 5 checkpoint found at {phase5_ckpt}, skipping ===")
        model = PhysicsSciHybridQwenLM(encoder_layer=ENCODER_LAYER, decoder_layer=DECODER_LAYER)
        model.load_checkpoint(phase5_ckpt)
        model.to(device)

    # -----------------------------------------------------------------------
    # Final Evaluation
    # -----------------------------------------------------------------------
    print("\n=== Final Evaluation ===")
    eval_cfg = cfg.get("eval", {})
    final_eval_examples = eval_cfg.get("final_num_examples", 256)
    print(f"\n  --- Per-equation accuracy ({final_eval_examples} examples) ---")
    template_sets = [("train", TRAIN_TEMPLATES), ("novel", NOVEL_TEMPLATES)]
    if total_steps_p4 > 0 or total_steps_p5 > 0:
        template_sets += [("synth_train", SYNTH_TRAIN_TEMPLATES), ("synth_novel", SYNTH_NOVEL_TEMPLATES)]
    for eq_type in SCI_EQ_TYPES:
        for label, tpls in template_sets:
            if eq_type not in tpls:
                continue
            r = evaluate_physics_sci(model, tokenizer, device, final_eval_examples, eq_type, 2026 + 600 + eq_type, tpls)
            print(f"  {EQ_NAMES[eq_type]} ({label}): exact={r['exact_match']:.3f}")

    # Real word problem evaluation
    print("\n  --- Real word problem evaluation ---")
    prepare_word_problem_datasets()
    all_wp_records = load_word_problem_records(
        split="test", datasets=["physics"], domains=["physics"],
    )
    sci_supported_templates = {
        tpl for tpl, eq in WP_TEMPLATE_TO_EQ_TYPE.items() if eq in SCI_EQ_TYPES
    }
    test_wp_records = [
        r for r in all_wp_records
        if r.get("program_template") in sci_supported_templates
    ]
    if test_wp_records:
        real_wp_result = evaluate_real_wp(model, tokenizer, device, test_wp_records[:final_eval_examples])
        print(f"  Real WP: exact={real_wp_result['exact_match']:.3f} (n={real_wp_result['count']})")
        for tpl, stats in real_wp_result["per_template"].items():
            acc = stats["correct"] / max(stats["total"], 1)
            print(f"    {tpl}: {acc:.3f} ({stats['correct']}/{stats['total']})")
    else:
        print("  No sci-compatible test word problems found")

    ppl_after = evaluate_perplexity(model, lang_val, device)
    print(f"\n  Final perplexity: {ppl_after:.2f}")

    results: dict[str, Any] = {"perplexity": ppl_after}
    for eq_type in SCI_EQ_TYPES:
        results[EQ_NAMES[eq_type]] = evaluate_physics_sci(model, tokenizer, device, 500, eq_type, 2026 + 800 + eq_type)
    if test_wp_records:
        results["real_wp"] = evaluate_real_wp(model, tokenizer, device, test_wp_records[:final_eval_examples])
    results_path = RESULTS_DIR / "final_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {results_path}")
    plot_training_summary(RESULTS_DIR)


if __name__ == "__main__":
    main()

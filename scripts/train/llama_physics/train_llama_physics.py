"""
5-phase multi-equation physics solver training with Llama 3.2-1B.

Mirrors train_qwen_physics.py but uses Llama 3.2-1B (16 layers, 2048 hidden dim)
instead of Qwen3-0.6B. Same curriculum, same loss components.

Encoder at layer 4 (read-only): detects equation, roles, reads digits, runs solver.
Decoder after final norm (writes residual): blends solver output into hidden states.

Phase 1 — Baseline:       Llama only (no program), mixed physics + language.
Phase 2 — Warm-start:     All components train on 6 simple equations.
Phase 3 — Full training:  All 15 equations, hard-example mining in second half.
Phase 4 — Synth WP:       Smooth ramp of synthetic word problem templates.
Phase 5 — Real WP:        Ramp in real word problems from desimfj/PHYSICS filtered
                           to trained equations.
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
    ALL_EQ_TYPES,
    EQ_NAMES,
)
from embedded_programs.compiled_models.physics.qwen_physics_program import (
    SIMPLE_EQ_TYPES,
    number_to_digits,
)
from embedded_programs.config_loader import load_config
from embedded_programs.constants import SEQ_LEN, DTYPE
from embedded_programs.data.language import (
    load_or_prepare_language_chunks,
    LanguageBatchSource,
)
from embedded_programs.data.physics import (
    PhysicsDataEncoder,
    PhysicsMixedBatchGenerator,
    OUT_WIDTH,
    MAX_INPUT_GROUPS,
    MAX_DIGITS_PER_GROUP,
    TRAIN_TEMPLATES,
    NOVEL_TEMPLATES,
    SYNTH_TRAIN_TEMPLATES,
    SYNTH_NOVEL_TEMPLATES,
    WP_TEMPLATE_TO_EQ_TYPE,
    SUPPORTED_WP_TEMPLATES,
    build_language_only_batch,
    build_generation_batch,
    build_real_wp_sample,
    collate_examples,
    move_batch,
    evaluate_perplexity,
    evaluate_physics,
    evaluate_real_wp,
)
from embedded_programs.data.word_problems import (
    load_word_problem_records,
    prepare_word_problem_datasets,
)
from embedded_programs.models.physics.physics_model_llama import (
    PhysicsHybridLlamaLM,
    BaselineLlamaLM,
)
from embedded_programs.runtime import setup_environment, load_llama_tokenizer, set_global_seed
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

EVAL_EQ_TYPES = ALL_EQ_TYPES  # all 15 equations
ENCODER_LAYER = 4
DECODER_LAYER = 15

RESULTS_DIR: Path  # set in main()
PLOT_EVERY: int = 100  # set in main()


# ---------------------------------------------------------------------------
# Diagnostic probes for router and encoder
# ---------------------------------------------------------------------------

@torch.no_grad()
def _probe_router(model: PhysicsHybridLlamaLM, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Diagnose router predictions on the current batch."""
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
    phys_pred = pred[phys_mask]
    phys_target = targets[phys_mask]
    correct = (phys_pred == phys_target).sum().item()
    total = phys_mask.sum().item()

    per_eq: dict[int, tuple[int, int]] = {}
    for bi in range(len(is_phys)):
        if not is_phys[bi]:
            continue
        et = int(eq_type[bi].item())
        if et < 0:
            continue
        tgt_class = et + 1
        p = int(pred[bi].item())
        if et not in per_eq:
            per_eq[et] = [0, 0]
        per_eq[et][1] += 1
        if p == tgt_class:
            per_eq[et][0] += 1

    wrong_mask = phys_mask & (pred != targets)
    wrong_preds = pred[wrong_mask].tolist() if wrong_mask.any() else []

    probs = torch.softmax(logits[phys_mask].float(), dim=-1)
    max_probs = probs.max(dim=-1).values
    mean_conf = float(max_probs.mean().item())

    logit_std = float(logits[phys_mask].float().std().item())
    logit_range = float((logits[phys_mask].float().max() - logits[phys_mask].float().min()).item())

    return {
        "router_acc": correct / total,
        "router_n": total,
        "router_per_eq": {et: c / max(t, 1) for et, (c, t) in per_eq.items()},
        "router_per_eq_n": {et: t for et, (_, t) in per_eq.items()},
        "router_wrong_pred_hist": dict(sorted(((p, wrong_preds.count(p)) for p in set(wrong_preds)), key=lambda x: -x[1])),
        "router_mean_confidence": mean_conf,
        "router_logit_std": logit_std,
        "router_logit_range": logit_range,
    }


@torch.no_grad()
def _probe_encoder(model: PhysicsHybridLlamaLM, batch: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Diagnose encoder digit classification on the current batch."""
    source = model.encoder.last_gt_encoder_logits if model.encoder.last_gt_encoder_logits else model.encoder.last_encoder_logits
    if not source:
        return {}

    correct_total = [0, 0]
    per_digit: dict[int, list[int]] = {d: [0, 0] for d in range(10)}
    per_group: dict[int, list[int]] = {}
    confidence_correct: list[float] = []
    confidence_wrong: list[float] = []

    for bi, logits_map in source.items():
        for gi in range(MAX_INPUT_GROUPS):
            val = int(batch["input_vals"][bi, gi].item())
            if val < 0:
                continue
            start = gi * MAX_DIGITS_PER_GROUP
            valid_info = []
            for j in range(MAX_DIGITS_PER_GROUP):
                p = int(batch["input_positions"][bi, start + j].item())
                ab = int(batch["input_abacus"][bi, start + j].item())
                if p >= 0:
                    valid_info.append((p, ab))
            width = len(valid_info)
            if width == 0:
                continue
            digits = [int(c) for c in f"{val:0{width}d}"]
            for digit_idx, (pos, ab) in enumerate(valid_info):
                key = pos * 1000 + ab
                if key not in logits_map:
                    continue
                logit = logits_map[key]
                pred_digit = int(logit.argmax().item())
                true_digit = digits[digit_idx]
                is_correct = pred_digit == true_digit

                correct_total[0] += int(is_correct)
                correct_total[1] += 1
                per_digit[true_digit][0] += int(is_correct)
                per_digit[true_digit][1] += 1

                if gi not in per_group:
                    per_group[gi] = [0, 0]
                per_group[gi][0] += int(is_correct)
                per_group[gi][1] += 1

                prob = torch.softmax(logit.float(), dim=-1)
                conf = float(prob[true_digit].item())
                if is_correct:
                    confidence_correct.append(conf)
                else:
                    confidence_wrong.append(conf)

    if correct_total[1] == 0:
        return {}

    return {
        "enc_acc": correct_total[0] / correct_total[1],
        "enc_n": correct_total[1],
        "enc_per_digit": {d: c / max(t, 1) for d, (c, t) in per_digit.items() if t > 0},
        "enc_per_digit_n": {d: t for d, (_, t) in per_digit.items() if t > 0},
        "enc_per_group": {g: c / max(t, 1) for g, (c, t) in per_group.items()},
        "enc_per_group_n": {g: t for g, (_, t) in per_group.items()},
        "enc_conf_correct": sum(confidence_correct) / max(len(confidence_correct), 1),
        "enc_conf_wrong": sum(confidence_wrong) / max(len(confidence_wrong), 1) if confidence_wrong else 0.0,
    }


def _print_probe(step: str, probe: dict[str, Any], prefix: str) -> None:
    if not probe:
        return
    lines = [f"  [{prefix} probe @ {step}]"]
    for k, v in probe.items():
        if isinstance(v, float):
            lines.append(f"    {k}: {v:.4f}")
        elif isinstance(v, dict):
            items = ", ".join(f"{kk}:{vv:.2f}" if isinstance(vv, float) else f"{kk}:{vv}" for kk, vv in sorted(v.items()))
            lines.append(f"    {k}: {{{items}}}")
        else:
            lines.append(f"    {k}: {v}")
    print("\n".join(lines), flush=True)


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


def _freeze_for_phase(model: PhysicsHybridLlamaLM, phase: int):
    """Freeze/unfreeze parameters according to the phase curriculum."""
    for p in model.parameters():
        p.requires_grad = True

    if phase == 1:
        for name, p in model.named_parameters():
            if "encoder." in name or "solver_decoder." in name:
                p.requires_grad = False
    else:
        model.freeze_middle_layers()


# ---------------------------------------------------------------------------
# Mixed batch generator with equation filtering
# ---------------------------------------------------------------------------

class FilteredPhysicsMixedBatchGenerator:
    """Like PhysicsMixedBatchGenerator but can filter to specific equation types."""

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
            sum(self.encoder.build_sample(random.Random(seed + i))["attention_mask"])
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
        return self.rng.choice(ALL_EQ_TYPES)

    def next_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        from embedded_programs.data.physics import build_language_example
        examples = []
        solver_eligible = []
        for _ in range(batch_size):
            if self.rng.random() < self.prob:
                # Real word problem sample (solver-ineligible, but trains router + LM)
                if (self.real_wp_fraction > 0
                        and self.real_wp_records
                        and self.rng.random() < self.real_wp_fraction):
                    rec = self.rng.choice(self.real_wp_records)
                    eq = WP_TEMPLATE_TO_EQ_TYPE[rec["program_template"]]
                    examples.append(build_real_wp_sample(self.tokenizer, rec, eq))
                    solver_eligible.append(False)
                elif (self.router_all_equations and self.allowed_eq_types
                        and self.rng.random() < self.router_fraction):
                    eq = self.rng.choice(ALL_EQ_TYPES)
                    examples.append(self.encoder.build_sample(self.rng, eq_type=eq, training=True))
                    solver_eligible.append(eq in self.allowed_eq_types)
                else:
                    eq = self._pick_eq_type()
                    use_synth = self.synth_fraction > 0 and self.rng.random() < self.synth_fraction
                    tpls = SYNTH_TRAIN_TEMPLATES if use_synth else None
                    examples.append(self.encoder.build_sample(self.rng, eq_type=eq, templates=tpls, training=True))
                    solver_eligible.append(True)
            else:
                examples.append(build_language_example(self.language_source.next_chunk()))
                solver_eligible.append(True)
        batch = collate_examples(examples)
        batch["solver_eligible"] = torch.tensor(solver_eligible, dtype=torch.bool)
        return batch


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------

def train_phase(
    model: PhysicsHybridLlamaLM,
    generator,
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
    synth_fraction_schedule: tuple[float, float] | None = None,
    grad_accum: int = 4,
):
    """Run one training phase with gradient accumulation.

    Args:
        synth_fraction_schedule: If set, (start, end) synth_fraction values.
            The generator's synth_fraction is linearly ramped from start to end
            over the course of the phase.
        grad_accum: Number of micro-steps to accumulate gradients over before
            calling optimizer.step().
    """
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

    optimizer.zero_grad(set_to_none=True)

    for step in range(1, total_steps + 1):
        model.train()

        # Smooth synth_fraction ramp within the phase
        if synth_fraction_schedule is not None:
            wp_start, wp_end = synth_fraction_schedule
            t = (step - 1) / max(total_steps - 1, 1)
            generator.synth_fraction = wp_start + t * (wp_end - wp_start)

        batch = move_batch(generator.next_batch(batch_size), device)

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
            loss = main_loss + interface_loss

            # Scale by grad_accum for accumulation
            scaled_loss_main = main_loss / grad_accum
            scaled_loss_iface = interface_loss / grad_accum

            main_grads = torch.autograd.grad(scaled_loss_main, trainable, retain_graph=True, allow_unused=True)
            for param, grad in zip(trainable, main_grads):
                if grad is not None:
                    if param.grad is not None:
                        param.grad = param.grad + grad
                    else:
                        param.grad = grad

            if scaled_loss_iface.requires_grad:
                iface_grads = torch.autograd.grad(scaled_loss_iface, iface_params, allow_unused=True)
                for param, grad in zip(iface_params, iface_grads):
                    if grad is not None:
                        if param.grad is not None:
                            param.grad = param.grad + grad
                        else:
                            param.grad = grad
        else:
            loss = main_loss
            scaled_loss = loss / grad_accum
            scaled_loss.backward()
            dec_sup_w = 0.0

        # Step optimizer every grad_accum steps or at the final step
        if step % grad_accum == 0 or step == total_steps:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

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
            digit_info = ""
            if hybrid and model.encoder.last_output_digits:
                nc, nt = 0, 0
                for bi, digits in model.encoder.last_output_digits.items():
                    out_true = int(batch["output_val"][bi].item())
                    if out_true < 0:
                        continue
                    expected = number_to_digits(out_true, OUT_WIDTH)
                    nc += sum(int(e == a) for e, a in zip(expected, digits))
                    nt += len(expected)
                if nt > 0:
                    digit_info += f" phys_acc={nc}/{nt}"
            scale_info = f" dec_scale={record['dec_scale']:.3f}" if hybrid else ""
            print(
                f"[{phase_name} step {step}] loss={record['loss']:.4f} lm={record['lm_loss']:.4f} "
                f"rtr={record['router_loss']:.4f} irole={record['input_role_loss']:.4f} "
                f"orole={record['output_role_loss']:.4f} "
                f"enc={record['enc_loss']:.4f} dec_res={record['dec_res_loss']:.4f} "
                f"foc={record['focus_loss']:.4f} dsup={record['dec_sup_loss']:.4f}"
                f"{scale_info}{digit_info}",
                flush=True,
            )

        if hybrid and step % 50 == 0:
            rtr_probe = _probe_router(model, batch)
            enc_probe = _probe_encoder(model, batch)
            _print_probe(f"{phase_name} step {step}", rtr_probe, "ROUTER")
            _print_probe(f"{phase_name} step {step}", enc_probe, "ENCODER")
            probe_record = {"step": step}
            probe_record.update({f"rtr_{k}": v for k, v in rtr_probe.items() if isinstance(v, (int, float))})
            probe_record.update({f"enc_{k}": v for k, v in enc_probe.items() if isinstance(v, (int, float))})
            append_jsonl(RESULTS_DIR / phase_name / "probe_metrics.jsonl", probe_record)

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
                    print(f"Patience early stop at step {step}: no metric improved for {patience.evals_without_any_improvement} evals")
                    break
            plot_training_summary(RESULTS_DIR)


def _run_eval(
    model, tokenizer, device, val_chunks, phase_name, step, total_steps,
    eval_examples: int = 64,
    generator=None,
    batch_size: int = 32,
    eval_wp: bool = False,
) -> dict[str, float]:
    """Run evaluation across diverse equations (train + novel templates)."""
    # Train templates (default)
    results = []
    for eq in EVAL_EQ_TYPES:
        r = evaluate_physics(
            model, tokenizer, device, num_examples=eval_examples,
            eq_type=eq, seed=total_steps + step + eq,
        )
        results.append(r)
    avg_exact = sum(r["exact_match"] for r in results) / len(results)

    # Novel templates
    novel_results = []
    for eq in EVAL_EQ_TYPES:
        r = evaluate_physics(
            model, tokenizer, device, num_examples=eval_examples,
            eq_type=eq, seed=total_steps + step + eq + 500,
            templates=NOVEL_TEMPLATES,
        )
        novel_results.append(r)
    novel_avg = sum(r["exact_match"] for r in novel_results) / len(novel_results)

    ppl = evaluate_perplexity(model, val_chunks[:64], device)

    # Word problem evaluation (train + novel WP templates)
    synth_results, synth_novel_results = [], []
    if eval_wp:
        for eq in EVAL_EQ_TYPES:
            r = evaluate_physics(
                model, tokenizer, device, num_examples=eval_examples,
                eq_type=eq, seed=total_steps + step + eq + 1000,
                templates=SYNTH_TRAIN_TEMPLATES,
            )
            synth_results.append(r)
            r2 = evaluate_physics(
                model, tokenizer, device, num_examples=eval_examples,
                eq_type=eq, seed=total_steps + step + eq + 1500,
                templates=SYNTH_NOVEL_TEMPLATES,
            )
            synth_novel_results.append(r2)

    metrics = {
        "synth_train": avg_exact,
        "synth_novel": novel_avg,
        "ppl": ppl,
    }
    if synth_results:
        metrics["synth_train"] = sum(r["exact_match"] for r in synth_results) / len(synth_results)
    if synth_novel_results:
        metrics["synth_novel"] = sum(r["exact_match"] for r in synth_novel_results) / len(synth_novel_results)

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
    for eq, r in zip(EVAL_EQ_TYPES, novel_results):
        eval_record[f"eq{eq}_novel_exact"] = r["exact_match"]
    if synth_results:
        for eq, r in zip(EVAL_EQ_TYPES, synth_results):
            eval_record[f"eq{eq}_synth_exact"] = r["exact_match"]
    if synth_novel_results:
        for eq, r in zip(EVAL_EQ_TYPES, synth_novel_results):
            eval_record[f"eq{eq}_synth_novel_exact"] = r["exact_match"]
    append_jsonl(
        RESULTS_DIR / phase_name / "eval_probe.jsonl",
        eval_record,
    )
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Train Llama 3.2-1B + general physics hybrid (5-phase curriculum).")
    parser.add_argument("--config", type=str, default="scripts/train/configs/train_llama_physics.yaml")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, {"seed": args.seed})
    seed = cfg.get("seed", 2026)
    default_wd = cfg.get("weight_decay", 0.01)
    grad_accum = cfg.get("grad_accum", 4)
    p1 = cfg.get("phase1", {})
    p2 = cfg.get("phase2", {})
    p3 = cfg.get("phase3", {})

    global RESULTS_DIR, PLOT_EVERY
    PLOT_EVERY = cfg.get("plot_every", 100)
    setup_environment()
    set_global_seed(seed)
    tokenizer = load_llama_tokenizer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Verify digit tokenization: bare digits "0"–"9" must each be single tokens.
    for d in range(10):
        ids = tokenizer.encode(f"{d}", add_special_tokens=False)
        assert len(ids) == 1, (
            f"Llama tokenizer encodes '{d}' as {ids} ({len(ids)} tokens), "
            f"expected single token. Physics digit supervision requires single-token digits."
        )
    digit_token_ids_check = [tokenizer.encode(f" {d}", add_special_tokens=False)[-1] for d in range(10)]
    print(f"Digit tokenization check passed. Digit token IDs: {digit_token_ids_check}")

    RESULTS_DIR = timestamped_results_dir("llama_physics")
    setup_log_tee(RESULTS_DIR)
    paths_cfg = cfg.get("paths", {})
    models_dir = Path(paths_cfg.get("models_dir", "/home/data/models/embedded_programs/llama_physics"))
    models_dir.mkdir(parents=True, exist_ok=True)

    print("Loading language data...")
    lang_train = load_or_prepare_language_chunks(tokenizer, "train", tokenizer_name="llama")
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256, tokenizer_name="llama")

    # -----------------------------------------------------------------------
    # Phase 1: Baseline Llama (no program)
    # -----------------------------------------------------------------------
    phase1_ckpt = models_dir / "phase1_baseline.pt"
    if not phase1_ckpt.exists():
        print("\n=== Phase 1: Baseline Llama 3.2-1B on physics + language ===")
        baseline = BaselineLlamaLM()
        gen1 = PhysicsMixedBatchGenerator(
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
            grad_accum=p1.get("grad_accum", grad_accum),
        )
        phase1_ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"llama_state_dict": baseline.model.state_dict()}, phase1_ckpt)
        print(f"  Phase 1 checkpoint saved to {phase1_ckpt}")
    else:
        print(f"\n=== Phase 1 checkpoint found at {phase1_ckpt}, skipping ===")

    # -----------------------------------------------------------------------
    # Phase 2: Warm-start on simple equations (all components)
    # -----------------------------------------------------------------------
    phase2_ckpt = models_dir / "phase2_warmstart.pt"
    if not phase2_ckpt.exists():
        print("\n=== Phase 2: Warm-start on simple equations ===")
        model = PhysicsHybridLlamaLM(encoder_layer=ENCODER_LAYER, decoder_layer=DECODER_LAYER)
        model.load_baseline_checkpoint(phase1_ckpt)
        gen2 = FilteredPhysicsMixedBatchGenerator(
            tokenizer, lang_train,
            target_fraction=p2.get("physics_fraction", 0.50),
            seed=seed + 22,
            allowed_eq_types=SIMPLE_EQ_TYPES,
            router_all_equations=True,
        )
        train_phase(
            model=model, generator=gen2, device=device,
            tokenizer=tokenizer, val_chunks=lang_val,
            total_steps=p2.get("total_steps", 1500),
            batch_size=p2.get("batch_size", 24),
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
            grad_accum=p2.get("grad_accum", grad_accum),
        )
        model.save_checkpoint(phase2_ckpt)
        print(f"  Phase 2 checkpoint saved to {phase2_ckpt}")
    else:
        print(f"\n=== Phase 2 checkpoint found at {phase2_ckpt}, skipping ===")

    # -----------------------------------------------------------------------
    # Phase 3: Full training (all equations + hard-example mining)
    # -----------------------------------------------------------------------
    phase3_ckpt = models_dir / "phase3_final.pt"
    eq_weights: dict[int, float] = {}

    if phase3_ckpt.exists():
        print(f"\n=== Phase 3 checkpoint found at {phase3_ckpt}, skipping ===")
        model = PhysicsHybridLlamaLM(encoder_layer=ENCODER_LAYER, decoder_layer=DECODER_LAYER)
        model.load_checkpoint(phase3_ckpt)
        model.to(device)
    else:
        print("\n=== Phase 3: Full training (all equations) ===")
        model = PhysicsHybridLlamaLM(encoder_layer=ENCODER_LAYER, decoder_layer=DECODER_LAYER)
        model.load_checkpoint(phase2_ckpt)
        model.to(device)

        total_steps_p3 = p3.get("total_steps", 5000)
        half_steps = total_steps_p3 // 2

        digit_token_ids = [tokenizer.encode(f" {d}", add_special_tokens=False)[-1] for d in range(10)]

        gen3_first = FilteredPhysicsMixedBatchGenerator(
            tokenizer, lang_train,
            target_fraction=p3.get("physics_fraction", 0.70),
            seed=seed + 33,
        )
        train_phase(
            model=model, generator=gen3_first, device=device,
            tokenizer=tokenizer, val_chunks=lang_val,
            total_steps=half_steps,
            batch_size=p3.get("batch_size", 16),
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
            grad_accum=p3.get("grad_accum", grad_accum),
        )

        # Second half: hard-example mining
        print("  Measuring per-equation accuracy for hard-example mining...")
        model.eval()
        with torch.no_grad():
            for eq in ALL_EQ_TYPES:
                r = evaluate_physics(model, tokenizer, device, 64, eq, seed + 600 + eq)
                acc = r["exact_match"]
                eq_weights[eq] = max(1.0, 5.0 * (1.0 - acc))
                print(f"    {EQ_NAMES[eq]}: exact={acc:.3f} -> weight={eq_weights[eq]:.2f}")
                torch.cuda.empty_cache()
        model.train()

        gen3_hard = FilteredPhysicsMixedBatchGenerator(
            tokenizer, lang_train,
            target_fraction=p3.get("physics_fraction", 0.70),
            seed=seed + 44,
            eq_weights=eq_weights,
        )
        train_phase(
            model=model, generator=gen3_hard, device=device,
            tokenizer=tokenizer, val_chunks=lang_val,
            total_steps=total_steps_p3 - half_steps,
            batch_size=p3.get("batch_size", 16),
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
            grad_accum=p3.get("grad_accum", grad_accum),
        )

        model.save_checkpoint(phase3_ckpt)
        print(f"  Phase 3 checkpoint saved to {phase3_ckpt}")

    # -----------------------------------------------------------------------
    # Phase 4: Word problem ramp-in (single phase, smooth ramp)
    # -----------------------------------------------------------------------
    p4 = cfg.get("phase4", {})
    phase4_ckpt = models_dir / "phase4_wp.pt"
    total_steps_p4 = p4.get("total_steps", 0)
    if total_steps_p4 > 0 and not phase4_ckpt.exists():
        print("\n=== Phase 4: Synthetic word problem ramp-in ===")
        synth_fraction_start = p4.get("synth_fraction_start", 0.0)
        synth_fraction_end = p4.get("synth_fraction_end", 0.5)
        print(f"  synth_fraction: {synth_fraction_start:.2f} → {synth_fraction_end:.2f} over {total_steps_p4} steps")

        gen4 = FilteredPhysicsMixedBatchGenerator(
            tokenizer, lang_train,
            target_fraction=p4.get("physics_fraction", 0.70),
            seed=seed + 55,
            eq_weights=eq_weights if eq_weights else None,
            synth_fraction=synth_fraction_start,
        )
        train_phase(
            model=model, generator=gen4, device=device,
            tokenizer=tokenizer, val_chunks=lang_val,
            total_steps=total_steps_p4,
            batch_size=p4.get("batch_size", 16),
            base_lr=p4.get("base_lr", 2e-6),
            interface_lr=p4.get("interface_lr", 1e-4),
            warmup_steps=p4.get("warmup_steps", 100),
            eval_every=p4.get("eval_every", 500),
            phase_name="phase4", phase_num=4,
            patience_steps=p4.get("patience_steps"),
            checkpoint_path=phase4_ckpt,
            eval_examples=p4.get("eval_examples", 8),
            log_every=cfg.get("log_every", 100),
            weight_decay=p4.get("weight_decay", default_wd),
            eval_wp=True,
            synth_fraction_schedule=(synth_fraction_start, synth_fraction_end),
            grad_accum=p4.get("grad_accum", grad_accum),
        )

        model.save_checkpoint(phase4_ckpt)
        print(f"  Phase 4 checkpoint saved to {phase4_ckpt}")
    elif phase4_ckpt.exists():
        print(f"\n=== Phase 4 checkpoint found at {phase4_ckpt}, skipping ===")
        model = PhysicsHybridLlamaLM(encoder_layer=ENCODER_LAYER, decoder_layer=DECODER_LAYER)
        model.load_checkpoint(phase4_ckpt)
        model.to(device)

    # -----------------------------------------------------------------------
    # Phase 5: Real word problem ramp-in (desimfj/PHYSICS)
    # -----------------------------------------------------------------------
    p5 = cfg.get("phase5", {})
    phase5_ckpt = models_dir / "phase5_real_wp.pt"
    total_steps_p5 = p5.get("total_steps", 0)
    if total_steps_p5 > 0 and not phase5_ckpt.exists():
        print("\n=== Phase 5: Real word problem ramp-in ===")

        # Prepare and load real word problems filtered to supported equations
        print("  Preparing word problem datasets...")
        prepare_word_problem_datasets()
        all_wp_records = load_word_problem_records(
            split="train", datasets=["physics"], domains=["physics"],
        )
        wp_records = [
            r for r in all_wp_records
            if r.get("program_template") in SUPPORTED_WP_TEMPLATES
        ]
        print(f"  Loaded {len(wp_records)} real word problems ({len(all_wp_records)} total, "
              f"{len(all_wp_records) - len(wp_records)} filtered out)")
        if not wp_records:
            print("  WARNING: No real word problems matched supported equations, skipping phase 5")
        else:
            # Count per-equation distribution
            eq_dist: dict[str, int] = {}
            for r in wp_records:
                tpl = r["program_template"]
                eq_dist[tpl] = eq_dist.get(tpl, 0) + 1
            for tpl, count in sorted(eq_dist.items()):
                print(f"    {tpl}: {count}")

            real_wp_start = p5.get("real_wp_fraction_start", 0.0)
            real_wp_end = p5.get("real_wp_fraction_end", 0.3)
            synth_frac = p5.get("synth_fraction", 0.3)
            n_ramp_stages = p5.get("ramp_stages", 5)
            steps_per_stage = total_steps_p5 // n_ramp_stages

            for stage_i in range(n_ramp_stages):
                t = stage_i / max(1, n_ramp_stages - 1)
                real_wp_frac = real_wp_start + t * (real_wp_end - real_wp_start)
                print(f"  Stage {stage_i + 1}/{n_ramp_stages}: "
                      f"real_wp={real_wp_frac:.2f} synth={synth_frac:.2f}")

                gen5 = FilteredPhysicsMixedBatchGenerator(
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
                    batch_size=p5.get("batch_size", 16),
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
                    grad_accum=p5.get("grad_accum", grad_accum),
                )

            model.save_checkpoint(phase5_ckpt)
            print(f"  Phase 5 checkpoint saved to {phase5_ckpt}")
    elif phase5_ckpt.exists():
        print(f"\n=== Phase 5 checkpoint found at {phase5_ckpt}, skipping ===")
        model = PhysicsHybridLlamaLM(encoder_layer=ENCODER_LAYER, decoder_layer=DECODER_LAYER)
        model.load_checkpoint(phase5_ckpt)
        model.to(device)

    # -----------------------------------------------------------------------
    # Final Evaluation
    # -----------------------------------------------------------------------
    print("\n=== Final Evaluation ===")

    eval_cfg = cfg.get("eval", {})
    final_eval_examples = eval_cfg.get("final_num_examples", 256)
    print(f"\n  --- Per-equation accuracy (learned pipeline, {final_eval_examples} examples) ---")
    template_sets = [("train", TRAIN_TEMPLATES), ("novel", NOVEL_TEMPLATES)]
    if total_steps_p4 > 0 or total_steps_p5 > 0:
        template_sets += [("synth_train", SYNTH_TRAIN_TEMPLATES), ("synth_novel", SYNTH_NOVEL_TEMPLATES)]
    for eq_type in ALL_EQ_TYPES:
        for label, tpls in template_sets:
            r = evaluate_physics(model, tokenizer, device, final_eval_examples, eq_type, 2026 + 600 + eq_type, tpls)
            print(f"  {EQ_NAMES[eq_type]} ({label}): exact={r['exact_match']:.3f} digit_acc={r['digit_accuracy']:.3f}")

    # Real word problem evaluation
    print("\n  --- Real word problem evaluation ---")
    prepare_word_problem_datasets()
    test_wp_records_all = load_word_problem_records(
        split="test", datasets=["physics"], domains=["physics"],
    )
    test_wp_records = [
        r for r in test_wp_records_all
        if r.get("program_template") in SUPPORTED_WP_TEMPLATES
    ]
    if test_wp_records:
        real_wp_result = evaluate_real_wp(model, tokenizer, device, test_wp_records[:final_eval_examples])
        print(f"  Real WP: exact={real_wp_result['exact_match']:.3f} (n={real_wp_result['count']})")
        for tpl, stats in real_wp_result["per_template"].items():
            acc = stats["correct"] / max(stats["total"], 1)
            print(f"    {tpl}: {acc:.3f} ({stats['correct']}/{stats['total']})")
    else:
        real_wp_result = None
        print("  No compatible test word problems found")

    ppl_after = evaluate_perplexity(model, lang_val, device)
    print(f"\n  Final perplexity: {ppl_after:.2f}")

    results: dict[str, Any] = {"perplexity": ppl_after}
    for eq_type in ALL_EQ_TYPES:
        results[f"{EQ_NAMES[eq_type]}"] = evaluate_physics(model, tokenizer, device, 500, eq_type, 2026 + 800 + eq_type)
    if real_wp_result:
        results["real_wp"] = real_wp_result
    results_path = RESULTS_DIR / "final_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {results_path}")
    plot_training_summary(RESULTS_DIR)


if __name__ == "__main__":
    main()

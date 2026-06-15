"""Train Llama 3.2 1B + two-layer Spirit20 (encoder at early layer, decoder at late layer).

Architecture:
  Spirit20LlamaLM splices a Spirit20LlamaEncoder into an early Llama layer
  (layer 4) and a Spirit20LlamaDecoder into a late layer (layer 15).  The encoder
  reads operand digits and runs the frozen Spirit20Adder; the decoder uses
  cross-attention to inject per-position digit information into hidden states.
  Layers 0-3 are frozen (pretrained abstraction feeding template-invariant
  features to detector), layers 5-14 frozen, layers 4, 15, lm_head trained.

3-phase curriculum:
  Phase 1: Reuse existing baseline checkpoint (phase1_final.pt from single-layer run).
  Phase 2: Two-layer hybrid training with scheduled sampling.
           Loss = main + arith + enc_sup + detector.  Detector_prob ramps from
           0 → max_detector_prob over training to force robustness to imperfect detection.
  Phase 3: Detector fine-tuning with detector_prob=1.0 (pure detector, no ground-truth),
           diverse templates, frozen backbone.

Config: scripts/train/configs/train_llama_addition.yaml
"""
import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from embedded_programs.config_loader import load_config
from embedded_programs.constants import (
    ARITHMETIC_FOCUS_WEIGHT,
    DECODER_SUP_WEIGHT,
    DETECTOR_SUP_WEIGHT,
    DETECTOR_TEMPLATES,
    DTYPE,
    ENCODER_SUP_WEIGHT,
    MODELS_ROOT,
    NOVEL_TEMPLATES,
    TRAIN_TEMPLATES,
)
from embedded_programs.data.batches import MixedBatchGenerator, move_batch
from embedded_programs.data.language import load_or_prepare_language_chunks
from embedded_programs.evaluation import evaluate_arithmetic, evaluate_perplexity
from embedded_programs.models.addition.llama_addition import Spirit20LlamaLM
from embedded_programs.runtime import load_llama_tokenizer, set_global_seed, setup_environment
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import arithmetic_focus_loss, PatienceTracker
from embedded_programs.visualization import plot_training_summary

RESULTS_DIR: Path  # set in main()
PLOT_EVERY: int = 100  # set in main()
ALL_TEMPLATES = TRAIN_TEMPLATES + NOVEL_TEMPLATES + DETECTOR_TEMPLATES


def run_diagnostic_probe(
    model: Spirit20LlamaLM,
    tokenizer,
    device: torch.device,
    templates: tuple,
    label: str,
    num_examples: int = 16,
    seed: int = 42,
) -> dict[str, float]:
    """Run diagnostic probe on a set of templates.

    Generates arithmetic batches, runs forward pass to populate hidden states,
    then calls encoder.diagnostic_probe to measure detector/classifier/program accuracy.
    """
    from embedded_programs.data.addition import AdditionEncoder
    from embedded_programs.data.batches import collate_examples

    model.eval()
    encoder_module = AdditionEncoder(tokenizer)
    rng = __import__("random").Random(seed)

    # Build batch of arithmetic-only examples
    samples = []
    for _ in range(num_examples):
        samples.append(encoder_module.build_sample(rng, templates, width=10, training=True))

    batch = collate_examples(samples)
    batch = move_batch(batch, device)

    # Forward pass to populate early_hidden_states
    prev_det_prob = model.encoder.detector_prob
    model.encoder.set_detector_prob(0.0)  # Use GT for the forward pass
    with torch.no_grad():
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            model(batch)

    # Run diagnostic on cached early hidden states
    if model.state.early_hidden_states is not None:
        with torch.autocast(device_type="cuda", enabled=False):
            result = model.encoder.diagnostic_probe(model.state.early_hidden_states, batch)
    else:
        result = {}

    model.encoder.set_detector_prob(prev_det_prob)
    model.train()

    if result:
        print(
            f"  [PROBE {label}] det_pos={result['det_pos_match']:.3f} "
            f"digit_R={result['det_digit_recall']:.3f} digit_P={result['det_digit_prec']:.3f} "
            f"n_pred={result['det_n_pred']:.0f} "
            f"prog_gt={result['prog_acc_gt']:.3f} prog_det={result['prog_acc_det']:.3f} "
            f"digit_cls={result['digit_cls_acc']:.3f}",
            flush=True,
        )
    return result


def train_phase2(
    model: Spirit20LlamaLM,
    generator: MixedBatchGenerator,
    device: torch.device,
    tokenizer,
    val_chunks: torch.Tensor,
    cfg: dict,
    seed: int,
    digit_token_ids: list[int] | None = None,
) -> int:
    total_steps = cfg.get("total_steps", 3000)
    batch_size = cfg.get("batch_size", 16)
    lm_lr = cfg.get("lm_lr", 1e-5)
    interface_lr = cfg.get("interface_lr", 3e-4)
    warmup_steps = cfg.get("warmup_steps", 200)
    eval_every = cfg.get("eval_every", 200)
    grad_accum = cfg.get("grad_accum", 4)
    eval_examples = cfg.get("eval_examples", 16)
    detector_arith_fraction = cfg.get("detector_arith_fraction", 0.8)
    max_detector_prob = cfg.get("max_detector_prob", 0.7)
    patience_steps = cfg.get("patience_steps")
    log_every = cfg.get("log_every", 100)

    boost_max = cfg.get("boost_max", 20.0)
    boost_rampdown_start = cfg.get("boost_rampdown_start", 1000)
    boost_rampdown_end = cfg.get("boost_rampdown_end", 2000)

    model.to(device)
    model.model.gradient_checkpointing_enable()
    model.freeze_middle_layers()

    # Log trainable parameter counts
    interface_params, llm_params = model.trainable_parameter_groups()
    print(f"Interface params: {sum(p.numel() for p in interface_params):,}")
    print(f"LLM params: {sum(p.numel() for p in llm_params):,}")
    print(f"Frozen params: {sum(p.numel() for p in model.parameters() if not p.requires_grad):,}")

    # Verify only layers 0,1,14,15 have gradients
    for i, layer in enumerate(model.model.model.layers):
        has_grad = any(p.requires_grad for p in layer.parameters())
        tag = "TRAIN" if has_grad else "FROZEN"
        print(f"  Layer {i:2d}: {tag}")

    # Detector supervision generator uses all templates for diversity
    detector_generator = MixedBatchGenerator(
        tokenizer, generator.language_source.chunks,
        target_fraction=detector_arith_fraction,
        seed=seed + 5000, templates=ALL_TEMPLATES,
    )

    trainable_params = llm_params + interface_params
    optimizer = AdamW(
        [
            {"params": llm_params, "lr": lm_lr, "weight_decay": 0.01},
            {"params": interface_params, "lr": interface_lr, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.999),
        fused=torch.cuda.is_available(),
    )

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = LambdaLR(optimizer, schedule)

    metrics_path = RESULTS_DIR / "phase2" / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    p2_patience: PatienceTracker | None = None
    if patience_steps is not None:
        p2_patience = PatienceTracker(patience_steps, eval_every)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    final_step = total_steps
    for step in range(1, total_steps + 1):
        # Scheduled sampling: ramp detector_prob from 0 → max_detector_prob after warmup
        if step <= warmup_steps:
            det_prob = 0.0
        else:
            ramp_progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
            det_prob = min(ramp_progress * max_detector_prob, max_detector_prob)
        model.encoder.set_detector_prob(det_prob)

        # Logit boost rampdown: full boost early, anneal to 0
        if step < boost_rampdown_start:
            cur_boost = boost_max
        elif step >= boost_rampdown_end:
            cur_boost = 0.0
        else:
            ramp = (step - boost_rampdown_start) / max(boost_rampdown_end - boost_rampdown_start, 1)
            cur_boost = boost_max * (1.0 - ramp)
        if digit_token_ids is not None:
            model.set_boost(cur_boost, digit_token_ids)

        batch = move_batch(generator.next_batch(batch_size), device)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            arith_loss = arithmetic_focus_loss(outputs.logits, batch)
            encoder_sup_loss = model.encoder.encoder_supervision_loss(batch)
            detector_loss = model.encoder.expression_detector_loss(batch)
            rp_loss = model.encoder.result_predictor_loss(batch)
            dec_res_loss = (
                model.decoder_residual_loss(digit_token_ids)
                if digit_token_ids is not None
                else torch.tensor(0.0, device=device)
            )
            loss = (
                main_loss
                + ARITHMETIC_FOCUS_WEIGHT * arith_loss
                + ENCODER_SUP_WEIGHT * encoder_sup_loss
                + DETECTOR_SUP_WEIGHT * detector_loss
                + 1.0 * rp_loss
                + DECODER_SUP_WEIGHT * dec_res_loss
            )

        # Gradient routing: main_loss → all trainable; interface losses → interface only
        interface_only_loss = torch.tensor(0.0, device=device)
        if arith_loss.requires_grad:
            interface_only_loss = interface_only_loss + ARITHMETIC_FOCUS_WEIGHT * arith_loss
        if encoder_sup_loss.requires_grad:
            interface_only_loss = interface_only_loss + ENCODER_SUP_WEIGHT * encoder_sup_loss
        if detector_loss.requires_grad:
            interface_only_loss = interface_only_loss + DETECTOR_SUP_WEIGHT * detector_loss
        if rp_loss.requires_grad:
            interface_only_loss = interface_only_loss + 1.0 * rp_loss
        if dec_res_loss.requires_grad:
            interface_only_loss = interface_only_loss + DECODER_SUP_WEIGHT * dec_res_loss
        interface_only_loss = interface_only_loss / grad_accum

        retain_graph = bool(interface_only_loss.requires_grad)
        scaled_main = main_loss / grad_accum
        main_grads = torch.autograd.grad(
            scaled_main, trainable_params, retain_graph=retain_graph, allow_unused=True
        )
        for parameter, grad in zip(trainable_params, main_grads):
            if grad is None:
                continue
            if parameter.grad is None:
                parameter.grad = grad
            else:
                parameter.grad.add_(grad)
        if interface_only_loss.requires_grad:
            iface_grads = torch.autograd.grad(
                interface_only_loss, interface_params, allow_unused=True
            )
            for parameter, grad in zip(interface_params, iface_grads):
                if grad is None:
                    continue
                if parameter.grad is None:
                    parameter.grad = grad
                else:
                    parameter.grad.add_(grad)
        # Diverse-template detector supervision
        saved_state_encoder_logits = dict(model.state.encoder_logits)
        saved_state_output_digits = dict(model.state.output_digits)
        saved_early_hidden = model.state.early_hidden_states
        det_batch = move_batch(detector_generator.next_batch(batch_size), device)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                model(det_batch)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            diverse_det_loss = model.encoder.expression_detector_loss(det_batch)
        if diverse_det_loss.requires_grad:
            (DETECTOR_SUP_WEIGHT * diverse_det_loss / grad_accum).backward()
        # Restore state for logging
        model.state.encoder_logits = saved_state_encoder_logits
        model.state.output_digits = saved_state_output_digits
        model.state.early_hidden_states = saved_early_hidden

        if step % grad_accum == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        record = {
            "step": step,
            "loss": float(loss.detach().item()),
            "lm_loss": float(main_loss.detach().item()),
            "arith_loss": float(arith_loss.detach().item()),
            "enc_sup": float(encoder_sup_loss.detach().item()),
            "det_loss": float(detector_loss.detach().item()),
            "rp_loss": float(rp_loss.detach().item()),
            "div_det": float(diverse_det_loss.detach().item()),
            "dec_res": float(dec_res_loss.detach().item()),
            "dec_scale": float(model.decoder_module.logit_scale.detach().item()),
            "det_prob": det_prob,
            "boost": cur_boost,
        }
        with open(metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % log_every == 0 or step == 1:
            bls = float(model.decoder_module.logit_scale.detach().item())
            digit_info = ""
            if model.state.output_digits:
                od = model.state.output_digits
                n_correct = 0
                n_total = 0
                for bi, digits in od.items():
                    a_val = int(batch["a"][bi].item())
                    b_val = int(batch["b"][bi].item())
                    if a_val < 0 or b_val < 0:
                        continue
                    w = int(batch["width"][bi].item())
                    expected = [int(c) for c in f"{a_val + b_val:0{w+1}d}"]
                    actual_reversed = list(reversed(digits))
                    n_correct += sum(int(e == a) for e, a in zip(expected, actual_reversed))
                    n_total += len(expected)
                digit_info = f" prog_acc={n_correct}/{n_total}"
            print(
                f"[step {step}] loss={loss.item():.4f} lm={main_loss.item():.4f} "
                f"arith={arith_loss.item():.4f} enc_sup={encoder_sup_loss.item():.4f} "
                f"det={detector_loss.item():.4f} rp={rp_loss.item():.4f} "
                f"dec_res={dec_res_loss.item():.4f} "
                f"dec_scale={bls:.3f} boost={cur_boost:.1f} "
                f"det_prob={det_prob:.3f}{digit_info}",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            train_probe = evaluate_arithmetic(
                model, tokenizer, device,
                num_examples=eval_examples, templates=TRAIN_TEMPLATES,
                seed=total_steps + step,
            )
            novel_probe = evaluate_arithmetic(
                model, tokenizer, device,
                num_examples=eval_examples, templates=NOVEL_TEMPLATES,
                seed=total_steps + step + 1,
            )
            ppl = evaluate_perplexity(model, val_chunks[:16], device)
            print(
                f"  [EVAL step {step}] "
                f"train_exact={train_probe['exact_match']:.3f} train_digit={train_probe['digit_accuracy']:.3f} "
                f"novel_exact={novel_probe['exact_match']:.3f} novel_digit={novel_probe['digit_accuracy']:.3f} "
                f"ppl={ppl:.2f}",
                flush=True,
            )

            # Diagnostic probes: detector/classifier/program accuracy on train vs novel
            train_diag = run_diagnostic_probe(
                model, tokenizer, device, TRAIN_TEMPLATES, "train", seed=total_steps + step + 100,
            )
            novel_diag = run_diagnostic_probe(
                model, tokenizer, device, NOVEL_TEMPLATES, "novel", seed=total_steps + step + 200,
            )

            eval_record = {
                "step": step,
                "train_exact": train_probe["exact_match"],
                "train_digit": train_probe["digit_accuracy"],
                "novel_exact": novel_probe["exact_match"],
                "novel_digit": novel_probe["digit_accuracy"],
                "ppl": ppl,
            }
            if train_diag:
                eval_record.update({f"train_{k}": v for k, v in train_diag.items()})
            if novel_diag:
                eval_record.update({f"novel_{k}": v for k, v in novel_diag.items()})
            eval_path = RESULTS_DIR / "phase2" / "eval_probe.jsonl"
            with open(eval_path, "a") as f:
                f.write(json.dumps(eval_record) + "\n")

            if p2_patience is not None:
                p2_patience.update(step, exact_match=train_probe["exact_match"])
                if p2_patience.should_stop():
                    print(f"  Patience early stop at step {step}")
                    path = MODELS_ROOT / "llama_addition" / f"phase2_step{step}.pt"
                    model.save_checkpoint(path)
                    model.model.gradient_checkpointing_disable()
                    final_step = step
                    return final_step

            if train_probe["exact_match"] >= 1.0 and novel_probe["exact_match"] >= 1.0:
                print(f"Early stopping at step {step}: train_exact=1.0, novel_exact=1.0")
                path = MODELS_ROOT / "llama_addition" / f"phase2_step{step}.pt"
                model.save_checkpoint(path)
                model.model.gradient_checkpointing_disable()
                final_step = step
                return final_step
            plot_training_summary(RESULTS_DIR)
            model.train()

    model.model.gradient_checkpointing_disable()
    return final_step


def train_phase3(
    model: Spirit20LlamaLM,
    generator: MixedBatchGenerator,
    device: torch.device,
    tokenizer,
    val_chunks: torch.Tensor,
    cfg: dict,
    seed: int,
    digit_token_ids: list[int] | None = None,
) -> int:
    """Phase 3: detector-focused fine-tuning with diverse templates, frozen backbone."""
    total_steps = cfg.get("total_steps", 2000)
    batch_size = cfg.get("batch_size", 16)
    lm_lr = cfg.get("lm_lr", 0.0)
    interface_lr = cfg.get("interface_lr", 1e-4)
    warmup_steps = cfg.get("warmup_steps", 100)
    eval_every = cfg.get("eval_every", 200)
    grad_accum = cfg.get("grad_accum", 4)
    eval_examples = cfg.get("eval_examples", 16)
    detector_arith_fraction = cfg.get("detector_arith_fraction", 0.9)
    detector_prob = cfg.get("detector_prob", 1.0)
    log_every = cfg.get("log_every", 100)

    model.to(device)
    model.model.gradient_checkpointing_enable()

    # Phase 3: pure detector mode — no ground-truth positions, no boost
    model.encoder.set_detector_prob(detector_prob)
    model.set_boost(0.0, digit_token_ids or [])
    print(f"Phase 3 detector_prob={detector_prob}")

    detector_generator = MixedBatchGenerator(
        tokenizer, generator.language_source.chunks,
        target_fraction=detector_arith_fraction,
        seed=seed + 9000, templates=ALL_TEMPLATES,
    )

    interface_params, llm_params = model.trainable_parameter_groups()
    param_groups = [
        {"params": interface_params, "lr": interface_lr, "weight_decay": 0.01},
    ]
    if lm_lr > 0:
        param_groups.append({"params": llm_params, "lr": lm_lr, "weight_decay": 0.01})
    trainable_params = interface_params + (llm_params if lm_lr > 0 else [])

    optimizer = AdamW(param_groups, betas=(0.9, 0.999), fused=torch.cuda.is_available())

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = LambdaLR(optimizer, schedule)

    metrics_path = RESULTS_DIR / "phase3" / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    model.train()
    # Freeze backbone if lm_lr is 0
    if lm_lr == 0:
        for p in llm_params:
            p.requires_grad_(False)

    optimizer.zero_grad(set_to_none=True)
    final_step = total_steps
    for step in range(1, total_steps + 1):
        batch = move_batch(generator.next_batch(batch_size), device)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            encoder_sup_loss = model.encoder.encoder_supervision_loss(batch)
            detector_loss = model.encoder.expression_detector_loss(batch)
            rp_loss = model.encoder.result_predictor_loss(batch)
            dec_res_loss = (
                model.decoder_residual_loss(digit_token_ids)
                if digit_token_ids is not None
                else torch.tensor(0.0, device=device)
            )
            loss = (
                main_loss
                + ENCODER_SUP_WEIGHT * encoder_sup_loss
                + DETECTOR_SUP_WEIGHT * detector_loss
                + 1.0 * rp_loss
                + DECODER_SUP_WEIGHT * dec_res_loss
            )
            scaled_loss = loss / grad_accum
        scaled_loss.backward()

        # Diverse-template detector supervision
        saved_state_encoder_logits = dict(model.state.encoder_logits)
        saved_state_output_digits = dict(model.state.output_digits)
        saved_early_hidden = model.state.early_hidden_states
        det_batch = move_batch(detector_generator.next_batch(batch_size), device)
        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                model(det_batch)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            diverse_det_loss = model.encoder.expression_detector_loss(det_batch)
        if diverse_det_loss.requires_grad:
            (DETECTOR_SUP_WEIGHT * diverse_det_loss / grad_accum).backward()
        model.state.encoder_logits = saved_state_encoder_logits
        model.state.output_digits = saved_state_output_digits
        model.state.early_hidden_states = saved_early_hidden

        if step % grad_accum == 0:
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        record = {
            "step": step,
            "loss": float(loss.detach().item()),
            "lm_loss": float(main_loss.detach().item()),
            "enc_sup": float(encoder_sup_loss.detach().item()),
            "det_loss": float(detector_loss.detach().item()),
            "rp_loss": float(rp_loss.detach().item()),
            "div_det": float(diverse_det_loss.detach().item()),
            "dec_res": float(dec_res_loss.detach().item()),
            "dec_scale": float(model.decoder_module.logit_scale.detach().item()),
        }
        with open(metrics_path, "a") as f:
            f.write(json.dumps(record) + "\n")

        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % log_every == 0 or step == 1:
            print(
                f"[step {step}] loss={loss.item():.4f} lm={main_loss.item():.4f} "
                f"enc_sup={encoder_sup_loss.item():.4f} det={detector_loss.item():.4f} "
                f"rp={rp_loss.item():.4f} dec_res={dec_res_loss.item():.4f} "
                f"div_det={diverse_det_loss.item():.4f}",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            train_probe = evaluate_arithmetic(
                model, tokenizer, device,
                num_examples=eval_examples, templates=TRAIN_TEMPLATES,
                seed=total_steps + step,
            )
            novel_probe = evaluate_arithmetic(
                model, tokenizer, device,
                num_examples=eval_examples, templates=NOVEL_TEMPLATES,
                seed=total_steps + step + 1,
            )
            ppl = evaluate_perplexity(model, val_chunks[:16], device)
            print(
                f"  [EVAL step {step}] "
                f"train_exact={train_probe['exact_match']:.3f} train_digit={train_probe['digit_accuracy']:.3f} "
                f"novel_exact={novel_probe['exact_match']:.3f} novel_digit={novel_probe['digit_accuracy']:.3f} "
                f"ppl={ppl:.2f}",
                flush=True,
            )

            # Diagnostic probes
            train_diag = run_diagnostic_probe(
                model, tokenizer, device, TRAIN_TEMPLATES, "train", seed=total_steps + step + 100,
            )
            novel_diag = run_diagnostic_probe(
                model, tokenizer, device, NOVEL_TEMPLATES, "novel", seed=total_steps + step + 200,
            )

            eval_record = {
                "step": step,
                "train_exact": train_probe["exact_match"],
                "train_digit": train_probe["digit_accuracy"],
                "novel_exact": novel_probe["exact_match"],
                "novel_digit": novel_probe["digit_accuracy"],
                "ppl": ppl,
            }
            if train_diag:
                eval_record.update({f"train_{k}": v for k, v in train_diag.items()})
            if novel_diag:
                eval_record.update({f"novel_{k}": v for k, v in novel_diag.items()})
            eval_path = RESULTS_DIR / "phase3" / "eval_probe.jsonl"
            with open(eval_path, "a") as f:
                f.write(json.dumps(eval_record) + "\n")

            if train_probe["exact_match"] >= 1.0 and novel_probe["exact_match"] >= 1.0:
                print(f"Early stopping at step {step}: train_exact=1.0, novel_exact=1.0")
                final_step = step
                break
            plot_training_summary(RESULTS_DIR)
            model.train()

    # Unfreeze backbone
    if lm_lr == 0:
        for p in llm_params:
            p.requires_grad_(True)
    model.model.gradient_checkpointing_disable()
    return final_step


def main():
    global RESULTS_DIR, PLOT_EVERY
    parser = argparse.ArgumentParser(description="Train Llama + two-layer Spirit20.")
    parser.add_argument("--config", type=str, default="scripts/train/configs/train_llama_addition.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, {
        "seed": args.seed,
        "phase3.total_steps": args.steps,
    })

    seed = cfg.get("seed", 2026)
    encoder_layer = cfg.get("encoder_layer", 1)
    decoder_layer = cfg.get("decoder_layer", 14)
    p2 = cfg.get("phase2", {})
    p3 = cfg.get("phase3", {})
    eval_cfg = cfg.get("eval", {})
    paths = cfg.get("paths", {})
    models_dir = Path(paths.get("models_dir", MODELS_ROOT / "llama_addition"))
    baseline_path = Path(paths.get("baseline_checkpoint", MODELS_ROOT / "llama_addition" / "phase1_final.pt"))
    final_eval_examples = eval_cfg.get("final_num_examples", 128)

    PLOT_EVERY = cfg.get("plot_every", 100)
    setup_environment()
    set_global_seed(seed)
    RESULTS_DIR = timestamped_results_dir("llama_addition")
    setup_log_tee(RESULTS_DIR)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = load_llama_tokenizer()
    digit_token_ids = [tokenizer.encode(str(d), add_special_tokens=False)[0] for d in range(10)]

    lang_train = load_or_prepare_language_chunks(tokenizer, "train", max_chunks=50_000, tokenizer_name="llama32")
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256, tokenizer_name="llama32")

    # ── Phase 1: Reuse existing baseline ────────────────────────────────
    if not baseline_path.exists():
        print(f"ERROR: Baseline checkpoint not found at {baseline_path}")
        print("Run train_llama_addition.py Phase 1 first.")
        sys.exit(1)
    print(f"Using baseline checkpoint: {baseline_path}")

    # ── Phase 2: Two-layer hybrid training ──────────────────────────────
    phase2_ckpt = paths.get("phase2_checkpoint")
    if phase2_ckpt and Path(phase2_ckpt).exists():
        print(f"Phase 2 checkpoint found at {phase2_ckpt}, skipping Phase 2.")
        model = Spirit20LlamaLM(encoder_layer=encoder_layer, decoder_layer=decoder_layer)
        model.load_checkpoint(Path(phase2_ckpt))
        model.freeze_middle_layers()
    else:
        print("\n" + "=" * 70)
        print("PHASE 2: Two-layer hybrid Llama + Spirit20")
        print(f"  Encoder at layer {encoder_layer}, Decoder at layer {decoder_layer}")
        print(f"  Frozen: layers 0-{encoder_layer-1} + {encoder_layer+1}-{decoder_layer-1} + embed_tokens")
        print(f"  Trained: layers {encoder_layer}, {decoder_layer}-15, lm_head")
        print("=" * 70)

        model = Spirit20LlamaLM(encoder_layer=encoder_layer, decoder_layer=decoder_layer)
        model.load_baseline_checkpoint(baseline_path)

        arith_frac = p2.get("arith_fraction", 0.5)
        generator = MixedBatchGenerator(tokenizer, lang_train, target_fraction=arith_frac, seed=seed + 1000)
        train_phase2(model, generator, device, tokenizer, lang_val, cfg=p2, seed=seed, digit_token_ids=digit_token_ids)

        phase2_path = models_dir / "phase2_final.pt"
        model.save_checkpoint(phase2_path)

    # ── Phase 3: Detector-focused fine-tuning ────────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 3: Detector-focused fine-tuning with diverse templates")
    print("=" * 70)

    arith_frac = p3.get("arith_fraction", 0.5)
    generator = MixedBatchGenerator(tokenizer, lang_train, target_fraction=arith_frac, seed=seed + 2000)
    final_step = train_phase3(model, generator, device, tokenizer, lang_val, cfg=p3, seed=seed, digit_token_ids=digit_token_ids)

    final_path = models_dir / "phase3_final.pt"
    model.save_checkpoint(final_path)

    # ── Final evaluation ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print(f"FINAL EVALUATION ({final_eval_examples} examples per template set)")
    print("=" * 70)

    ppl = evaluate_perplexity(model, lang_val[:256], device)
    print(f"Perplexity: {ppl:.2f}")

    results: dict = {"perplexity": ppl, "phase3_steps": final_step}

    for label, templates, s in [
        ("train_templates", TRAIN_TEMPLATES, 7777),
        ("novel_templates", NOVEL_TEMPLATES, 8888),
    ]:
        r = evaluate_arithmetic(model, tokenizer, device, final_eval_examples, templates, seed=s)
        print(f"{label}: exact={r['exact_match']:.3f} digit={r['digit_accuracy']:.3f} carry={r['carry_accuracy']}")
        results[f"{label}_exact"] = r["exact_match"]
        results[f"{label}_digit"] = r["digit_accuracy"]
        results[f"{label}_carry"] = r["carry_accuracy"]

    results_path = RESULTS_DIR / "training_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")
    plot_training_summary(RESULTS_DIR)
    print("Done.")


if __name__ == "__main__":
    main()

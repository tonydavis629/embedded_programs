import json
import math
import queue
import threading
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from transformers import PreTrainedTokenizerBase

from embedded_programs.config import PhaseConfig
from embedded_programs.constants import ARITHMETIC_FOCUS_WEIGHT, DECODER_SUP_WEIGHT, DTYPE, ENCODER_SUP_WEIGHT, MODELS_ROOT, TRAIN_TEMPLATES
from embedded_programs.data.batches import MixedBatchGenerator, move_batch
from embedded_programs.evaluation import evaluate_arithmetic, evaluate_perplexity
from embedded_programs.models.baseline import BaselineGPT2LM
from embedded_programs.models.addition.gpt2_models import HybridGPT2LM
from embedded_programs.reporting import append_phase_summary
from embedded_programs.storage import phase_results_dir

KIN_RESULTS_DIR = Path("/home/apluser/embedded_programs/results/kinematics")
KIN_MODELS_DIR = Path("/home/data/models/embedded_programs/kinematics")


class PatienceTracker:
    """Multi-metric patience tracker. Triggers early stop when no tracked metric improves."""

    def __init__(self, patience_steps: int = 1000, eval_every: int = 500):
        self.patience_evals = max(1, patience_steps // eval_every)
        self.best: dict[str, float] = {}
        self.modes: dict[str, str] = {}
        self.evals_without_any_improvement: int = 0

    def update(self, step: int, **metrics: float) -> bool:
        """Pass all eval metrics. Returns True if ANY metric improved."""
        any_improved = False
        for name, value in metrics.items():
            mode = self.modes.get(name, "max")
            prev = self.best.get(name)
            improved = (prev is None
                        or (mode == "max" and value > prev)
                        or (mode == "min" and value < prev))
            if improved:
                self.best[name] = value
                any_improved = True
        if any_improved:
            self.evals_without_any_improvement = 0
        else:
            self.evals_without_any_improvement += 1
        return any_improved

    def should_stop(self) -> bool:
        return self.evals_without_any_improvement >= self.patience_evals

    def set_mode(self, name: str, mode: str):
        """Register a metric as 'max' (higher=better) or 'min' (lower=better)."""
        self.modes[name] = mode


def hybrid_parameter_groups(model: nn.Module) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    assert isinstance(model, HybridGPT2LM)
    interface_markers = ("embedded_program.digit_classifier", "embedded_program.decoder", "embedded_program.logit_scale", "embedded_program.logit_boost", "embedded_program.abacus", "ep_layer.")
    interface_params: list[torch.nn.Parameter] = []
    base_params: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if any(marker in name for marker in interface_markers):
            interface_params.append(parameter)
        else:
            base_params.append(parameter)
    return interface_params, base_params


def build_optimizer(model: nn.Module, phase: PhaseConfig, hybrid: bool) -> AdamW:
    if hybrid:
        assert isinstance(model, HybridGPT2LM)
        interface_params, base_params = hybrid_parameter_groups(model)
        return AdamW(
            [
                {"params": base_params, "lr": phase.lm_lr, "weight_decay": 0.01},
                {"params": interface_params, "lr": phase.interface_lr, "weight_decay": 0.01},
            ],
            betas=(0.9, 0.999),
            fused=torch.cuda.is_available(),
        )
    params = [parameter for parameter in model.parameters() if parameter.requires_grad]
    return AdamW(params, lr=phase.lm_lr, betas=(0.9, 0.999), weight_decay=0.01, fused=torch.cuda.is_available())


def build_scheduler(optimizer: AdamW, phase: PhaseConfig) -> LambdaLR:
    def schedule(step: int) -> float:
        if step < phase.warmup_steps:
            return max(step, 1) / max(phase.warmup_steps, 1)
        progress = (step - phase.warmup_steps) / max(phase.total_steps - phase.warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return LambdaLR(optimizer, schedule)


def append_jsonl(path: Path, record: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


class BatchPrefetcher:
    """Pre-generates the next batch on a background thread while the GPU trains."""

    def __init__(self, generator, batch_size: int, device: torch.device, move_fn):
        self._generator = generator
        self._batch_size = batch_size
        self._device = device
        self._move_fn = move_fn
        self._queue: queue.Queue = queue.Queue(maxsize=2)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _worker(self) -> None:
        while not self._stop.is_set():
            try:
                batch = self._generator.next_batch(self._batch_size)
                batch = self._move_fn(batch, self._device)
                self._queue.put(batch, timeout=1.0)
            except queue.Full:
                continue
            except Exception:
                break

    def next_batch(self) -> dict[str, torch.Tensor]:
        return self._queue.get()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5.0)


def arithmetic_focus_loss(logits: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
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


def train_phase(
    model: nn.Module,
    phase: PhaseConfig,
    generator: MixedBatchGenerator,
    device: torch.device,
    run_dir,
    hybrid: bool,
    tokenizer: PreTrainedTokenizerBase,
    val_chunks: torch.Tensor,
    plot_dir: Path | None = None,
    plot_every: int = 100,
    patience_steps: int | None = None,
    checkpoint_path: Path | None = None,
    log_every: int = 100,
    eval_examples: int = 8,
) -> list[dict[str, float]]:
    model.to(device)
    optimizer = build_optimizer(model, phase, hybrid=hybrid)
    interface_params: list[torch.nn.Parameter] = []
    trainable_params: list[torch.nn.Parameter] = []
    if hybrid:
        assert isinstance(model, HybridGPT2LM)
        interface_params, base_params = hybrid_parameter_groups(model)
        trainable_params = base_params + interface_params
    scheduler = build_scheduler(optimizer, phase)
    phase_dir = phase_results_dir(run_dir, phase.name)
    metrics_path = phase_dir / "train_metrics.jsonl"
    history: list[dict[str, float]] = []

    _patience_steps = patience_steps if patience_steps is not None else phase.patience_steps
    patience: PatienceTracker | None = None
    if _patience_steps is not None:
        patience = PatienceTracker(_patience_steps, phase.eval_every)
        patience.set_mode("ppl", "min")

    digit_token_ids: list[int] = []
    if hybrid:
        for d in range(10):
            ids = tokenizer.encode(f" {d}", add_special_tokens=False)
            digit_token_ids.append(ids[0])
        assert isinstance(model, HybridGPT2LM)
        model.set_digit_token_ids(digit_token_ids)

    prefetcher = BatchPrefetcher(generator, phase.batch_size, device, move_batch)
    for step in range(1, phase.total_steps + 1):
        model.train()
        batch = prefetcher.next_batch()
        if "prediction_positions" in batch and "result_token_ids" in batch:
            batch["result_boost_positions"] = batch["prediction_positions"]
            batch["result_boost_token_ids"] = batch["result_token_ids"]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            arith_loss = torch.tensor(0.0, device=device)
            encoder_sup_loss = torch.tensor(0.0, device=device)
            decoder_sup_loss = torch.tensor(0.0, device=device)
            if hybrid and isinstance(model, HybridGPT2LM):
                arith_loss = arithmetic_focus_loss(outputs.logits, batch)
                encoder_sup_loss = model.ep_layer.encoder_supervision_loss(batch)
                lm_head_weight = model.model.lm_head.weight
                decoder_sup_loss = model.ep_layer.decoder_supervision_loss(lm_head_weight, digit_token_ids)
            loss = main_loss + ARITHMETIC_FOCUS_WEIGHT * arith_loss + ENCODER_SUP_WEIGHT * encoder_sup_loss + DECODER_SUP_WEIGHT * decoder_sup_loss
        if hybrid and isinstance(model, HybridGPT2LM):
            interface_only_loss = torch.tensor(0.0, device=device)
            if arith_loss.requires_grad:
                interface_only_loss = interface_only_loss + ARITHMETIC_FOCUS_WEIGHT * arith_loss
            if encoder_sup_loss.requires_grad:
                interface_only_loss = interface_only_loss + ENCODER_SUP_WEIGHT * encoder_sup_loss
            if decoder_sup_loss.requires_grad:
                interface_only_loss = interface_only_loss + DECODER_SUP_WEIGHT * decoder_sup_loss
            retain_graph = bool(interface_only_loss.requires_grad)
            main_grads = torch.autograd.grad(main_loss, trainable_params, retain_graph=retain_graph, allow_unused=True)
            for parameter, grad in zip(trainable_params, main_grads):
                parameter.grad = grad
            if interface_only_loss.requires_grad:
                iface_grads = torch.autograd.grad(
                    interface_only_loss,
                    interface_params,
                    allow_unused=True,
                )
                for parameter, grad in zip(interface_params, iface_grads):
                    if grad is None:
                        continue
                    if parameter.grad is None:
                        parameter.grad = grad
                    else:
                        parameter.grad.add_(grad)
        else:
            loss.backward()
        optimizer.step()
        scheduler.step()

        last_lrs = scheduler.get_last_lr()
        lm_lr = float(last_lrs[0])
        interface_lr = float(last_lrs[1]) if len(last_lrs) > 1 else lm_lr
        record = {
            "step": step,
            "loss": float(loss.detach().item()),
            "lm_loss": float(outputs.loss.detach().item()),
            "arith_loss": float(arith_loss.detach().item()),
            "encoder_sup_loss": float(encoder_sup_loss.detach().item()),
            "decoder_sup_loss": float(decoder_sup_loss.detach().item()),
            "lr": lm_lr,
            "lm_lr": lm_lr,
            "interface_lr": interface_lr,
        }
        if hybrid and isinstance(model, HybridGPT2LM):
            record["logit_scale"] = float(model.ep_layer.logit_scale.detach().item())
        history.append(record)
        append_jsonl(metrics_path, record)
        if plot_dir is not None and step % plot_every == 0:
            from embedded_programs.visualization import plot_training_summary
            plot_training_summary(plot_dir)
        if step % log_every == 0 or step == 1:
            ls = record.get("logit_scale", 0.0)
            digit_info = ""
            if hybrid and isinstance(model, HybridGPT2LM) and model.ep_layer.last_output_digits:
                od = model.ep_layer.last_output_digits
                n_correct = 0
                n_total = 0
                for bi, digits in od.items():
                    a_val = int(batch["a"][bi].item())
                    b_val = int(batch["b"][bi].item())
                    w = int(batch["width"][bi].item())
                    expected = [int(c) for c in f"{a_val + b_val:0{w+1}d}"]
                    actual_reversed = list(reversed(digits))
                    n_correct += sum(int(e == a) for e, a in zip(expected, actual_reversed))
                    n_total += len(expected)
                digit_info = f" prog_acc={n_correct}/{n_total}"
            print(f"[step {step}] loss={record['loss']:.4f} lm={record['lm_loss']:.4f} arith={record['arith_loss']:.4f} enc_sup={record['encoder_sup_loss']:.4f} dec_sup={record['decoder_sup_loss']:.4f} logit_scale={ls:.2f}{digit_info}", flush=True)

        if step % phase.eval_every == 0 or step == phase.total_steps:
            probe = evaluate_arithmetic(
                model,
                tokenizer,
                device,
                num_examples=eval_examples,
                templates=TRAIN_TEMPLATES,
                seed=phase.total_steps + step,
            )
            ppl = evaluate_perplexity(model, val_chunks[:64], device)
            append_jsonl(
                phase_dir / "eval_probe.jsonl",
                {
                    "step": step,
                    "probe_exact_match": probe["exact_match"],
                    "probe_digit_accuracy": probe["digit_accuracy"],
                    "probe_ppl": ppl,
                },
            )
            append_phase_summary(
                run_dir,
                f"{phase.name} Probe Step {step}",
                [
                    f"Training loss {record['loss']:.4f}; LM loss {record['lm_loss']:.4f}.",
                    f"Probe arithmetic exact match {probe['exact_match']:.3f}; digit accuracy {probe['digit_accuracy']:.3f}.",
                    f"Probe validation perplexity {ppl:.3f}.",
                ],
            )
            if checkpoint_path is not None and isinstance(model, (BaselineGPT2LM, HybridGPT2LM)):
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(checkpoint_path)
            if patience is not None:
                patience.update(step, exact_match=probe["exact_match"], digit_accuracy=probe["digit_accuracy"], ppl=ppl)
                if patience.should_stop():
                    print(f"Patience early stop at step {step}: no metric improved for {patience.evals_without_any_improvement} evals")
                    step_ckpt = MODELS_ROOT / run_dir.name / f"{phase.name}_step{step}.pt"
                    step_ckpt.parent.mkdir(parents=True, exist_ok=True)
                    if isinstance(model, (BaselineGPT2LM, HybridGPT2LM)):
                        model.save_checkpoint(step_ckpt)
                    prefetcher.stop()
                    return history
            if probe["exact_match"] >= 1.0:
                print(f"Early stopping at step {step}: exact_match={probe['exact_match']:.3f}")
                step_ckpt = MODELS_ROOT / run_dir.name / f"{phase.name}_step{step}.pt"
                step_ckpt.parent.mkdir(parents=True, exist_ok=True)
                if isinstance(model, (BaselineGPT2LM, HybridGPT2LM)):
                    model.save_checkpoint(step_ckpt)
                prefetcher.stop()
                return history

        if step % phase.checkpoint_every == 0 or step == phase.total_steps:
            checkpoint_path = MODELS_ROOT / run_dir.name / f"{phase.name}_step{step}.pt"
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            if isinstance(model, (BaselineGPT2LM, HybridGPT2LM)):
                model.save_checkpoint(checkpoint_path)

    prefetcher.stop()
    return history


def kinematics_hybrid_param_groups(model: nn.Module):
    from embedded_programs.models.kinematics.kinematics_model import KinematicsHybridGPT2
    assert isinstance(model, KinematicsHybridGPT2)
    interface_markers = (
        "program.digit_classifier",
        "program.decoder",
        "program.logit_scale",
        "program.abacus",
        "ep_layer.",
    )
    interface_params, base_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(m in name for m in interface_markers):
            interface_params.append(p)
        else:
            base_params.append(p)
    return interface_params, base_params


def train_phase_kinematics(
    model: nn.Module,
    generator,
    device: torch.device,
    tokenizer: PreTrainedTokenizerBase,
    val_chunks: torch.Tensor,
    total_steps: int,
    batch_size: int,
    lm_lr: float,
    interface_lr: float | None,
    warmup_steps: int,
    eval_every: int,
    phase_name: str,
    hybrid: bool,
    plot_dir: Path | None = None,
    plot_every: int = 100,
    results_dir: Path | None = None,
    patience_steps: int | None = None,
    checkpoint_path: Path | None = None,
    log_every: int = 100,
    eval_examples: int = 8,
):
    from embedded_programs.data.kinematics import OUT_WIDTH, EQ_SINGLE_V, move_batch as kin_move_batch
    from embedded_programs.data.kinematics import evaluate_kinematics, evaluate_perplexity as kin_evaluate_perplexity
    from embedded_programs.models.kinematics.kinematics_model import KinematicsHybridGPT2
    from embedded_programs.compiled_models.kinematics.kinematics_program import number_to_digits

    if results_dir is None:
        results_dir = KIN_RESULTS_DIR

    model.to(device)
    if hybrid:
        assert isinstance(model, KinematicsHybridGPT2)
        iface_params, base_params = kinematics_hybrid_param_groups(model)
        trainable = base_params + iface_params
        optimizer = AdamW(
            [
                {"params": base_params, "lr": lm_lr, "weight_decay": 0.01},
                {"params": iface_params, "lr": interface_lr, "weight_decay": 0.01},
            ],
            betas=(0.9, 0.999),
            fused=torch.cuda.is_available(),
        )
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = AdamW(
            trainable, lr=lm_lr, betas=(0.9, 0.999),
            weight_decay=0.01, fused=torch.cuda.is_available(),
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
            digit_token_ids.append(tokenizer.encode(f" {d}", add_special_tokens=False)[0])
        assert isinstance(model, KinematicsHybridGPT2)
        model.set_digit_token_ids(digit_token_ids)

    metrics_path = results_dir / phase_name / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    patience: PatienceTracker | None = None
    if patience_steps is not None:
        patience = PatienceTracker(patience_steps, eval_every)
        patience.set_mode("ppl", "min")

    prefetcher = BatchPrefetcher(generator, batch_size, device, kin_move_batch)
    for step in range(1, total_steps + 1):
        model.train()
        batch = prefetcher.next_batch()
        batch["result_boost_positions"] = batch["prediction_positions"]
        batch["result_boost_token_ids"] = batch["result_token_ids"]
        optimizer.zero_grad(set_to_none=True)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            kin_loss = torch.tensor(0.0, device=device)
            enc_loss = torch.tensor(0.0, device=device)
            dec_loss = torch.tensor(0.0, device=device)
            if hybrid and isinstance(model, KinematicsHybridGPT2):
                kin_loss = arithmetic_focus_loss(outputs.logits, batch)
                enc_loss = model.ep_layer.encoder_supervision_loss(batch)
                lm_head_w = model.model.lm_head.weight
                dec_loss = model.ep_layer.decoder_supervision_loss(lm_head_w, digit_token_ids)
            loss = main_loss + kin_loss + 2.0 * enc_loss + 2.0 * dec_loss

        if hybrid and isinstance(model, KinematicsHybridGPT2):
            iface_only = torch.tensor(0.0, device=device)
            if kin_loss.requires_grad:
                iface_only = iface_only + kin_loss
            if enc_loss.requires_grad:
                iface_only = iface_only + 2.0 * enc_loss
            if dec_loss.requires_grad:
                iface_only = iface_only + 2.0 * dec_loss
            retain = bool(iface_only.requires_grad)
            main_grads = torch.autograd.grad(main_loss, trainable, retain_graph=retain, allow_unused=True)
            for p, g in zip(trainable, main_grads):
                p.grad = g
            if iface_only.requires_grad:
                iface_grads = torch.autograd.grad(iface_only, iface_params, allow_unused=True)
                for p, g in zip(iface_params, iface_grads):
                    if g is None:
                        continue
                    if p.grad is None:
                        p.grad = g
                    else:
                        p.grad.add_(g)
        else:
            loss.backward()

        optimizer.step()
        scheduler.step()

        lrs = scheduler.get_last_lr()
        record = {
            "step": step,
            "loss": float(loss.item()),
            "lm_loss": float(main_loss.item()),
            "kin_loss": float(kin_loss.item()),
            "enc_loss": float(enc_loss.item()),
            "dec_loss": float(dec_loss.item()),
            "lr": float(lrs[0]),
        }
        if hybrid and isinstance(model, KinematicsHybridGPT2):
            record["logit_scale"] = float(model.ep_layer.logit_scale.item())
        append_jsonl(metrics_path, record)
        if plot_dir is not None and step % plot_every == 0:
            from embedded_programs.visualization import plot_training_summary
            plot_training_summary(plot_dir)

        if step % log_every == 0 or step == 1:
            digit_info = ""
            if hybrid and isinstance(model, KinematicsHybridGPT2) and model.ep_layer.last_output_digits:
                od = model.ep_layer.last_output_digits
                n_correct, n_total = 0, 0
                for bi, digits in od.items():
                    out_true = int(batch["output_val"][bi].item())
                    if out_true < 0:
                        continue
                    expected = number_to_digits(out_true, OUT_WIDTH)
                    n_correct += sum(int(e == a) for e, a in zip(expected, digits))
                    n_total += len(expected)
                if n_total > 0:
                    digit_info = f" prog_acc={n_correct}/{n_total}"
            print(
                f"[step {step}] loss={record['loss']:.4f} lm={record['lm_loss']:.4f} "
                f"kin={record['kin_loss']:.4f} enc={record['enc_loss']:.4f} dec={record['dec_loss']:.4f}"
                f"{digit_info}",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            probe = evaluate_kinematics(
                model, tokenizer, device, num_examples=eval_examples,
                eq_type=EQ_SINGLE_V, seed=total_steps + step,
            )
            ppl = kin_evaluate_perplexity(model, val_chunks[:64], device)
            print(
                f"  [EVAL step {step}] single_v_exact={probe['exact_match']:.3f} "
                f"digit_acc={probe['digit_accuracy']:.3f} ppl={ppl:.2f}",
                flush=True,
            )
            append_jsonl(
                results_dir / phase_name / "eval_probe.jsonl",
                {
                    "step": step,
                    "exact_match": probe["exact_match"],
                    "digit_accuracy": probe["digit_accuracy"],
                    "ppl": ppl,
                },
            )
            if checkpoint_path is not None and isinstance(model, (BaselineGPT2LM, KinematicsHybridGPT2)):
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(checkpoint_path)
            if patience is not None:
                patience.update(step, exact_match=probe["exact_match"], digit_accuracy=probe["digit_accuracy"], ppl=ppl)
                if patience.should_stop():
                    print(f"Patience early stop at step {step}: no metric improved for {patience.evals_without_any_improvement} evals")
                    break
    prefetcher.stop()

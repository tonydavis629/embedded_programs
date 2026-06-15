import argparse
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from embedded_programs.config_loader import load_config
from embedded_programs.runtime import setup_environment, load_tokenizer, set_global_seed
from embedded_programs.data.language import load_or_prepare_language_chunks
from embedded_programs.data.arc import (
    ARC_TRAINING_DIR,
    ARC_SEQ_LEN,
    ARCBatchGenerator,
    add_arc_special_tokens,
    build_arc_example,
    collate_arc_batch,
    load_arc_tasks,
    move_arc_batch,
)
from embedded_programs.data.arc_synthetic import SyntheticARCGenerator
from embedded_programs.models.arc.arc_models import HybridARCGPT2LM
from embedded_programs.compiled_models.arc.grid_primitives import NUM_PRIMITIVES, PRIMITIVE_NAMES
from embedded_programs.constants import DTYPE, MODELS_ROOT
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

RESULTS_DIR: Path  # set in main()
PLOT_EVERY: int = 100  # set in main()
ARC_MODELS_DIR = MODELS_ROOT / "gpt2_arc"

GRID_RECON_WEIGHT = 5.0
ENCODER_SUP_WEIGHT = 2.0
PRIM_SELECT_WEIGHT = 1.0
LM_WEIGHT = 1.0


def build_arc_optimizer(
    model: HybridARCGPT2LM,
    lm_lr: float,
    interface_lr: float,
) -> AdamW:
    interface_markers = (
        "ep_layer.grid_encoder",
        "ep_layer.grid_decoder",
        "ep_layer.program_selector",
        "ep_layer.verification_proxy",
    )
    frozen_markers = ("ep_layer.primitive_library",)

    interface_params = []
    base_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(m in name for m in frozen_markers):
            continue
        if any(m in name for m in interface_markers):
            interface_params.append(param)
        else:
            base_params.append(param)

    return AdamW(
        [
            {"params": base_params, "lr": lm_lr, "weight_decay": 0.01},
            {"params": interface_params, "lr": interface_lr, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.999),
        fused=torch.cuda.is_available(),
    )


def build_scheduler(optimizer: AdamW, total_steps: int, warmup_steps: int) -> LambdaLR:
    def schedule(step: int) -> float:
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    return LambdaLR(optimizer, schedule)


def train_phase(
    model: HybridARCGPT2LM,
    phase_name: str,
    generator: Any,
    synth_generator: SyntheticARCGenerator | None,
    token_map: dict[str, int],
    device: torch.device,
    total_steps: int,
    batch_size: int,
    lm_lr: float,
    interface_lr: float,
    warmup_steps: int,
    eval_every: int,
    synth_fraction: float = 0.0,
    use_prim_supervision: bool = False,
    patience_steps: int | None = None,
    log_every: int = 100,
) -> list[dict[str, float]]:
    model.to(device)
    model.train()
    optimizer = build_arc_optimizer(model, lm_lr, interface_lr)
    scheduler = build_scheduler(optimizer, total_steps, warmup_steps)

    phase_dir = RESULTS_DIR / phase_name
    phase_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = phase_dir / "train_metrics.jsonl"
    history: list[dict[str, float]] = []

    patience: PatienceTracker | None = None
    if patience_steps is not None:
        patience = PatienceTracker(patience_steps, eval_every)
        patience.set_mode("loss", "min")

    for step in range(1, total_steps + 1):
        model.train()

        if synth_generator is not None and synth_fraction > 0:
            n_synth = max(1, int(batch_size * synth_fraction))
            synth_tasks = synth_generator.generate_batch(n_synth, max_steps=3)
            synth_examples = []
            for st in synth_tasks:
                ex = build_arc_example(st.task, token_map, ARC_SEQ_LEN)
                if ex is not None:
                    ex["_synth_prim_indices"] = st.primitive_indices
                    synth_examples.append(ex)
            real_batch_size = max(0, batch_size - len(synth_examples))
        else:
            synth_examples = []
            real_batch_size = batch_size

        if real_batch_size > 0:
            batch = generator.next_batch(real_batch_size)
        else:
            batch = None

        if synth_examples:
            synth_batch = collate_arc_batch(synth_examples)
            if batch is not None:
                for k, v in synth_batch.items():
                    if isinstance(v, torch.Tensor) and k in batch and isinstance(batch[k], torch.Tensor):
                        batch[k] = torch.cat([batch[k], v], dim=0)
                    elif isinstance(v, list) and k in batch and isinstance(batch[k], list):
                        batch[k] = batch[k] + v
            else:
                batch = synth_batch

        batch = move_arc_batch(batch, device)

        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            lm_loss = outputs.loss

            grid_recon_loss = model.ep_layer.grid_reconstruction_loss(batch)
            encoder_sup_loss = model.ep_layer.encoder_supervision_loss(batch)

            prim_select_loss = torch.tensor(0.0, device=device)
            if use_prim_supervision and synth_examples:
                for b_offset, ex in enumerate(synth_examples):
                    b_idx = real_batch_size + b_offset
                    if b_idx in model.ep_layer.last_primitive_logits:
                        prim_logits = model.ep_layer.last_primitive_logits[b_idx]
                        target_indices = ex.get("_synth_prim_indices", [])
                        for s, tidx in enumerate(target_indices):
                            if s < prim_logits.shape[1]:
                                target = torch.tensor([tidx], device=device, dtype=torch.long)
                                prim_select_loss = prim_select_loss + F.cross_entropy(
                                    prim_logits[:, s], target
                                )

            loss = (
                LM_WEIGHT * lm_loss
                + GRID_RECON_WEIGHT * grid_recon_loss
                + ENCODER_SUP_WEIGHT * encoder_sup_loss
                + PRIM_SELECT_WEIGHT * prim_select_loss
            )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        last_lrs = scheduler.get_last_lr()
        record = {
            "step": step,
            "loss": float(loss.item()),
            "lm_loss": float(lm_loss.item()),
            "grid_recon_loss": float(grid_recon_loss.item()),
            "encoder_sup_loss": float(encoder_sup_loss.item()),
            "prim_select_loss": float(prim_select_loss.item()) if isinstance(prim_select_loss, torch.Tensor) else 0.0,
            "lr": float(last_lrs[0]),
        }
        history.append(record)
        append_jsonl(metrics_path, record)
        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % log_every == 0 or step == 1:
            n_predicted = len(model.ep_layer.last_predicted_grids)
            print(
                f"[{phase_name} step {step}] loss={record['loss']:.4f} "
                f"lm={record['lm_loss']:.4f} recon={record['grid_recon_loss']:.4f} "
                f"enc={record['encoder_sup_loss']:.4f} prim={record['prim_select_loss']:.4f} "
                f"n_pred={n_predicted}",
                flush=True,
            )

        if patience is not None and step % eval_every == 0:
            patience.update(step, loss=record["loss"])
            if patience.should_stop():
                print(f"Patience early stop at step {step}: no metric improved for {patience.evals_without_any_improvement} evals")
                ckpt_path = ARC_MODELS_DIR / f"{phase_name}_step{step}.pt"
                ckpt_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(ckpt_path)
                print(f"Checkpoint saved: {ckpt_path}")
                break

    return history


def main():
    parser = argparse.ArgumentParser(description="Train ARC-AGI-2 hybrid model")
    parser.add_argument("--config", type=str, default="scripts/train/configs/train_gpt2_arc.yaml")
    parser.add_argument("--phase", choices=["A", "B", "C", "D", "all"], default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume-from", type=str, default=None, help="Checkpoint to resume from")
    raw_args = parser.parse_args()

    cfg = load_config(raw_args.config, {
        "seed": raw_args.seed,
        "batch_size": raw_args.batch_size,
    })

    args = SimpleNamespace(
        seed=cfg.get("seed", 2026),
        batch_size=cfg.get("batch_size", 8),
        phase=raw_args.phase or "all",
        resume_from=raw_args.resume_from,
    )

    setup_environment()
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = load_tokenizer()
    token_map = add_arc_special_tokens(tokenizer)

    lang_train = load_or_prepare_language_chunks(tokenizer, "train", max_chunks=5000)

    arc_tasks = load_arc_tasks(ARC_TRAINING_DIR)
    print(f"Loaded {len(arc_tasks)} ARC training tasks")

    synth_gen = SyntheticARCGenerator(seed=args.seed)

    model = HybridARCGPT2LM(layer_index=6, n_extra_tokens=len(token_map))
    color_token_ids = [token_map[f"<C{i}>"] for i in range(10)]
    model.set_color_token_ids(color_token_ids)

    if args.resume_from:
        model.load_checkpoint(Path(args.resume_from))
        print(f"Resumed from checkpoint: {args.resume_from}")

    arc_gen = ARCBatchGenerator(
        tokenizer=tokenizer,
        token_map=token_map,
        arc_tasks=arc_tasks,
        language_chunks=lang_train,
        arc_fraction=0.5,
        seed=args.seed,
        seq_len=ARC_SEQ_LEN,
    )

    global RESULTS_DIR, PLOT_EVERY
    PLOT_EVERY = cfg.get("plot_every", 100)
    RESULTS_DIR = timestamped_results_dir("gpt2_arc")
    setup_log_tee(RESULTS_DIR)
    ARC_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    phases_to_run = ["A", "B", "C", "D"] if args.phase == "all" else [args.phase]
    arc_patience = cfg.get("patience_steps")

    for phase in phases_to_run:
        if phase == "A":
            pA = cfg.get("phase_a", cfg.get("phaseA", {}))
            print("=== Phase A: Synthetic pretraining ===")
            train_phase(
                model=model,
                phase_name="phaseA_synthetic",
                generator=arc_gen,
                synth_generator=synth_gen,
                token_map=token_map,
                device=device,
                total_steps=10000,
                batch_size=args.batch_size,
                lm_lr=1e-5,
                interface_lr=1e-3,
                warmup_steps=500,
                eval_every=1000,
                synth_fraction=1.0,
                use_prim_supervision=True,
                patience_steps=pA.get("patience_steps", arc_patience),
                log_every=cfg.get("log_every", 100),
            )
        elif phase == "B":
            pB = cfg.get("phase_b", cfg.get("phaseB", {}))
            print("=== Phase B: Mixed training ===")
            train_phase(
                model=model,
                phase_name="phaseB_mixed",
                generator=arc_gen,
                synth_generator=synth_gen,
                token_map=token_map,
                device=device,
                total_steps=20000,
                batch_size=args.batch_size,
                lm_lr=5e-6,
                interface_lr=5e-4,
                warmup_steps=500,
                eval_every=2000,
                synth_fraction=0.7,
                use_prim_supervision=True,
                patience_steps=pB.get("patience_steps", arc_patience),
                log_every=cfg.get("log_every", 100),
            )
        elif phase == "C":
            pC = cfg.get("phase_c", cfg.get("phaseC", {}))
            print("=== Phase C: Fine-tune on real ARC ===")
            train_phase(
                model=model,
                phase_name="phaseC_finetune",
                generator=arc_gen,
                synth_generator=None,
                token_map=token_map,
                device=device,
                total_steps=5000,
                batch_size=args.batch_size,
                lm_lr=1e-6,
                interface_lr=1e-4,
                warmup_steps=200,
                eval_every=1000,
                synth_fraction=0.0,
                use_prim_supervision=False,
                patience_steps=pC.get("patience_steps", arc_patience),
                log_every=cfg.get("log_every", 100),
            )
        elif phase == "D":
            from scripts.train.gpt2_arc.train_gpt2_arc_meta import meta_train_phase
            print("=== Phase D: Meta-learning ===")
            meta_train_phase(
                model=model,
                arc_tasks=arc_tasks,
                synth_gen=synth_gen,
                token_map=token_map,
                device=device,
                total_steps=5000,
                meta_batch_size=4,
                inner_steps=5,
            )

    plot_training_summary(RESULTS_DIR)
    print("Training complete.")


if __name__ == "__main__":
    main()

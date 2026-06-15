import argparse
import copy
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from embedded_programs.runtime import setup_environment, load_tokenizer, set_global_seed
from embedded_programs.data.arc import (
    ARC_TRAINING_DIR,
    ARC_SEQ_LEN,
    ARCTask,
    add_arc_special_tokens,
    build_arc_example,
    collate_arc_batch,
    load_arc_tasks,
    move_arc_batch,
)
from embedded_programs.data.arc_synthetic import SyntheticARCGenerator
from embedded_programs.models.arc.arc_models import HybridARCGPT2LM
from embedded_programs.compiled_models.arc.grid_primitives import NUM_COLORS, NUM_PRIMITIVES
from embedded_programs.compiled_models.arc.verification import VerificationScorer
from embedded_programs.constants import DTYPE, MODELS_ROOT
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl
from embedded_programs.visualization import plot_training_summary

RESULTS_DIR: Path  # set in main()
PLOT_EVERY: int = 100
ARC_MODELS_DIR = MODELS_ROOT / "gpt2_arc"


def cache_task_data(
    model: HybridARCGPT2LM,
    task: ARCTask,
    token_map: dict[str, int],
    device: torch.device,
) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list]]:
    from embedded_programs.data.arc import build_arc_example, collate_arc_batch, move_arc_batch

    cached = []
    for train_input, train_output in task.train:
        proxy_task = ARCTask(
            task_id=f"meta_{task.task_id}",
            train=task.train,
            test=[(train_input, train_output)],
        )
        ex = build_arc_example(proxy_task, token_map, ARC_SEQ_LEN)
        if ex is None:
            continue
        batch = collate_arc_batch([ex])
        batch = move_arc_batch(batch, device)
        meta = batch["_meta"][0]
        gsep_positions = meta.get("gsep_positions", [])

        with torch.no_grad():
            hidden = model.model.transformer.wte(batch["input_ids"])
            pos_ids = torch.arange(batch["input_ids"].shape[1], device=device).unsqueeze(0)
            hidden = hidden + model.model.transformer.wpe(pos_ids)
            hidden = model.model.transformer.drop(hidden)
            for i, block in enumerate(model.model.transformer.h):
                if i == model.layer_index:
                    block_out = block.block(hidden)
                    hidden = block_out[0] if isinstance(block_out, tuple) else block_out
                    break
                else:
                    block_out = block(hidden)
                    hidden = block_out[0] if isinstance(block_out, tuple) else block_out

        indices = [p for p in gsep_positions if p < hidden.shape[1]]
        if not indices:
            indices = [0]
        desc = hidden[0, indices].detach().unsqueeze(0)
        desc_mask = torch.ones(1, len(indices), device=device, dtype=torch.bool)

        test_input_grid = meta.get("test_input_grid")
        target = meta.get("test_output_grid")
        if test_input_grid is None or target is None:
            continue

        grid_t = torch.tensor(test_input_grid, device=device, dtype=torch.long)
        grid_oh = F.one_hot(grid_t, NUM_COLORS).float().unsqueeze(0)
        target_t = torch.tensor(target, device=device, dtype=torch.long)

        train_pairs_oh = []
        for ti, to in task.train:
            ti_t = torch.tensor(ti, device=device, dtype=torch.long)
            to_t = torch.tensor(to, device=device, dtype=torch.long)
            train_pairs_oh.append((
                F.one_hot(ti_t, NUM_COLORS).float(),
                F.one_hot(to_t, NUM_COLORS).float(),
            ))

        cached.append((desc, desc_mask, grid_oh, target_t, train_pairs_oh))

    return cached


def inner_adapt_in_place(
    ep_layer: nn.Module,
    support_data: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list]],
    n_inner_steps: int = 5,
    inner_lr: float = 1e-3,
) -> None:
    selector = ep_layer.program_selector
    proxy = ep_layer.verification_proxy
    primitive_library = ep_layer.primitive_library
    max_steps = ep_layer.max_steps

    all_params = list(selector.parameters()) + list(proxy.parameters())
    for p in all_params:
        p.requires_grad_(True)
    opt = torch.optim.SGD(all_params, lr=inner_lr)

    for _ in range(n_inner_steps):
        opt.zero_grad()
        for desc, desc_mask, grid_oh, target_t, train_pairs_oh in support_data:
            prim_logits, prim_params, step_mask_val, pooled = selector(desc, desc_mask)

            v_features = VerificationScorer.score(
                prim_logits, prim_params, step_mask_val,
                train_pairs_oh, primitive_library, max_steps,
            )
            adjustments = proxy(pooled, v_features)
            prim_logits = prim_logits + adjustments

            predicted = ep_layer._execute_program(
                grid_oh, prim_logits, prim_params, step_mask_val, differentiable=True
            )

            tH, tW = target_t.shape
            pH, pW = predicted.shape[1], predicted.shape[2]
            mH, mW = min(tH, pH), min(tW, pW)
            pred_flat = predicted[0, :mH, :mW].reshape(-1, NUM_COLORS)
            target_flat = target_t[:mH, :mW].reshape(-1)
            loss = F.cross_entropy(pred_flat, target_flat) / len(support_data)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(all_params, 1.0)
        opt.step()

    del opt


def meta_train_phase(
    model: HybridARCGPT2LM,
    arc_tasks: list,
    synth_gen: SyntheticARCGenerator,
    token_map: dict[str, int],
    device: torch.device,
    total_steps: int = 5000,
    meta_batch_size: int = 4,
    inner_steps: int = 5,
    inner_lr: float = 1e-3,
    meta_lr: float = 3e-4,
    warmup_steps: int = 200,
    log_every: int = 100,
) -> list[dict[str, float]]:
    model.to(device)
    model.train()

    for p in model.model.parameters():
        p.requires_grad_(False)

    meta_params = list(model.ep_layer.program_selector.parameters()) + list(model.ep_layer.verification_proxy.parameters())
    for p in meta_params:
        p.requires_grad_(True)

    meta_optimizer = AdamW(meta_params, lr=meta_lr, weight_decay=0.01)

    def schedule(step: int) -> float:
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
    scheduler = LambdaLR(meta_optimizer, schedule)

    phase_dir = RESULTS_DIR / "phaseD_meta"
    phase_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = phase_dir / "train_metrics.jsonl"
    history: list[dict[str, float]] = []

    valid_tasks = [t for t in arc_tasks if len(t.train) >= 2]
    rng = random.Random(2026)

    for step in range(1, total_steps + 1):
        meta_optimizer.zero_grad(set_to_none=True)

        sampled = rng.sample(valid_tasks, min(meta_batch_size, len(valid_tasks)))
        total_outer_loss = torch.tensor(0.0, device=device)
        n_valid = 0

        for task in sampled:
            cached = cache_task_data(model, task, token_map, device)
            if len(cached) < 2:
                continue

            query_idx = rng.randint(0, len(cached) - 1)
            support = [c for i, c in enumerate(cached) if i != query_idx]
            query = cached[query_idx]

            orig_sel = copy.deepcopy(model.ep_layer.program_selector.state_dict())
            orig_prx = copy.deepcopy(model.ep_layer.verification_proxy.state_dict())

            inner_adapt_in_place(
                model.ep_layer,
                support,
                n_inner_steps=inner_steps,
                inner_lr=inner_lr,
            )

            desc, desc_mask, grid_oh, target_t, train_pairs_oh = query
            prim_logits, prim_params, step_mask_val, pooled = model.ep_layer.program_selector(desc, desc_mask)

            v_features = VerificationScorer.score(
                prim_logits, prim_params, step_mask_val,
                train_pairs_oh, model.ep_layer.primitive_library,
                model.ep_layer.max_steps,
            )
            adjustments = model.ep_layer.verification_proxy(pooled, v_features)
            prim_logits = prim_logits + adjustments

            predicted = model.ep_layer._execute_program(
                grid_oh, prim_logits, prim_params, step_mask_val, differentiable=True
            )

            tH, tW = target_t.shape
            pH, pW = predicted.shape[1], predicted.shape[2]
            mH, mW = min(tH, pH), min(tW, pW)
            pred_flat = predicted[0, :mH, :mW].reshape(-1, NUM_COLORS)
            target_flat = target_t[:mH, :mW].reshape(-1)
            outer_loss = F.cross_entropy(pred_flat, target_flat)

            outer_loss.backward()

            adapted_grads = {}
            for name, p in list(model.ep_layer.program_selector.named_parameters()) + list(model.ep_layer.verification_proxy.named_parameters()):
                if p.grad is not None:
                    adapted_grads[name] = p.grad.clone()

            model.ep_layer.program_selector.load_state_dict(orig_sel)
            model.ep_layer.verification_proxy.load_state_dict(orig_prx)

            sel_names = set(n for n, _ in model.ep_layer.program_selector.named_parameters())
            for name, p in model.ep_layer.program_selector.named_parameters():
                if name in adapted_grads:
                    if p.grad is None:
                        p.grad = adapted_grads[name]
                    else:
                        p.grad += adapted_grads[name]
            for name, p in model.ep_layer.verification_proxy.named_parameters():
                if name in adapted_grads:
                    if p.grad is None:
                        p.grad = adapted_grads[name]
                    else:
                        p.grad += adapted_grads[name]

            total_outer_loss = total_outer_loss + outer_loss.detach()
            n_valid += 1

        if n_valid > 0:
            for p in meta_params:
                if p.grad is not None:
                    p.grad /= n_valid
            torch.nn.utils.clip_grad_norm_(meta_params, 1.0)
            meta_optimizer.step()
            scheduler.step()

        record = {
            "step": step,
            "outer_loss": float(total_outer_loss.item() / max(n_valid, 1)),
            "n_valid_tasks": n_valid,
            "lr": float(scheduler.get_last_lr()[0]),
        }
        history.append(record)
        append_jsonl(metrics_path, record)
        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)

        if step % log_every == 0 or step == 1:
            print(
                f"[Phase D step {step}] outer_loss={record['outer_loss']:.4f} "
                f"n_valid={n_valid} lr={record['lr']:.6f}",
                flush=True,
            )

    for p in model.model.parameters():
        p.requires_grad_(True)

    return history


def main():
    global RESULTS_DIR
    parser = argparse.ArgumentParser(description="FOMAML meta-training for ARC")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--total-steps", type=int, default=5000)
    parser.add_argument("--meta-batch-size", type=int, default=4)
    parser.add_argument("--inner-steps", type=int, default=5)
    parser.add_argument("--inner-lr", type=float, default=1e-3)
    parser.add_argument("--meta-lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    setup_environment()
    set_global_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = load_tokenizer()
    token_map = add_arc_special_tokens(tokenizer)

    arc_tasks = load_arc_tasks(ARC_TRAINING_DIR)
    print(f"Loaded {len(arc_tasks)} ARC training tasks")

    RESULTS_DIR = timestamped_results_dir("gpt2_arc")
    setup_log_tee(RESULTS_DIR)

    synth_gen = SyntheticARCGenerator(seed=args.seed)

    model = HybridARCGPT2LM(layer_index=6, n_extra_tokens=len(token_map))
    model.load_checkpoint(Path(args.checkpoint))
    print(f"Loaded checkpoint: {args.checkpoint}")

    meta_train_phase(
        model=model,
        arc_tasks=arc_tasks,
        synth_gen=synth_gen,
        token_map=token_map,
        device=device,
        total_steps=args.total_steps,
        meta_batch_size=args.meta_batch_size,
        inner_steps=args.inner_steps,
        inner_lr=args.inner_lr,
        meta_lr=args.meta_lr,
    )

    plot_training_summary(RESULTS_DIR)
    print("Meta-training complete.")


if __name__ == "__main__":
    main()

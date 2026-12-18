#!/usr/bin/env python
"""Train the program head on gold programs (the supervised program side, as declared).

A question's program does not depend on the image, so the head reads a truncated, frozen,
text-only Qwen pass over the question and emits a skeleton softmax and per-slot value laws.
Trained with cross-entropy on the gold skeleton and its used slots over every training
question (original and generated). Reports skeleton, slot and full-program accuracy and the
top-k joint coverage on val, and saves ``program_head.pt`` for the reader's evaluation.

    OMP_NUM_THREADS=4 uv run python -u scripts/train/superclevr_program_head.py configs/<dataset>/<ts>_superclevr_program_head.yaml
"""
from __future__ import annotations

import json
import random
import sys
import time
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embedded_programs.superclevr.program.program_inventory import load_inventory, top_k_assignments  # noqa: E402
from embedded_programs.superclevr.program.programs import parse  # noqa: E402
from embedded_programs.superclevr.data.dataset import CACHE_ROOT, load_questions  # noqa: E402
from embedded_programs.config.cli import load_cli_config  # noqa: E402
from embedded_programs.superclevr.reader.heads import ProgramHead, save_program_head  # noqa: E402
from embedded_programs.superclevr.reader.objectives import program_supervision_loss  # noqa: E402
from embedded_programs.superclevr.reader.training import cosine_schedule  # noqa: E402
from embedded_programs.superclevr.reader.vlm import inner_model, load_vlm  # noqa: E402


def load_rows(split: str, tags, inventory):
    rows, encoded = [], {}
    for tag in tags:
        name = split if tag == "" else f"{split}_{tag}"
        programs = {int(k): v for k, v in json.loads((CACHE_ROOT / f"gold_programs_{name}.json").read_text()).items()}
        for row in load_questions(name):
            rows.append(row)
            encoded[row["question_index"]] = inventory.encode(parse(programs[row["question_index"]]))
    return rows, encoded


@torch.no_grad()
def question_states(model, tokenizer, questions, device):
    """``(hidden [B, T, H], mask [B, T])`` of the truncated text-only pass over the raw questions."""
    enc = tokenizer(questions, return_tensors="pt", padding=True).to(device)
    hidden = inner_model(model).language_model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"],
                                               use_cache=False).last_hidden_state
    return hidden, enc["attention_mask"].to(hidden.dtype)


@torch.no_grad()
def evaluate(head, model, tokenizer, rows, encoded, inventory, *, batch, k, device) -> dict:
    head.eval()
    skel_ok = slot_ok = full_ok = covered = 0
    for s in range(0, len(rows), batch):
        chunk = rows[s:s + batch]
        hidden, mask = question_states(model, tokenizer, [r["question"] for r in chunk], device)
        skel_logits, slot_logits = head(hidden, mask)
        skel_logp, slot_logp = skel_logits.log_softmax(-1), slot_logits.log_softmax(-1)
        gold_skel = torch.tensor([encoded[r["question_index"]][0] for r in chunk], device=device)
        gold_slots = torch.tensor([encoded[r["question_index"]][1] for r in chunk], device=device)
        used = inventory.used.to(device)[gold_skel]
        pred_skel, pred_slots = skel_logp.argmax(-1), slot_logp.argmax(-1)
        same_skel = pred_skel == gold_skel
        same_slots = ((pred_slots == gold_slots) | ~used).all(-1)
        skel_ok += int(same_skel.sum())
        slot_ok += int(((pred_slots == gold_slots) & used).sum()) / max(int(used.sum()), 1) * len(chunk)
        full_ok += int((same_skel & same_slots).sum())
        top_skel, top_slots, _ = top_k_assignments(skel_logp, slot_logp, inventory.used, k)
        hit = (top_skel == gold_skel[:, None]) & (((top_slots == gold_slots[:, None]) | ~used[:, None]).all(-1))
        covered += int(hit.any(-1).sum())
    head.train()
    n = len(rows)
    return {"n": n, "skeleton": skel_ok / n, "slots": slot_ok / n, "program": full_ok / n, f"top{k}_coverage": covered / n}


def main() -> None:
    cfg = load_cli_config(description=__doc__)
    torch.manual_seed(cfg.seed)
    device = cfg.device
    out = Path(cfg.output_root) / f"{datetime.now():%Y%m%d_%H%M%S}_{cfg.name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
    inventory = load_inventory()
    tags = [t for t in cfg.tags]
    train_rows, train_encoded = load_rows("train", tags, inventory)
    val_rows, val_encoded = load_rows("val", tags, inventory)
    rng = random.Random(cfg.seed)
    if cfg.max_train_rows:
        train_rows = rng.sample(train_rows, cfg.max_train_rows)
    val_rows = rng.sample(val_rows, min(cfg.val_limit, len(val_rows)))
    model, processor = load_vlm(cfg.model_path, read_layer=cfg.read_layer, device=device)
    model.eval()
    tokenizer = processor.tokenizer
    head = ProgramHead(n_skeletons=len(inventory.skeletons), dim=cfg.dim, n_layers=cfg.n_layers).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = cfg.epochs * ((len(train_rows) + cfg.batch_size - 1) // cfg.batch_size)
    schedule = cosine_schedule(optimizer, total, cfg.warmup_fraction)
    print(f"{cfg.name}: train {len(train_rows)} val {len(val_rows)} skeletons {len(inventory.skeletons)}", flush=True)
    step, best, history, t0 = 0, -1.0, [], time.time()
    for epoch in range(cfg.epochs):
        order = list(range(len(train_rows)))
        random.Random(cfg.seed + epoch).shuffle(order)
        for s in range(0, len(order), cfg.batch_size):
            chunk = [train_rows[i] for i in order[s:s + cfg.batch_size]]
            hidden, mask = question_states(model, tokenizer, [r["question"] for r in chunk], device)
            skel_logits, slot_logits = head(hidden, mask)
            loss = program_supervision_loss(
                skel_logits.log_softmax(-1), slot_logits.log_softmax(-1),
                torch.tensor([train_encoded[r["question_index"]][0] for r in chunk], device=device),
                torch.tensor([train_encoded[r["question_index"]][1] for r in chunk], device=device), inventory.used)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            if step % cfg.log_every == 0:
                print(f"step {step}/{total} loss {loss.item():.4f} | {(time.time() - t0) / step:.2f}s/step", flush=True)
            if step % cfg.eval_every == 0 or step == total:
                result = evaluate(head, model, tokenizer, val_rows, val_encoded, inventory, batch=cfg.batch_size,
                                  k=cfg.top_k, device=device)
                history.append({"step": step, **result})
                print(f"EVAL step {step} | " + " ".join(f"{k} {v:.4f}" for k, v in result.items() if k != "n"), flush=True)
                (out / "history.json").write_text(json.dumps(history, indent=1))
                if result["program"] > best:
                    best = result["program"]
                    save_program_head(out, head, cfg.to_dict(), inventory)
    (out / "summary.json").write_text(json.dumps({"best_val_program": best, "history": history}, indent=1))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()

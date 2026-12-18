"""Text-answer fine-tune baseline for the text tasks: LoRA on the answer string of the same
training rows the adapters see, scored by closed vocabulary at evaluation so that its
confidence is the normalized probability of the argmax answer. This is CLUTRR's counterpart
of the Super-CLEVR text fine-tune. Writes ``eval_initial.json`` (zero-shot) and
``eval_final.json`` in the tool-RL format so the paper tables read it unchanged.

    OMP_NUM_THREADS=4 uv run python -u scripts/train/text_sft.py configs/<dataset>/<ts>_clutrr_sft_qwen_s0.yaml
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import yaml

from embedded_programs.gsm8k.data.answer_only import pad_ids
from embedded_programs.core.lm_family import MODEL_PATHS, apply_lora, chat_prompt, load_causal_lm
from embedded_programs.superclevr.reader.text_baseline import target_text_nll
from embedded_programs.superclevr.reader.training import cosine_schedule
from embedded_programs.training.grpo_text import dump
from embedded_programs.training.text_tasks import get_task
from scripts.train.text_grpo import summarize

END_OF_TURN = {"qwen": "<|im_end|>", "gemma": "<turn|>"}


def encode_prompts(tok, task, rows, device):
    prompts = [tok.encode(chat_prompt(tok, task.instruction("sft"), task.body(row)), add_special_tokens=False)
               for row in rows]
    ids, mask = pad_ids(prompts, int(tok.pad_token_id), side="left")
    return {"input_ids": ids.to(device), "attention_mask": mask.to(device)}


@torch.no_grad()
def evaluate(model, tok, task, rows, cfg, end_id):
    """Closed-vocabulary law over the task's answers for every row; the argmax is the prediction."""
    model.eval()
    vocab = list(task.vocabulary)
    results = []
    for start in range(0, len(rows), cfg["eval_batch"]):
        chunk = rows[start:start + cfg["eval_batch"]]
        inputs = encode_prompts(tok, task, [row for row in chunk for _ in vocab], cfg["device"])
        nll = target_text_nll(model, tok, inputs, vocab * len(chunk), end_id=end_id, reduce=False)
        law = (-nll.view(len(chunk), len(vocab))).log_softmax(-1).exp().cpu()
        for row, probs in zip(chunk, law):
            pred = vocab[int(probs.argmax())]
            results.append({"id": task.row_id(row), "pred": pred, "gold": task.gold(row),
                            "correct": bool(task.correct(pred, row)), "conf": float(probs.max()),
                            "missing_conf": False, "tokens": len(tok.encode(pred, add_special_tokens=False)) + 1,
                            "truncated": False, "text": pred, "probs": [round(float(p), 6) for p in probs],
                            **task.metadata(row)})
        print(f"  eval {len(results)}/{len(rows)} acc={sum(r['correct'] for r in results) / len(results):.4f}",
              flush=True)
    model.train()
    return {"metrics": summarize(results), "rows": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    raw = yaml.safe_load(args.config.read_text())
    cfg = dict(raw.get("run", raw))
    cfg.update(config_path=str(args.config), mode="sft")
    cfg.setdefault("device", "cuda:0")
    torch.set_num_threads(cfg.get("cpu_threads", 4))
    torch.manual_seed(cfg["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    task = get_task(cfg["task"], cfg.get("data", {}))
    cfg["instruction"] = task.instruction("sft")
    dump(out / "config.json", cfg)
    rng = random.Random(cfg["seed"])
    train = task.load("train")
    if cfg.get("train_limit"):
        train = train[:cfg["train_limit"]]
    validation = rng.sample(task.load("validation"), min(cfg["eval_limit"], len(task.load("validation"))))
    test = task.load("test")
    if cfg.get("final_eval_limit"):
        test = test[:cfg["final_eval_limit"]]
    print(f"task={task.name} train={len(train)} monitor={len(validation)} test={len(test)}", flush=True)
    model, tok = load_causal_lm(MODEL_PATHS[cfg["backbone"]], device=cfg["device"], padding_side="left")
    end_id = tok.convert_tokens_to_ids(END_OF_TURN[cfg["backbone"]])
    model = apply_lora(model, rank=cfg["lora_rank"], alpha=cfg["lora_alpha"], dropout=cfg.get("lora_dropout", .05),
                       linear_attention=cfg.get("lora_linear_attention", True))
    start = time.monotonic()
    if cfg.get("eval_initial", True):        # the zero-shot closed-vocabulary baseline, before any update
        dump(out / "eval_initial.json", {"config": cfg, **evaluate(model, tok, task, test, cfg, end_id)})
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg.get("weight_decay", .01))
    steps_per_epoch = (len(train) + cfg["batch_size"] - 1) // cfg["batch_size"]
    total = min(cfg["epochs"] * steps_per_epoch, cfg.get("max_steps") or 10 ** 9)
    schedule = cosine_schedule(optimizer, total, cfg.get("warmup_fraction", .03))
    micro = cfg["micro_batch"]
    step, best = 0, -1.
    model.train()
    for epoch in range(cfg["epochs"]):
        order = list(range(len(train)))
        rng.shuffle(order)
        for s in range(0, len(order), cfg["batch_size"]):
            if step >= total:
                break
            batch = [train[i] for i in order[s:s + cfg["batch_size"]]]
            begin, losses = time.monotonic(), []
            for m in range(0, len(batch), micro):
                chunk = batch[m:m + micro]
                loss = target_text_nll(model, tok, encode_prompts(tok, task, chunk, cfg["device"]),
                                       [task.gold(row) for row in chunk], end_id=end_id)
                (loss * len(chunk) / len(batch)).backward()
                losses.append(loss.item())
            torch.nn.utils.clip_grad_norm_(params, 1.)
            optimizer.step()
            schedule.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            record = {"step": step, "epoch": epoch, "loss": sum(losses) / len(losses),
                      "lr": schedule.get_last_lr()[0], "seconds": time.monotonic() - begin}
            if step % cfg["eval_every"] == 0 or step == total:
                result = evaluate(model, tok, task, validation, cfg, end_id)
                record["validation"] = result["metrics"]
                dump(out / f"eval_step{step}.json", {"config": cfg, **result})
                if result["metrics"]["acc"] > best:      # checkpoint selection on validation only
                    best = result["metrics"]["acc"]
                    model.save_pretrained(out / "adapter")
                    tok.save_pretrained(out / "adapter")
                torch.cuda.empty_cache()
            with (out / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            if step % cfg.get("log_every", 10) == 0 or "validation" in record:
                print(json.dumps({k: v for k, v in record.items() if k != "validation"}
                                 | ({"val_acc": record["validation"]["acc"]} if "validation" in record else {})),
                      flush=True)
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    set_peft_model_state_dict(model, load_file(out / "adapter" / "adapter_model.safetensors"))
    final = {"config": cfg, "best_validation_acc": best, **evaluate(model, tok, task, test, cfg, end_id),
             "seconds": time.monotonic() - start}
    dump(out / "eval_final.json", final)
    print(f"test: {json.dumps({k: v for k, v in final['metrics'].items() if k != 'by_length'})}", flush=True)


if __name__ == "__main__":
    main()

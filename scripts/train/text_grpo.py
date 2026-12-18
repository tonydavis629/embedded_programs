"""Train a text-written tool call with correctness and a Brier confidence penalty."""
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

from embedded_programs.evaluation.calibration import confidence_metrics
from embedded_programs.core.lm_family import (
    MODEL_PATHS, apply_lora, chat_prompt, checkpoint_text_mlps, load_causal_lm,
)
from embedded_programs.training.grpo_text import advantages, dump, expand_advantages, generate, train_step
from embedded_programs.training.rlcr import CONFIDENCE_INSTRUCTION, parse_confidence, rlcr_reward
from embedded_programs.training.text_tasks import get_task


def prompt_ids(tok, task, row, mode, *, thinking=False, confidence=True):
    instruction = task.instruction(mode)
    if not confidence:
        instruction = instruction.removesuffix("\n" + CONFIDENCE_INSTRUCTION)
    return tok.encode(chat_prompt(tok, instruction, task.body(row), thinking=thinking), add_special_tokens=False)


def summarize(rows, *, breakdowns=True):
    result = confidence_metrics([r["conf"] for r in rows], [r["correct"] for r in rows])
    n = len(rows)
    result.update(conf_missing_rate=sum(r["missing_conf"] for r in rows) / n,
                  truncated_rate=sum(r["truncated"] for r in rows) / n,
                  mean_tokens=sum(r["tokens"] for r in rows) / n)
    if breakdowns and "length" in rows[0]:
        result["by_length"] = {str(length): summarize([r for r in rows if r["length"] == length], breakdowns=False)
                               for length in sorted({r["length"] for r in rows})}
        for name, keep in (("short", lambda r: r["length"] <= 4), ("long", lambda r: r["length"] >= 5)):
            if part := [r for r in rows if keep(r)]:
                result[name] = summarize(part, breakdowns=False)
    return result


@torch.no_grad()
def evaluate(model, tok, task, rows, cfg):
    """Generate and execute from public inputs, then compare frozen predictions to labels."""
    model.eval()
    results = []
    batch_size = cfg.get("eval_batch", cfg["gen_batch"])
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        prompts = [prompt_ids(tok, task, row, cfg["mode"], thinking=cfg.get("thinking", False),
                              confidence=cfg.get("confidence", True)) for row in chunk]
        completions = generate(model, tok, prompts, max_new=cfg["max_new"], batch=batch_size,
                               device=cfg["device"], sample=False)
        for row, completion in zip(chunk, completions):
            text = tok.decode(completion, skip_special_tokens=True)
            pred = task.predict(cfg["mode"], text, task.public_row(row))
            confidence = parse_confidence(text)
            results.append({"id": task.row_id(row), "pred": pred, "gold": task.gold(row),
                            "correct": bool(task.correct(pred, row)),
                            "conf": .5 if confidence is None else confidence,
                            "missing_conf": confidence is None, "tokens": len(completion),
                            "truncated": len(completion) >= cfg["max_new"], "text": text,
                            **task.metadata(row)})
        print(f"  eval {len(results)}/{len(rows)} acc={sum(r['correct'] for r in results) / len(results):.4f}",
              flush=True)
    return {"metrics": summarize(results), "rows": results}


def save_training(model, tok, optimizer, rng, step, out, cfg):
    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    state = {"step": step, "optimizer": optimizer.state_dict(), "random": rng.getstate(),
             "torch_rng": torch.get_rng_state()}
    if torch.device(cfg["device"]).type == "cuda":
        state["cuda_rng"] = torch.cuda.get_rng_state(cfg["device"])
    torch.save(state, out / "training_state.pt")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--mode", choices=("tool", "cot"))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    raw = yaml.safe_load(args.config.read_text())
    cfg = dict(raw.get("run", raw))
    cfg["config_path"] = str(args.config)
    cfg["terminal_policy_credit"] = True
    cfg.setdefault("device", "cuda:0")
    cfg.setdefault("mode", "tool")
    cfg.setdefault("baseline", "mean_center")
    cfg.setdefault("reward", "rlcr")
    if args.mode:
        cfg["mode"] = args.mode
    if cfg["reward"] not in ("rlcr", "grpo"):
        raise ValueError("reward must be rlcr or grpo")
    torch.set_num_threads(cfg.get("cpu_threads", 4))
    torch.manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    task = get_task(cfg["task"], cfg.get("data", {}))
    cfg["instruction"] = task.instruction(cfg["mode"])
    dump(out / "config.json", cfg)
    train = task.load("train") if not args.eval_only else []
    validation = task.load("validation") if not args.eval_only else []
    if cfg.get("train_limit"):
        train = train[:cfg["train_limit"]]
    if cfg.get("eval_limit"):
        validation = validation[:cfg["eval_limit"]]
    print(f"task={task.name} train={len(train)} monitor={len(validation)} reward={cfg['reward']}", flush=True)
    model, tok = load_causal_lm(MODEL_PATHS[cfg["backbone"]], device=cfg["device"], padding_side="left")
    adapter = out / "adapter" if args.resume else cfg.get("adapter")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=not args.eval_only)
    elif not args.eval_only:
        model = apply_lora(model, rank=cfg["lora_rank"], alpha=cfg["lora_alpha"], dropout=0.)
    if cfg.get("gradient_checkpointing", False) and not args.eval_only:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if cfg.get("mlp_checkpointing", False) and not args.eval_only:
        checkpoint_text_mlps(model)
    start = time.monotonic()
    if not args.eval_only:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                       lr=cfg["learning_rate"], weight_decay=0., betas=(.9, .99))
        first_step = 1
        if args.resume:
            state = torch.load(out / "training_state.pt", map_location="cpu", weights_only=False)
            optimizer.load_state_dict(state["optimizer"])
            rng.setstate(state["random"])
            torch.set_rng_state(state["torch_rng"])
            if "cuda_rng" in state:
                torch.cuda.set_rng_state(state["cuda_rng"], cfg["device"])
            first_step = state["step"] + 1
        elif cfg.get("eval_initial", True):
            initial = evaluate(model, tok, task, validation, cfg)
            dump(out / "eval_initial.json", {"config": cfg, **initial})
            torch.cuda.empty_cache()
        for step in range(first_step, cfg["max_steps"] + 1):
            begin = time.monotonic()
            rows = rng.sample(train, min(cfg["batch_size"], len(train)))
            prompts = [prompt_ids(tok, task, row, cfg["mode"]) for row in rows]
            G = cfg["G"]
            model.eval()
            generation_start = time.monotonic()
            completions = generate(model, tok, [p for p in prompts for _ in range(G)],
                                   max_new=cfg["max_new"], batch=cfg["gen_batch"], device=cfg["device"],
                                   sample=True, temperature=cfg["temperature"], include_eos=True)
            generation_seconds = time.monotonic() - generation_start
            scoring_start = time.monotonic()
            rewards, correct, confidence = [], [], []
            for i, completion in enumerate(completions):
                row = rows[i // G]
                text = tok.decode(completion, skip_special_tokens=True)
                pred = task.predict(cfg["mode"], text, task.public_row(row))
                hit = bool(task.correct(pred, row))
                conf = parse_confidence(text)
                correct.append(hit)
                confidence.append(conf)
                rewards.append(float(hit) if cfg["reward"] == "grpo" else rlcr_reward(hit, conf))
            # Keep one complete group for diagnosing reward/format failures without
            # using test answers to choose prompts or training hyperparameters.
            with (out / "training_traces.jsonl").open("a") as handle:
                handle.write(json.dumps({"step": step, "row_id": task.row_id(rows[0]),
                    "texts": [tok.decode(c, skip_special_tokens=True) for c in completions[:G]],
                    "rewards": rewards[:G], "correct": correct[:G], "confidence": confidence[:G]}) + "\n")
            credit = advantages(rewards, G=G, baseline=cfg["baseline"])
            expanded = expand_advantages(credit, completions)
            samples = [(prompts[i // G], c, a) for i, (c, a) in enumerate(zip(completions, expanded))]
            scoring_seconds = time.monotonic() - scoring_start
            model.train()
            update_start = time.monotonic()
            stats = train_step(model, tok, optimizer, samples, micro=cfg["micro_batch"],
                               w_kl=cfg["w_kl"], device=cfg["device"])
            update_seconds = time.monotonic() - update_start
            n = len(rewards)
            record = {"step": step, "seconds": time.monotonic() - begin,
                      "generation_seconds": generation_seconds, "scoring_seconds": scoring_seconds,
                      "update_seconds": update_seconds,
                      "reward": sum(rewards) / n, "accuracy": sum(correct) / n,
                      "conf_missing_rate": sum(c is None for c in confidence) / n,
                      "nonzero_advantage_rate": sum(a != 0 for a in credit) / n,
                      "mean_tokens": sum(map(len, completions)) / n, **stats}
            with (out / "history.jsonl").open("a") as handle:
                handle.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            if step % cfg["eval_every"] == 0 or step == cfg["max_steps"]:
                save_training(model, tok, optimizer, rng, step, out, cfg)
                result = evaluate(model, tok, task, validation, cfg)
                dump(out / f"eval_step{step}.json", {"config": cfg, **result})
                torch.cuda.empty_cache()
    splits = task.eval_splits() if hasattr(task, "eval_splits") else ["test"]
    final = {"config": cfg, "slices": {}}
    for split in splits:
        rows = task.load(split)
        if cfg.get("final_eval_limit"):
            rows = rows[:cfg["final_eval_limit"]]
        result = evaluate(model, tok, task, rows, cfg)
        if split == "test":
            final.update(result)
        else:
            final["slices"][split] = result
        final["seconds"] = time.monotonic() - start
        dump(out / "eval_final.json", final)
        print(f"{split}: {json.dumps(result['metrics'])}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

"""
2-phase GPT-2 addition training with encoder-decoder split.

Phase 1: baseline GPT-2 on mixed language + arithmetic text.
Phase 2: GPT2AdditionHybrid with Spirit20 encoder (early layer) and decoder
(late layer), trained with encoder/decoder supervision losses.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from embedded_programs.config_loader import load_config
from embedded_programs.constants import (
    MODELS_ROOT,
    DTYPE,
    TRAIN_TEMPLATES,
    NOVEL_TEMPLATES,
)
from embedded_programs.data.batches import MixedBatchGenerator, move_batch
from embedded_programs.data.language import load_or_prepare_language_chunks
from embedded_programs.evaluation import evaluate_arithmetic, evaluate_perplexity
from embedded_programs.models.baseline import BaselineGPT2LM
from embedded_programs.models.addition.gpt2_addition_model import (
    GPT2AdditionHybrid,
    focus_loss,
    diagnostic_probe,
    diagnostic_detail,
)
from embedded_programs.runtime import setup_environment, load_tokenizer, set_global_seed
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

RESULTS_DIR: Path  # set in main()
MODEL_DIR = "gpt2_addition"


def main():
    global RESULTS_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="scripts/train/configs/train_gpt2_addition.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg.get("seed", 2026)
    log_every = cfg.get("log_every", 100)
    setup_environment()
    set_global_seed(seed)

    RESULTS_DIR = timestamped_results_dir(MODEL_DIR)
    setup_log_tee(RESULTS_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = load_tokenizer()

    lang_train = load_or_prepare_language_chunks(tokenizer, "train", max_chunks=50000)
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256)

    baseline_path = MODELS_ROOT / MODEL_DIR / "phase1_baseline.pt"

    # ── Phase 1: baseline GPT-2 ──────────────────────────────────────────
    if baseline_path.exists():
        print(f"\n=== Phase 1 checkpoint found at {baseline_path}, skipping ===")
    else:
        print("=" * 70)
        print("PHASE 1: Baseline GPT-2 + language + arithmetic text")
        print("=" * 70)

        p1 = cfg["phase1"]
        batch_gen = MixedBatchGenerator(
            tokenizer=tokenizer,
            language_chunks=lang_train,
            target_fraction=p1["arith_token_fraction"],
            seed=seed + p1.get("seed_offset", 11),
        )

        baseline = BaselineGPT2LM().to(device)
        optimizer = AdamW(baseline.parameters(), lr=p1["lm_lr"])

        warmup = p1["warmup_steps"]
        total = p1["total_steps"]
        eval_every = p1["eval_every"]
        scheduler = LambdaLR(optimizer, lambda step: min(1.0, step / max(warmup, 1)))

        baseline.train()
        for step in range(1, total + 1):
            batch = batch_gen.next_batch(p1["batch_size"])
            batch = move_batch(batch, device)
            with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                outputs = baseline(batch)
            outputs.loss.backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

            if step % log_every == 0 or step == 1:
                print(f"[Phase 1 step {step}/{total}] loss={outputs.loss.item():.4f}", flush=True)

            if step % eval_every == 0 or step == total:
                ppl = evaluate_perplexity(baseline, lang_val[:64], device)
                print(f"  Step {step}: ppl={ppl:.2f}")
                baseline_path.parent.mkdir(parents=True, exist_ok=True)
                baseline.save_checkpoint(baseline_path)
                baseline.train()

        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline.save_checkpoint(baseline_path)
        print(f"Phase 1 done. Saved to {baseline_path}")
        del baseline, optimizer, scheduler
        torch.cuda.empty_cache()

    # ── Phase 2: hybrid with encoder-decoder split ────────────────────────
    print("\n" + "=" * 70)
    print("PHASE 2: GPT2AdditionHybrid with encoder-decoder split")
    print("=" * 70)

    p2 = cfg["phase2"]
    early_layer = cfg.get("early_layer", 1)
    late_layer = cfg.get("late_layer", 10)
    print(f"  Encoder layer: {early_layer}, Decoder layer: {late_layer}")
    model = GPT2AdditionHybrid(early_layer=early_layer, late_layer=late_layer).to(device)
    model.load_baseline_checkpoint(baseline_path)

    digit_token_ids = [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
    model.set_digit_token_ids(digit_token_ids)

    optimizer = AdamW([
        {"params": model.base_parameters(), "lr": p2["lm_lr"]},
        {"params": model.interface_parameters(), "lr": p2["interface_lr"]},
    ])

    warmup = p2["warmup_steps"]
    total = p2["total_steps"]
    eval_every = p2["eval_every"]
    scheduler = LambdaLR(optimizer, lambda step: min(1.0, step / max(warmup, 1)))

    batch_gen = MixedBatchGenerator(
        tokenizer=tokenizer,
        language_chunks=lang_train,
        target_fraction=p2["arith_token_fraction"],
        seed=seed + p2.get("seed_offset", 22),
    )

    lm_head_weight = model.model.lm_head.weight
    boost_warmup_steps = p2.get("boost_warmup_steps", 600)
    boost_rampdown_start = p2.get("boost_rampdown_start", 600)
    boost_rampdown_end = p2.get("boost_rampdown_end", 1200)
    detector_anneal_steps = p2.get("detector_anneal_steps", 600)
    confidence_threshold = p2.get("confidence_threshold", 0.8)
    model.set_boost_fraction(0.0)
    model.set_boost_rampdown(1.0)
    model.set_confidence_threshold(confidence_threshold)

    p2_patience: PatienceTracker | None = None
    if p2.get("patience_steps") is not None:
        p2_patience = PatienceTracker(p2["patience_steps"], eval_every)

    eval_examples = cfg.get("eval", {}).get("num_examples", 32)
    final_path = MODELS_ROOT / MODEL_DIR / "phase2_final.pt"
    model.train()
    best_acc = 0.0

    for step in range(1, total + 1):
        model.set_boost_fraction(min(1.0, step / max(boost_warmup_steps, 1)))
        if step < boost_rampdown_start:
            boost_rampdown = 1.0
        elif step < boost_rampdown_end:
            boost_rampdown = 1.0 - (step - boost_rampdown_start) / (boost_rampdown_end - boost_rampdown_start)
        else:
            boost_rampdown = 0.0
        model.set_boost_rampdown(boost_rampdown)
        dec_loss_weight = 2.0 * boost_rampdown
        detector_prob = min(1.0, step / max(detector_anneal_steps, 1))
        model.encoder.set_detector_prob(detector_prob)

        batch = batch_gen.next_batch(p2["batch_size"])
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)

        lm_loss = outputs.loss
        foc = focus_loss(outputs.logits, batch)
        enc_loss = model.encoder.encoder_supervision_loss(batch)
        dec_loss = model.decoder_module.decoder_supervision_loss(lm_head_weight, digit_token_ids)
        det_loss = model.encoder.expression_detector_loss(batch)
        rp_loss = model.encoder.result_predictor_loss(batch)
        loss = lm_loss + foc + 2.0 * enc_loss + dec_loss_weight * dec_loss + 1.0 * det_loss + 1.0 * rp_loss

        loss.backward()
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        if step % log_every == 0 or step == 1:
            print(f"[Phase 2 step {step}/{total}] loss={loss.item():.4f}", flush=True)

        append_jsonl(RESULTS_DIR / "phase2" / "train_metrics.jsonl", {
            "step": step, "loss": float(loss.item()),
            "lm_loss": float(lm_loss.item()), "focus_loss": float(foc.item()),
            "enc_loss": float(enc_loss.item()), "dec_loss": float(dec_loss.item()),
            "det_loss": float(det_loss.item()), "rp_loss": float(rp_loss.item()),
            "detector_prob": detector_prob,
            "boost_rampdown": boost_rampdown,
            "dec_loss_weight": dec_loss_weight,
        })

        if step % cfg.get("plot_every", 100) == 0:
            plot_training_summary(RESULTS_DIR)

        if step % eval_every == 0 or step == total:
            probe = diagnostic_probe(model, batch)
            if probe:
                diagnostic_detail(model, batch, tokenizer=tokenizer, max_examples=3)
            ppl = evaluate_perplexity(model, lang_val[:64], device)
            train_acc = evaluate_arithmetic(model, tokenizer, device, eval_examples, TRAIN_TEMPLATES, seed=9999)
            novel_acc = evaluate_arithmetic(model, tokenizer, device, eval_examples, NOVEL_TEMPLATES, seed=9998)

            probe_str = ""
            if probe:
                probe_str = (f" enc_digit_acc={probe['enc_digit_acc']:.3f}"
                             f" prog_correct={probe['prog_correct']:.3f}"
                             f" avg_min_conf={probe['avg_min_conf']:.3f}"
                             f" n_active={probe['n_active']}")
            print(f"  Step {step}: ppl={ppl:.2f} "
                  f"train_exact={train_acc['exact_match']:.3f} "
                  f"novel_exact={novel_acc['exact_match']:.3f}"
                  f" boost_frac={model._boost_fraction:.3f}"
                  f" boost_rampdown={boost_rampdown:.3f}"
                  f" det_prob={detector_prob:.3f}{probe_str}")

            append_jsonl(RESULTS_DIR / "phase2" / "eval_probe.jsonl", {
                "step": step,
                "train_exact_match": train_acc["exact_match"],
                "train_digit_accuracy": train_acc["digit_accuracy"],
                "novel_exact_match": novel_acc["exact_match"],
                "novel_digit_accuracy": novel_acc["digit_accuracy"],
                "ppl": ppl,
            })

            final_path.parent.mkdir(parents=True, exist_ok=True)
            model.save_checkpoint(final_path)

            if p2_patience is not None:
                p2_patience.update(step, exact_match=train_acc["exact_match"],
                                   digit_accuracy=train_acc["digit_accuracy"])
                if p2_patience.should_stop():
                    print(f"  Patience early stop at step {step}")
                    break

            if train_acc["exact_match"] > best_acc:
                best_acc = train_acc["exact_match"]
                best_path = MODELS_ROOT / MODEL_DIR / "phase2_best.pt"
                best_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(best_path)
                print(f"  New best: {best_acc:.3f}, saved to {best_path}")

            if train_acc["exact_match"] >= 1.0 and novel_acc["exact_match"] >= 1.0:
                print("  100% accuracy on both templates. Stopping early.")
                break
            model.train()

    final_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_checkpoint(final_path)

    # ── Final evaluation ─────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("FINAL EVALUATION")
    print("=" * 70)
    ppl = evaluate_perplexity(model, lang_val[:256], device)
    print(f"Perplexity: {ppl:.2f}")

    final_eval = cfg.get("eval", {}).get("final_num_examples", 2000)
    for label, templates, s in [("train_templates", TRAIN_TEMPLATES, 7777),
                                 ("novel_templates", NOVEL_TEMPLATES, 8888)]:
        r = evaluate_arithmetic(model, tokenizer, device, final_eval, templates, seed=s)
        print(f"{label}: exact={r['exact_match']:.3f} digit={r['digit_accuracy']:.3f}")

    results_path = RESULTS_DIR / "training_results.json"
    with open(results_path, "w") as f:
        json.dump({"perplexity": ppl, "phase2_steps": step, "best_train_exact": best_acc},
                  f, indent=2, default=str)
    print(f"\nResults saved to {results_path}")
    plot_training_summary(RESULTS_DIR)
    print("Done.")


if __name__ == "__main__":
    main()

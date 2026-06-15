"""
2-phase kinematic equations training with abacus embeddings.

Phase 1 trains a baseline BaselineGPT2LM on natural language mixed
with kinematic equation text, building familiarity with numerical tokens.
Phase 2 fine-tunes a KinematicsHybridGPT2 that inserts a looped kinematic
transformer program at layer 6 using abacus (unspaced-digit) position
encodings.  The interface weights train at a higher learning rate than the
GPT-2 backbone.  Final evaluation covers all kinematic equation types on
both train and novel templates, reporting exact-match and digit accuracy.
"""

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from embedded_programs.compiled_models.kinematics.kinematics import (
    LoopedKinematicTransformer,
    OUT_V1,
    OUT_DX1,
    kinematics_ground_truth,
)
from embedded_programs.config_loader import load_config
from embedded_programs.data.kinematics import (
    ALL_EQ_TYPES,
    EQ_NAMES,
    KinematicsDataEncoder,
    TRAIN_TEMPLATES,
    NOVEL_TEMPLATES,
)
from embedded_programs.data.kinematics import KinematicsMixedBatchGenerator
from embedded_programs.data.language import load_or_prepare_language_chunks
from embedded_programs.data.kinematics import evaluate_kinematics, evaluate_perplexity
from embedded_programs.models.baseline import BaselineGPT2LM
from embedded_programs.models.kinematics.kinematics_model import KinematicsHybridGPT2
from embedded_programs.runtime import setup_environment, load_tokenizer, set_global_seed
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import (
    KIN_MODELS_DIR as MODELS_DIR,
    train_phase_kinematics as train_phase,
)
from embedded_programs.visualization import plot_training_summary

LAYER_INDEX = 6


def main():
    parser = argparse.ArgumentParser(description="Train GPT-2 + kinematics embedded program.")
    parser.add_argument("--config", type=str, default="scripts/train/configs/train_gpt2_kinematics.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--phase2-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, {
        "seed": args.seed,
        "phase2.total_steps": args.phase2_steps,
    })

    seed = cfg.get("seed", 2026)
    p1 = cfg.get("phase1", {})
    p2 = cfg.get("phase2", {})

    setup_environment()
    set_global_seed(seed)
    tokenizer = load_tokenizer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    RESULTS_DIR = timestamped_results_dir("gpt2_kinematics")
    setup_log_tee(RESULTS_DIR)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Verifying looped kinematic transformer ===")
    kt = LoopedKinematicTransformer()
    test_cases = [
        (5, 3, 4, 0, 0, "single"),
        (10, 6, 3, 4, 2, "two-phase"),
        (0, 10, 5, 0, 3, "coast"),
    ]
    for v0, a1, t1, a2, t2, desc in test_cases:
        x_out, iters = kt.forward(v0, a1, t1, a2, t2)
        truth = kinematics_ground_truth(v0, a1, t1, a2, t2)
        print(
            f"  {desc}: v1={x_out[OUT_V1]:.0f}(exp {truth['v1']:.0f}) "
            f"dx1={x_out[OUT_DX1]:.0f}(exp {truth['dx1']:.0f}) iters={iters}"
        )

    print("\n=== Testing data encoder (unspaced) ===")
    encoder = KinematicsDataEncoder(tokenizer)
    for eq_type in ALL_EQ_TYPES:
        sample = encoder.build_sample(
            random.Random(42), eq_type=eq_type, training=False
        )
        text = tokenizer.decode(sample["input_ids"][: sum(sample["attention_mask"])])
        print(
            f"  {EQ_NAMES[eq_type]}: {text[:120]}... output={sample['output_val']} num_result_tokens={sample['num_result_tokens']}"
        )

    print("\n=== Loading language data ===")
    lang_train = load_or_prepare_language_chunks(tokenizer, "train")
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256)

    phase1_ckpt = MODELS_DIR / "phase1_abacus_final.pt"
    if not phase1_ckpt.exists():
        print("\n=== Phase 1: Baseline GPT-2 on kinematics + language ===")
        baseline = BaselineGPT2LM()
        gen1 = KinematicsMixedBatchGenerator(
            tokenizer, lang_train, target_fraction=p1.get("target_fraction", 0.20), seed=seed + p1.get("seed_offset", 11)
        )
        train_phase(
            model=baseline,
            generator=gen1,
            device=device,
            tokenizer=tokenizer,
            val_chunks=lang_val,
            total_steps=p1.get("total_steps", 5000),
            batch_size=p1.get("batch_size", 32),
            lm_lr=p1.get("lm_lr", 5e-5),
            interface_lr=None,
            warmup_steps=p1.get("warmup_steps", 500),
            eval_every=p1.get("eval_every", 1000),
            phase_name="phase1_abacus",
            hybrid=False,
            plot_dir=RESULTS_DIR,
            plot_every=cfg.get("plot_every", 100),
            results_dir=RESULTS_DIR,
            patience_steps=p1.get("patience_steps"),
            checkpoint_path=phase1_ckpt,
            log_every=cfg.get("log_every", 100),
        )
        baseline.save_checkpoint(phase1_ckpt)
        print(f"  Phase 1 checkpoint saved to {phase1_ckpt}")
    else:
        print(f"\n=== Phase 1 checkpoint found at {phase1_ckpt}, skipping ===")

    print("\n=== Phase 2: Hybrid GPT-2 with looped kinematic transformer (abacus) ===")
    hybrid = KinematicsHybridGPT2(layer_index=LAYER_INDEX)
    hybrid.load_baseline_checkpoint(phase1_ckpt)
    hybrid.to(device)

    ppl_before = evaluate_perplexity(hybrid, lang_val[:64], device)
    print(f"  Perplexity before fine-tuning: {ppl_before:.2f}")

    gen2 = KinematicsMixedBatchGenerator(
        tokenizer, lang_train, target_fraction=p2.get("target_fraction", 0.50), seed=seed + p2.get("seed_offset", 22)
    )
    phase2_ckpt = MODELS_DIR / "phase2_abacus_final.pt"
    train_phase(
        model=hybrid,
        generator=gen2,
        device=device,
        tokenizer=tokenizer,
        val_chunks=lang_val,
        total_steps=p2.get("total_steps", 10000),
        batch_size=p2.get("batch_size", 32),
        lm_lr=p2.get("lm_lr", 1e-5),
        interface_lr=p2.get("interface_lr", 1e-3),
        warmup_steps=p2.get("warmup_steps", 500),
        eval_every=p2.get("eval_every", 1000),
        phase_name="phase2_abacus",
        hybrid=True,
        plot_dir=RESULTS_DIR,
        plot_every=cfg.get("plot_every", 100),
        results_dir=RESULTS_DIR,
        patience_steps=p2.get("patience_steps"),
        log_every=cfg.get("log_every", 100),
        checkpoint_path=phase2_ckpt,
    )
    hybrid.save_checkpoint(phase2_ckpt)

    print("\n=== Final Evaluation ===")
    hybrid.set_digit_token_ids(
        [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
    )

    eval_cfg = cfg.get("eval", {})
    final_eval_examples = eval_cfg.get("final_num_examples", 256)
    for eq_type in ALL_EQ_TYPES:
        for label, tpls in [("train", TRAIN_TEMPLATES), ("novel", NOVEL_TEMPLATES)]:
            result = evaluate_kinematics(
                hybrid,
                tokenizer,
                device,
                num_examples=final_eval_examples,
                eq_type=eq_type,
                seed=2026 + 300 + eq_type,
                templates=tpls,
            )
            print(
                f"  {EQ_NAMES[eq_type]} ({label}): exact={result['exact_match']:.3f} digit_acc={result['digit_accuracy']:.3f}"
            )

    ppl_after = evaluate_perplexity(hybrid, lang_val, device)
    print(f"  Final perplexity: {ppl_after:.2f}")

    results = {}
    for eq_type in ALL_EQ_TYPES:
        r = evaluate_kinematics(
            hybrid, tokenizer, device, final_eval_examples, eq_type, 2026 + 400 + eq_type
        )
        results[EQ_NAMES[eq_type]] = r
    results["perplexity"] = ppl_after
    results_path = RESULTS_DIR / "final_results_abacus.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {results_path}")
    plot_training_summary(RESULTS_DIR)


if __name__ == "__main__":
    main()

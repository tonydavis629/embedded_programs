"""Audit GSM8K training argument coverage using the compiled input extractors of both families."""
from __future__ import annotations

import argparse
from collections import Counter
from fractions import Fraction
from decimal import Decimal
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch
from transformers import AutoTokenizer
from embedded_programs.gsm8k.arguments import argument_target
from embedded_programs.evaluation.paper_study.data import load_inputs, read_jsonl, write_jsonl, file_digest
from embedded_programs.evaluation.paper_study.supervision import answer_correct
from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver
from embedded_programs.gsm8k.data.numeric_surface import value_to_sci_components
from embedded_programs.gsm8k.program.number_extractor import ArithNumberExtractor
from embedded_programs.gsm8k.data.answer_only import pad_ids
from embedded_programs.gsm8k.program.number_extractor import tokenize_prompt
from embedded_programs.core.lm_family import MODEL_PATHS


def check_reference_programs(prepared, leaves, answers, max_ops):
    """Training-only check against the deployed fixed-point arithmetic and bounds."""
    from embedded_programs.gsm8k.arguments import CONSTANTS, OPERATIONS
    solver = ArithmeticSolver(16 + len(CONSTANTS) + max_ops, max_ops)
    available = [(r, v) for r, v in zip(prepared, leaves) if r["reason"] is None]
    for offset in range(0, len(available), 128):
        chunk = available[offset:offset + 128]
        m = torch.zeros(len(chunk), solver.n_slots, dtype=torch.long)
        e, n = torch.zeros_like(m), torch.zeros(len(chunk), dtype=torch.long)
        programs = torch.zeros(len(chunk), max_ops, 4, dtype=torch.long)
        programs[:, :, 0] = -1
        for i, (row, values) in enumerate(chunk):
            values = [*values, *map(Fraction, CONSTANTS)]
            n[i] = len(values)
            for j, value in enumerate(values):
                m[i, j], e[i, j] = value_to_sci_components(Decimal(value.numerator) / Decimal(value.denominator))
            for j, (op, left, right) in enumerate(row["program"]):
                programs[i, j] = torch.tensor([OPERATIONS.index(op), left, right, len(values) + j])
        pm, pe, status = solver.solve_program(m, e, programs, n)
        for i, (row, _) in enumerate(chunk):
            pred = str(Decimal(int(pm[i])).scaleb(int(pe[i])))
            if int(status[i]):
                row["reason"] = "compiled_execution_invalid"
            elif not answer_correct("gsm8k", pred, answers[row["id"]]):
                row["reason"] = "compiled_numeric_mismatch"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()) | {"config_path": str(args.config.resolve())}
    torch.set_num_threads(cfg["cpu_threads"])
    start = time.monotonic()
    manifest = json.loads(Path(cfg["manifest"]).read_text())
    rows = load_inputs(manifest, "train")
    annotations = {r["id"]: r for r in read_jsonl(manifest["splits"]["train"]["arguments"]["path"])}
    answers = {r["id"]: r["answer"] for r in read_jsonl(manifest["splits"]["train"]["answers"]["path"])}
    leaves = {}
    for family in ("qwen", "gemma"):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATHS[family], local_files_only=True)
        extractor = ArithNumberExtractor(tokenizer, max_operands=16, n_slots=19 + cfg.get("max_ops", 10))
        result = []
        for offset in range(0, len(rows), cfg["batch_size"]):
            chunk = rows[offset:offset + cfg["batch_size"]]
            ids, _ = pad_ids([tokenize_prompt(tokenizer, r["input"]["question"]) for r in chunk], tokenizer.pad_token_id)
            _, mantissa, exponent, n = extractor(ids)
            for i in range(len(chunk)):
                result.append([Fraction(int(mantissa[i, j])) * Fraction(10) ** int(exponent[i, j])
                               for j in range(int(n[i]))])
            if offset % 1024 == 0:
                print(f"{family}: extracted {offset + len(chunk)}/{len(rows)}", flush=True)
        leaves[family] = result
    prepared = []
    for i, row in enumerate(rows):
        if leaves["qwen"][i] != leaves["gemma"][i]:
            result = {"reason": "backbone_operand_disagreement"}
        else:
            result = argument_target(leaves["qwen"][i], annotations[row["id"]]["calculator_steps"],
                                     answers[row["id"]], max_ops=cfg.get("max_ops", 10))
        prepared.append({"id": row["id"], **result})
    check_reference_programs(prepared, leaves["qwen"], answers, cfg.get("max_ops", 10))
    reasons = Counter(row["reason"] or "available" for row in prepared)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    entry = write_jsonl(out / "train.arguments_audit.jsonl", prepared)
    report = {"config": cfg, "n": len(rows), "counts": dict(reasons), "arguments": entry,
              "seconds": time.monotonic() - start, "test_annotations_accessed": False,
              "status": "coverage_audit; final shared training pool not yet frozen"}
    source_root = Path(__file__).resolve().parents[3]
    report["source_hashes"] = {str(p): file_digest(p) for p in [Path(__file__),
        source_root / "embedded_programs/gsm8k/arguments.py",
        source_root / "embedded_programs/gsm8k/program/number_extractor.py"]}
    if cfg.get("freeze_pool"):
        available = [r for r in prepared if r["reason"] is None]
        kept = {r["id"] for r in available}
        selected = [r for r in rows if r["id"] in kept]
        train = {"n": len(selected), "groups": len({r["metadata"]["group"] for r in selected}),
                 "inputs": write_jsonl(out / "train.inputs.jsonl", selected),
                 "answers": write_jsonl(out / "train.answers.jsonl", [{"id": r["id"], "answer": answers[r["id"]]} for r in selected]),
                 "arguments": write_jsonl(out / "train.arguments.jsonl", available),
                 "argument_targets_available": len(available)}
        manifest["splits"]["train"] = train
        manifest["provenance"]["shared_argument_pool"] = {"config": cfg, "counts": dict(reasons),
             "selection": "training reference-expression availability and compiled arithmetic consistency",
             "source_hashes": report["source_hashes"], "evaluation_inputs_changed": False}
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        report.update(status="shared_training_pool_frozen; evaluation entries unchanged", manifest=str(out / "manifest.json"))
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()

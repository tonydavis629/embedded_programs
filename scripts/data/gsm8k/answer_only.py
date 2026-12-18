"""Build answer-only corpora for GSM8K and GSM-Symbolic.

Keeps only ``{question, answer_value}``. The ``<<a+b=c>>`` chain and the worked solution
are dropped here, at the corpus boundary, so no downstream stage can accidentally read
them. GSM-Symbolic is the perturbed-template test set (renamed entities, altered numbers,
distractor clauses) for the same problems' structure.

Usage:
  uv run python scripts/data/gsm8k/answer_only.py --out data
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embedded_programs.config.constants import DATA_EXT_ROOT  # noqa: E402


def final_answer(answer_field: str) -> float | None:
    """The value after ``####``; ``None`` when absent or unparseable."""
    if "####" not in answer_field:
        return None
    try:
        return float(answer_field.split("####")[-1].strip().replace(",", "").rstrip("."))
    except ValueError:
        return None


def dump(rows, path: pathlib.Path) -> None:
    kept = [{"question": q, "answer_value": a} for q, a in rows if a is not None]
    path.write_text("\n".join(json.dumps(r) for r in kept))
    print(f"{path.name}: {len(kept)} records")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DATA_EXT_ROOT))
    args = ap.parse_args()
    from datasets import load_dataset

    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    gsm = load_dataset("openai/gsm8k", "main")
    (out / "gsm8k_train.json").write_text(json.dumps([dict(r) for r in gsm["train"]]))   # full train rows, with rationales
    for split in ("train", "test"):
        dump([(r["question"], final_answer(r["answer"])) for r in gsm[split]],
             out / f"gsm8k_{split}_answer_only.jsonl")

    for cfg in ("main", "p1", "p2"):
        try:
            sym = load_dataset("apple/GSM-Symbolic", cfg)
        except Exception as exc:                       # not all configs are always published
            print(f"GSM-Symbolic/{cfg}: unavailable ({type(exc).__name__}: {exc})")
            continue
        split = "test" if "test" in sym else list(sym.keys())[0]
        dump([(r["question"], final_answer(r["answer"])) for r in sym[split]],
             out / f"gsm_symbolic_{cfg}_answer_only.jsonl")


if __name__ == "__main__":
    main()

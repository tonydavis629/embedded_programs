#!/usr/bin/env python
"""Manufacture certified sibling groups from GSM8K train's calculator chains.

Each GSM8K train row carries its working as ``<<48/2=24>>`` steps. The chain is turned into
a program over the question's numbers (plus the constant bank), the program is re-run on
fresh numbers to write siblings with exact answers, and the group — original plus siblings —
goes through the ordinary sibling certifier, which recovers a program from the answers alone.
The chain program never reaches the output: what is written is what the answers certify,
under the same settings the AQuA corpus was built with (depth 3, bank {1, 2, 100}, digit-only
extractor over 8 text numbers, min 3 siblings, cap 256).

Yield gates (exit 2 and no merged corpus when any fails): programs_rebuilt >= 1200,
groups_certified >= 1000, certified / manufactured >= 0.6, executor_mismatches == 0.

Usage:
  uv run python scripts/data/gsm8k/chain_siblings.py --bank 1,2,100 --siblings 4 --workers 48
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from fractions import Fraction

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver  # noqa: E402
from embedded_programs.gsm8k.program.number_extractor import ArithNumberExtractor  # noqa: E402
from embedded_programs.config.constants import DATA_EXT_ROOT  # noqa: E402
from embedded_programs.gsm8k.data.group_fiber_search import GroupSearchLimits  # noqa: E402
from embedded_programs.gsm8k.data.program_certifier import (  # noqa: E402
    CertificationLimits,
    ProposalBank,
    _verdict_matrix,
    certify_group,
)
from embedded_programs.gsm8k.data.chain_siblings import (  # noqa: E402
    chain_program,
    cohort_rows,
    ordered_leaf_values,
    resample_leaves,
)

MODEL = "models/qwen35_4b"
_CALC = re.compile(r"<<([^>]*)>>")
_W: dict = {}

# measured 2026-08-28 with bank {1,2,100}: 1,494 rebuilt, 1,224 certified. The certified count is
# the one the ladder needs; the rebuilt count only bounds it from above.
GATES = {"programs_rebuilt": 1200, "groups_certified": 1000, "certify_rate": 0.6}


def _init(opts: dict) -> None:
    from transformers import AutoTokenizer
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    _W.update(opts, tok=tok,
              ex=ArithNumberExtractor(tok, max_operands=opts["max_text"],
                                      n_slots=opts["max_text"] + opts["max_ops"]),
              solver=ArithmeticSolver.from_operands(opts["max_text"] + len(opts["bank"]),
                                                    opts["max_ops"]),
              bank_obj=ProposalBank({}, {}),
              limits=CertificationLimits(
                  min_siblings=3, max_programs=opts["cap"], cohort_deadline_s=90,
                  max_search_siblings=6,
                  search_tiers=tuple(GroupSearchLimits(opts["max_ops"], opts["budget"], 512,
                                                       opts["cap"], reuse, 4096, 90)
                                     for reuse in (False, True))))


def build_group(item: tuple[int, dict]) -> dict:
    """One GSM8K row -> ``{"stage": ..., "rows": [...], "audit": ...}``."""
    i, rec = item
    bank = tuple(_W["bank"])
    gold = str(rec["answer"]).split("####")[-1].strip().replace(",", "")
    try:
        target = Fraction(gold)
    except (ValueError, ZeroDivisionError):
        return {"stage": "label_unusable"}
    leaves = ordered_leaf_values(str(rec["question"]), _W["tok"], _W["ex"])
    if not leaves:
        return {"stage": "no_number"}
    prog = chain_program(leaves, " ".join(_CALC.findall(str(rec["answer"]))), target,
                         bank=bank, max_ops=_W["max_ops"])
    if isinstance(prog, str):
        return {"stage": prog}
    sibs = resample_leaves(str(rec["question"]), prog, leaves, random.Random(1000 + i),
                           bank=bank, k=_W["siblings"])
    if len(sibs) < 2:                              # original + 2 = the certifier's minimum
        return {"stage": "too_few_siblings", "rebuilt": True}
    group = f"gsm8k_chain:{i}"
    recs = [{"question": str(rec["question"]), "answer_value": float(target), "options": [],
             "group": group}]
    recs += [{"question": q, "answer_value": float(a), "options": [], "group": group}
             for q, a in sibs]
    rows = cohort_rows(recs, _W["tok"], _W["ex"], bank=bank)
    result = certify_group(rows, _W["solver"], _W["bank_obj"], _W["limits"])
    if not result.rows:
        return {"stage": "not_certified", "rebuilt": True, "manufactured": True,
                "audit": result.audits}
    # the audit the gate reads: every emitted program must run every emitted row to its answer
    programs = result.rows[0]["programs"]
    matrix = _verdict_matrix(_W["solver"], rows, programs)
    mismatches = sum(not v for verdicts in matrix for v in verdicts)
    return {"stage": "certified", "rebuilt": True, "manufactured": True,
            "rows": [{k: v for k, v in r.items() if k != "fiber_key"} for r in result.rows],
            "n_programs": len(programs), "n_classes": result.rows[0]["n_classes"],
            "mismatches": mismatches, "audit": result.audits}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bank", default="1,2,100")
    ap.add_argument("--siblings", type=int, default=4)
    ap.add_argument("--workers", type=int, default=48)
    ap.add_argument("--max-text", type=int, default=8)
    ap.add_argument("--max-ops", type=int, default=3)
    ap.add_argument("--budget", type=int, default=500_000)
    ap.add_argument("--cap", type=int, default=256)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--aqua", default=f"{DATA_EXT_ROOT}/aqua_certified_programs.jsonl")
    ap.add_argument("--out", default=f"{DATA_EXT_ROOT}/gsm8k_chain_certified_programs.jsonl")
    ap.add_argument("--merged", default=f"{DATA_EXT_ROOT}/aqua_plus_chain_certified_programs.jsonl")
    args = ap.parse_args()
    opts = {"bank": [int(x) for x in args.bank.split(",")], "siblings": args.siblings,
            "max_text": args.max_text, "max_ops": args.max_ops, "budget": args.budget,
            "cap": args.cap}
    src = json.loads(pathlib.Path(f"{DATA_EXT_ROOT}/gsm8k_train.json").read_text())
    items = list(enumerate(src))[: args.limit or None]

    stages, rows, audits = collections.Counter(), [], []
    sizes, classes, mismatches = collections.Counter(), collections.Counter(), 0
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(opts,)) as pool:
        for n, r in enumerate(pool.map(build_group, items, chunksize=4), 1):
            stages[r["stage"]] += 1
            stages["programs_rebuilt"] += bool(r.get("rebuilt"))
            stages["groups_manufactured"] += bool(r.get("manufactured"))
            if r.get("audit"):
                audits.extend(r["audit"])
            if r["stage"] == "certified":
                rows.extend(r["rows"])
                sizes[min(r["n_programs"], 8)] += 1
                classes[r["n_classes"]] += 1
                mismatches += r["mismatches"]
            if n % 500 == 0:
                print(f"  {n}/{len(items)} certified {stages['certified']}", flush=True)

    manufactured = max(stages["groups_manufactured"], 1)
    stats = {
        "source": "gsm8k_train.json calculator chains", "settings": opts | {"model": MODEL},
        "rows_considered": len(items), "programs_rebuilt": stages["programs_rebuilt"],
        "groups_manufactured": stages["groups_manufactured"],
        "groups_certified": stages["certified"], "rows_emitted": len(rows),
        "certify_rate": stages["certified"] / manufactured,
        "executor_mismatches": mismatches,
        "stages": dict(stages), "certified_set_sizes": dict(sorted(sizes.items())),
        "function_classes": dict(sorted(classes.items())),
    }
    gates = {k: stats[k] >= v for k, v in GATES.items()} | {"executor_mismatches": mismatches == 0}
    stats["gates"] = gates
    stats["publication_gate_passed"] = all(gates.values())

    out = pathlib.Path(args.out)
    out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    pathlib.Path(f"{out}.stats.json").write_text(json.dumps(stats, indent=1))
    pathlib.Path(f"{out}.audit.jsonl").write_text("".join(json.dumps(a) + "\n" for a in audits))
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    cfg = ROOT / "scripts/data/configs" / f"{stamp}_gsm8k_chain_siblings_v1.json"
    cfg.write_text(json.dumps({"script": "scripts/data/gsm8k/chain_siblings.py",
                               "settings": stats["settings"], "gates": GATES,
                               "out": str(out), "merged": args.merged,
                               "aqua": args.aqua}, indent=1))
    print(json.dumps({k: v for k, v in stats.items() if k != "stages"}, indent=1))
    if not stats["publication_gate_passed"]:
        print("yield gate FAILED; merged corpus withheld", flush=True)
        return 2
    merged = pathlib.Path(args.merged)
    merged.write_text(pathlib.Path(args.aqua).read_text() + out.read_text())
    print(f"wrote {out} and {merged}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Prepare matched raw/shared targets from GSM8K TRAIN-derived sibling evidence.

The cached siblings were manufactured using training calculator chains: this is extra
training supervision, not an answer-only dataset claim. No test file is opened here.
Both arms share a candidate proposal universe; only answer conditioning differs.
"""
from __future__ import annotations

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from embedded_programs.gsm8k.data.answer_only import load_records, split_by_template

_W = {}


def training_groups(source, siblings, train_questions):
    """Retain a whole sibling group only when its official source belongs to train."""
    groups = collections.defaultdict(list)
    for row in siblings:
        index = int(row["group"].split(":")[-1])
        if source[index]["question"] in train_questions:
            groups[row["group"]].append(row)
    return dict(groups)


def _init(config):
    import torch
    from transformers import AutoTokenizer
    from embedded_programs.gsm8k.program.number_extractor import ArithNumberExtractor
    from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver
    torch.set_num_threads(1)
    tok = AutoTokenizer.from_pretrained(config["model"], local_files_only=True)
    tok.pad_token = tok.pad_token or tok.eos_token
    _W.update(config, tok=tok,
              extractor=ArithNumberExtractor(tok, max_operands=16, n_slots=29),
              solver=ArithmeticSolver.from_operands(19, 10))


def condition_group(members):
    """Verify a shared universe on every sibling, then form raw and joint targets."""
    from embedded_programs.gsm8k.data.chain_siblings import cohort_rows
    from embedded_programs.gsm8k.data.fiber_search import search_fiber, leaf_fractions
    from embedded_programs.gsm8k.data.program_certifier import _verdict_matrix

    rows = cohort_rows(members, _W["tok"], _W["extractor"], bank=(1, 2, 100))
    if len(rows) != len(members) or any(r.num_text != m["num_text"] for r, m in zip(rows, members)):
        return {"rejected": "extractor_mismatch"}
    # Repeated source values or a text value equal to a fixed constant make value-based
    # chain binding ambiguous. Certification cannot validate that original semantic choice.
    original = rows[0]
    vals = leaf_fractions(original.mantissas, original.exponents)
    text = vals[:original.num_text]
    if len(set(text)) != len(text) or set(text) & {Fraction(1), Fraction(2), Fraction(100)}:
        return {"rejected": "ambiguous_source_binding"}
    candidates = {}
    for p in members[0]["programs"]:
        candidates.setdefault(tuple(map(tuple, p)), p)
    budget_hits = 0
    for row in rows:
        vals = leaf_fractions(row.mantissas, row.exponents)
        target = Fraction(row.target_mantissa) * Fraction(10) ** row.target_exponent
        for depth in (1, 2, 3):
            found = search_fiber(vals, target, max_depth=depth,
                                 budget=_W["search_budget"], cap=_W["cap"])
            budget_hits += found.budget_hit
            for p in found.programs:
                candidates.setdefault(tuple(map(tuple, p)), p)
    candidates = list(candidates.values())
    verdicts = _verdict_matrix(_W["solver"], rows, candidates)
    shared = [p for i, p in enumerate(candidates)
              if all(row[i] for row in verdicts)][: _W["cap"]]
    if not shared:
        return {"rejected": "no_shared_program"}
    raw, certified = [], []
    for j, member in enumerate(members):
        # Shared seeds come first in this common proposal ordering, so every raw
        # target contains the certified target even when the cache cap binds.
        own = shared + [p for p, ok in zip(candidates, verdicts[j]) if ok and p not in shared]
        own = own[: _W["cap"]]
        clean = {k: member[k] for k in ("question", "answer_value", "group")}
        raw.append(clean | {"programs": own})
        certified.append(clean | {"programs": shared})
    return {"raw": raw, "certified": certified, "budget_hits": budget_hits,
            "shared_width": len(shared), "raw_widths": [len(r["programs"]) for r in raw]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    source = load_records(config["source"])
    official = load_records(config["answer_only"])
    train, dev = split_by_template(official, eval_frac=config["dev_fraction"],
                                    seed=config["split_seed"])
    groups = training_groups(source, load_records(config["siblings"]),
                             {r["question"] for r in train})
    raw, certified, stats = [], [], collections.Counter()
    with ProcessPoolExecutor(config["workers"], initializer=_init, initargs=(config,)) as pool:
        for i, result in enumerate(pool.map(condition_group, groups.values()), 1):
            if "rejected" in result:
                stats[result["rejected"]] += 1
            else:
                raw.extend(result["raw"])
                certified.extend(result["certified"])
                stats["groups_certified"] += 1
                stats["raw_programs"] += sum(result["raw_widths"])
                stats["shared_programs"] += result["shared_width"] * len(result["raw"])
                stats["search_budget_hits"] += result["budget_hits"]
            if i % 100 == 0:
                print(f"prepared {i}/{len(groups)} groups; {dict(stats)}", flush=True)
    # Original rows in accepted groups already occur once in each matched corpus.
    represented = {r["question"] for r in certified}
    remainder = [{k: r[k] for k in ("question", "answer_value")} | {"programs": []}
                 for r in train if r["question"] not in represented]
    stats.update(train_originals=len(train), dev_originals=len(dev),
                 augmented_rows=len(certified), answer_only_rows=len(remainder))
    out = Path(config["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    for name, records in (("raw_train", raw + remainder),
                          ("certified_train", certified + remainder), ("dev", dev)):
        (out / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    (out / "manifest.json").write_text(json.dumps({"config": config, "stats": dict(stats)}, indent=2))
    print(json.dumps(dict(stats), indent=2), flush=True)


if __name__ == "__main__":
    main()

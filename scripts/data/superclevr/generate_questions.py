#!/usr/bin/env python
"""Generate the part-level and deep-chain Super-CLEVR questions (see ``clevr.superclevr_gen``).

Per split, per image, a fixed number of questions per family, with answers balanced per family
by greedy rejection: yes/no families stay near 50/50, count families follow ``count_targets``.
Writes model-visible rows (``questions_{split}_{tag}.json``), gold programs and per-question
metadata (queried part, its mask area, hops) in separate files that only analysis and the
reference arms read.

    uv run python scripts/data/superclevr/generate_questions.py configs/<dataset>/<ts>_superclevr_parts_questions.yaml
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embedded_programs.superclevr.program.program_inventory import inventory_from_cache  # noqa: E402
from embedded_programs.superclevr.data.dataset import answer_index, load_scenes  # noqa: E402
from embedded_programs.superclevr.data.generator import FAMILIES, generate  # noqa: E402
from embedded_programs.config.cli import load_cli_config  # noqa: E402

FAMILY_ID = {name: 100 + i for i, name in enumerate(sorted(FAMILIES))}


class Balancer:
    """Accept an answer only while its class is not ahead of its target share."""

    def __init__(self, targets: dict[str, float] | None, slack: int = 3):
        self.targets, self.slack, self.seen = targets, slack, Counter()

    def key(self, answer: str) -> str:
        if self.targets is None:
            return answer
        return answer if answer in self.targets else "rest"

    def accept(self, answer: str) -> bool:
        key = self.key(answer)
        total = sum(self.seen.values()) + 1
        if self.targets is None:
            share = 1 / 2 if answer in ("yes", "no") else None
        else:
            share = self.targets.get(key, self.targets.get("rest", 0.0))
        ok = share is None or self.seen[key] < share * total + self.slack
        if ok:
            self.seen[key] += 1
        return ok


def main() -> None:
    cfg = load_cli_config(description=__doc__)
    scenes = load_scenes()
    out = Path(cfg.output_dir)
    rng = random.Random(cfg.seed)
    count_targets = {str(k): v for k, v in cfg.count_targets.items()}
    n_min, n_max = cfg.get("objects", [0, 99])         # scene-size filter (the object-count shift)
    max_count = cfg.get("max_count")                    # count answers above this are rejected
    for split, (lo, hi) in cfg.splits.items():
        rows, programs, meta = [], {}, {}
        balancers = {f: Balancer(count_targets if f.endswith("count") else None) for f in FAMILIES}
        stats = defaultdict(Counter)
        next_id = cfg.id_base[split]
        for image in range(lo, hi):
            scene = scenes[image]
            if not n_min <= len(scene["objects"]) <= n_max:
                continue
            for family, n in cfg.per_image.items():
                made = 0
                for _ in range(n * cfg.tries):
                    if made == n:
                        break
                    row = generate(scene, family, rng)
                    if row is None or (max_count is not None and family.endswith("count") and int(row["answer"]) > max_count) \
                            or not balancers[family].accept(row["answer"]):
                        continue
                    made += 1
                    qid = next_id
                    next_id += 1
                    rows.append({"question_index": qid, "image_index": image, "question": row["question"],
                                 "answer": row["answer"], "answer_index": answer_index(row["answer"]),
                                 "template": family, "question_family_index": FAMILY_ID[family]})
                    programs[qid] = row["program"]
                    meta[qid] = row["meta"]
                    stats[family][row["answer"]] += 1
            if (image - lo + 1) % 2000 == 0:
                print(f"{split}: {image - lo + 1}/{hi - lo} images, {len(rows)} questions", flush=True)
        (out / f"questions_{split}_{cfg.tag}.json").write_text(json.dumps(rows))
        (out / f"gold_programs_{split}_{cfg.tag}.json").write_text(json.dumps(programs))
        (out / f"meta_{split}_{cfg.tag}.json").write_text(json.dumps(meta))
        print(f"{split}: {len(rows)} questions", {f: dict(c.most_common(6)) for f, c in stats.items()}, flush=True)
    (out / f"generate_config_{cfg.tag}.json").write_text(json.dumps(cfg.to_dict(), indent=1))
    inventory = inventory_from_cache(out)          # skeletons of every train program file; val/test covered
    print(f"inventory: {len(inventory.skeletons)} skeletons", flush=True)


if __name__ == "__main__":
    main()

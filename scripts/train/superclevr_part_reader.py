#!/usr/bin/env python
"""Train the part read head answer-only through the exact executor.

Objects come from the zero-shot listings (no scene supervision), programs from the gold programs
of the generated questions (the program side is supervised, as declared), and the only trained
module is :class:`PartReadHead`, which sees no part label: its loss is ``-log P(gold and legal)``
on the executor's answer law. Evaluation reports the three readouts (marginal, committed,
mean-field) with calibration, by family and by the queried part's mask area (analysis metadata).

    OMP_NUM_THREADS=4 uv run python -u scripts/train/superclevr_part_reader.py configs/<dataset>/<ts>_superclevr_part_reader.yaml
"""
from __future__ import annotations

import json
import random
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embedded_programs.superclevr.program.part_belief import default_part_space  # noqa: E402
from embedded_programs.superclevr.program.program_inventory import load_inventory  # noqa: E402
from embedded_programs.superclevr.program.programs import parse  # noqa: E402
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE  # noqa: E402
from embedded_programs.superclevr.data.dataset import CACHE_ROOT, load_questions  # noqa: E402
from embedded_programs.config.cli import load_cli_config  # noqa: E402
from embedded_programs.superclevr.evaluation import accuracy_block, paired, predictions, summarize  # noqa: E402
from embedded_programs.superclevr.reader.listing_belief import load_listings  # noqa: E402
from embedded_programs.superclevr.reader.objectives import exact_nll  # noqa: E402
from embedded_programs.superclevr.reader.part_head import PartReadHead  # noqa: E402
from embedded_programs.superclevr.reader.part_reader import PartReader, part_entropy  # noqa: E402
from embedded_programs.superclevr.reader.training import cosine_schedule  # noqa: E402

READOUTS = ("marginal", "committed", "mean_field")
AREA_BUCKETS = ((0, 400), (400, 2000), (2000, 10 ** 9))


def load_split(split: str, tag, inventory, suffix: str = ""):
    """Rows with listings and cached crop tokens, their encoded gold programs, and metadata.
    ``tag`` may be a list: the question sets are concatenated (missing files are skipped).
    ``suffix`` names an analysis variant of the listing and token caches (``_ref``)."""
    rows, programs, meta = [], {}, {}
    for t in ([tag] if isinstance(tag, str) else tag):
        name = split if t == "" else f"{split}_{t}"          # "" = the original object-level questions
        if not (CACHE_ROOT / f"questions_{name}.json").exists():
            continue
        rows += load_questions(name)
        programs |= {int(k): v for k, v in json.loads((CACHE_ROOT / f"gold_programs_{name}.json").read_text()).items()}
        if (CACHE_ROOT / f"meta_{name}.json").exists():
            meta |= {int(k): v for k, v in json.loads((CACHE_ROOT / f"meta_{name}.json").read_text()).items()}
    listings = load_listings(split, suffix=suffix)
    cache = torch.load(CACHE_ROOT / f"object_tokens_{split}{suffix}.pt")
    rows = [r for r in rows if r["image_index"] in listings and r["image_index"] in cache["index"]]
    encoded = {r["question_index"]: inventory.encode(parse(programs[r["question_index"]])) for r in rows}
    return rows, encoded, meta, listings, cache


def batch_tensors(chunk, encoded, device):
    images = sorted({r["image_index"] for r in chunk})
    rows = torch.tensor([images.index(r["image_index"]) for r in chunk], device=device)
    skel = torch.tensor([encoded[r["question_index"]][0] for r in chunk])
    slots = torch.tensor([encoded[r["question_index"]][1] for r in chunk])
    gold = torch.tensor([r["answer_index"] for r in chunk], device=device)
    return images, rows, skel, slots, gold


class ProgramSource:
    """Programs for a batch: the gold program (one candidate, weight 1) or a program head's top-k
    joint assignments plus skeleton coverage (weights = probabilities). The head is loaded from
    ``cfg.program_head`` or given directly (``head``, ``lm``, ``tokenizer``: a head being trained)."""

    def __init__(self, cfg, inventory, device, *, head=None, lm=None, tokenizer=None):
        self.inventory, self.device, self.head, self.lm, self.tokenizer = inventory, device, head, lm, tokenizer
        if head is None and cfg.get("program_head"):
            from embedded_programs.superclevr.reader.heads import load_program_head
            from embedded_programs.superclevr.reader.vlm import load_vlm
            self.head, head_cfg = load_program_head(Path(cfg.program_head), inventory, device)
            self.lm, processor = load_vlm(head_cfg["model_path"], read_layer=head_cfg["read_layer"], device=device)
            self.lm.eval()
            self.tokenizer = processor.tokenizer
        if self.head is not None:
            self.k, self.cover, self.cover_min = cfg.top_k_programs, cfg.cover, cfg.cover_min

    @torch.no_grad()
    def candidates(self, chunk, encoded):
        """``(skel_ids [B, M], slot_ids [B, M, S], weight [B, M])``; unused candidates weigh 0."""
        if self.head is None:
            skel = torch.tensor([encoded[r["question_index"]][0] for r in chunk])[:, None]
            slots = torch.tensor([encoded[r["question_index"]][1] for r in chunk])[:, None]
            return skel, slots, torch.ones(len(chunk), 1, device=self.device)
        from embedded_programs.superclevr.reader.reader import ProgramBelief, program_candidates
        sys.path.insert(0, str(ROOT / "scripts/train/superclevr"))
        from train_program_head import question_states
        hidden, mask = question_states(self.lm, self.tokenizer, [r["question"] for r in chunk], self.device)
        skel_logits, slot_logits = self.head(hidden, mask)
        belief = ProgramBelief(skel_logits.log_softmax(-1), slot_logits.log_softmax(-1))
        skel, slots, logp, valid = program_candidates(belief, self.inventory.used, self.k, self.cover, self.cover_min)
        return skel.cpu(), slots.cpu(), logp.exp() * valid


def mixture(reader, scene, source, chunk, encoded, row_index, inventory):
    """Answer laws mixed over the program candidates (exact, committed, mean-field) + captured mass."""
    skel, slots, weight = source.candidates(chunk, encoded)
    B, M = weight.shape
    b, m = (weight > 0).nonzero(as_tuple=True)
    rows = row_index[b]
    out = reader.readouts(scene, skel[b.cpu(), m.cpu()], slots[b.cpu(), m.cpu()], inventory.skeletons, rows)
    w = weight[b, m]
    mixed = {}
    for name in ("marginal", "committed", "mean_field"):
        mixed[name] = torch.zeros(B, out[name].shape[1], device=w.device).index_add(0, b, w[:, None] * out[name])
    for name in ("invalid", "committed_invalid", "mean_field_invalid"):
        mixed[name] = torch.zeros(B, device=w.device).index_add(0, b, w * out[name])
    mixed["captured"] = weight.sum(1)
    return mixed


@torch.no_grad()
def evaluate(reader, rows, encoded, meta, listings, cache, inventory, *, batch, device, source=None) -> tuple[dict, dict]:
    reader.eval()
    keep = defaultdict(list)
    for s in range(0, len(rows), batch):
        chunk = rows[s:s + batch]
        images, row_index, skel, slots, _ = batch_tensors(chunk, encoded, device)
        scene = reader.scene(images, listings, cache, device)
        if source is None or source.head is None:
            out = reader.readouts(scene, skel, slots, inventory.skeletons, row_index)
            out["captured"] = torch.ones(len(chunk), device=device)
        else:
            out = mixture(reader, scene, source, chunk, encoded, row_index, inventory)
        out["part_entropy"] = part_entropy(scene)[row_index]
        for name, value in out.items():
            keep[name].append(value.float().cpu())
    tensors = {name: torch.cat(v) for name, v in keep.items()}
    for name in READOUTS:
        assert not torch.isnan(tensors[name]).any(), f"NaN in the {name} law"
    tensors["question_index"] = [r["question_index"] for r in rows]
    summary = {"invalid_mean": float(tensors["invalid"].mean()), "captured_mean": float(tensors["captured"].mean()),
               "committed_invalid_rate": float((tensors["committed"].sum(-1) == 0).float().mean())}
    preds = {}
    for name in READOUTS:
        pred, conf = predictions(tensors[name])
        if name == "committed":
            legal = tensors["marginal"].sum(-1).clamp_min(1e-30)
            conf = torch.where(pred >= 0, tensors["marginal"].gather(1, pred.clamp_min(0)[:, None]).squeeze(1) / legal, 0.0)
        preds[name] = pred
        tensors[f"{name}_pred"], tensors[f"{name}_conf"] = pred, conf
        summary[name] = summarize(rows, pred, conf, slices={"part_entropy": tensors["part_entropy"]})
        # part queries by the queried part's mask area: the visibility knob (analysis metadata)
        gold = torch.tensor([r["answer_index"] for r in rows])
        buckets = {}
        for lo, hi in AREA_BUCKETS:
            idx = [i for i, r in enumerate(rows) if r["template"] == "part_query"
                   and lo <= (meta[r["question_index"]].get("part_area") or 0) < hi]
            if idx:
                buckets[f"{lo}-{hi}px"] = accuracy_block((pred[idx] == gold[idx]).tolist(), conf[idx].tolist())
        summary[name]["by_part_area"] = buckets
    summary["marginal_vs_committed"] = paired(rows, preds["marginal"], preds["committed"])
    summary["marginal_vs_mean_field"] = paired(rows, preds["marginal"], preds["mean_field"])
    reader.train()
    return summary, tensors


def line(summary: dict) -> str:
    acc = " ".join(f"{name[:4]} {summary[name]['overall']['acc']:.4f}" for name in READOUTS)
    seam = summary["marginal_vs_committed"]
    areas = " ".join(f"{k.split('-')[0]}:{v['acc']:.2f}" for k, v in summary["marginal"]["by_part_area"].items())
    return (f"{acc} | disagree {seam['disagree_frac']:.3f} ({seam['a_wins']}:{seam['b_wins']}) | "
            f"ECE marg {summary['marginal']['overall']['ece']:.3f} comm {summary['committed']['overall']['ece']:.3f} | "
            f"invalid {summary['invalid_mean']:.3f} | part_query by area {areas}")


def main() -> None:
    cfg = load_cli_config(description=__doc__)
    torch.manual_seed(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = cfg.device
    out = Path(cfg.output_root) / f"{datetime.now():%Y%m%d_%H%M%S}_{cfg.name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=1))
    inventory = load_inventory()
    part_space = default_part_space(DEFAULT_SPACE)
    train = load_split(cfg.get("train_split", "train"), cfg.tag, inventory)
    val = load_split(cfg.get("val_split", "val"), cfg.tag, inventory)
    rng = random.Random(cfg.seed)
    train_rows = train[0] if not cfg.max_train_rows else rng.sample(train[0], min(cfg.max_train_rows, len(train[0])))
    val_rows = val[0] if not cfg.val_limit else rng.sample(val[0], min(cfg.val_limit, len(val[0])))
    majority = Counter(r["answer_index"] for r in train_rows).most_common(1)[0][0]
    print(f"{cfg.name}: train {len(train_rows)} val {len(val_rows)} | majority-answer val acc "
          f"{sum(r['answer_index'] == majority for r in val_rows) / len(val_rows):.3f}", flush=True)
    head = PartReadHead(part_space, dim=cfg.dim, n_layers=cfg.n_layers,
                        position_bias=bool(cfg.get("position_bias", False)),
                        inherited_bias=float(cfg.get("inherited_bias", 2.0)),
                        factorized=bool(cfg.get("factorized", False))).to(device)
    if cfg.get("init_part_head"):                   # warm start from an earlier answer-only run
        head.load_state_dict(torch.load(Path(cfg.init_part_head) / "part_head.pt", map_location=device))
    reader = PartReader(head, part_space)
    optimizer = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = (len(train_rows) + cfg.batch_size - 1) // cfg.batch_size
    total = cfg.epochs * steps_per_epoch
    schedule = cosine_schedule(optimizer, total, cfg.warmup_fraction)
    history, best, step, t0, logs = [], (-1.0, None), 0, time.time(), []
    # family_weights (question metadata, never a label) reweights which questions are drawn:
    # part queries carry one part read each, the other families spread credit over many parts
    weights = cfg.get("family_weights") or {}
    draw = torch.tensor([float(weights.get(r["template"], 1.0)) for r in train_rows])
    for epoch in range(cfg.epochs):
        gen = torch.Generator().manual_seed(cfg.seed + epoch)
        order = torch.multinomial(draw, len(train_rows), replacement=True, generator=gen).tolist() if weights \
            else torch.randperm(len(train_rows), generator=gen).tolist()
        for s in range(0, len(order), cfg.batch_size):
            chunk = [train_rows[i] for i in order[s:s + cfg.batch_size]]
            images, row_index, skel, slots, gold = batch_tensors(chunk, train[1], device)
            scene = reader.scene(images, train[3], train[4], device)
            law = reader.laws(scene, skel, slots, inventory.skeletons, row_index)
            loss = exact_nll(law.mass, gold, cfg.get("nll_floor", 0.0))
            if cfg.legal_conditioned:
                loss = loss + cfg.legal_conditioned * law.mass.sum(-1).clamp_min(1e-30).log().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            step += 1
            logs.append({"nll": loss.item(), "invalid": law.invalid.mean().item(),
                         "part_entropy": part_entropy(scene).mean().item()})
            if step % cfg.log_every == 0:
                recent = logs[-cfg.log_every:]
                mean = {k: sum(x[k] for x in recent) / len(recent) for k in recent[0]}
                print(f"step {step}/{total} " + " ".join(f"{k} {v:.4f}" for k, v in mean.items())
                      + f" | {(time.time() - t0) / step:.2f}s/step", flush=True)
            if step % cfg.eval_every == 0 or step == total:
                summary, _ = evaluate(reader, val_rows, *val[1:], inventory, batch=cfg.eval_batch, device=device)
                history.append({"step": step, "val": summary})
                print(f"EVAL step {step} | {line(summary)}", flush=True)
                (out / "history.json").write_text(json.dumps(history, indent=1))
                acc = summary["marginal"]["overall"]["acc"]
                if acc > best[0]:
                    best = (acc, step)
                    torch.save(head.state_dict(), out / "part_head.pt")
    if best[1] is None:                             # epochs 0: evaluate the warm-start head as is
        torch.save(head.state_dict(), out / "part_head.pt")
    head.load_state_dict(torch.load(out / "part_head.pt"))
    result = {"best_step": best[1], "best_val_marginal": best[0]}
    sources = {"gold_programs": ProgramSource({}, inventory, device)}       # analysis: program oracle
    if cfg.get("program_head"):
        sources["program_head"] = ProgramSource(cfg, inventory, device)    # headline: supervised parser
    # test_tag: question sets evaluated on the test images (default: the training tag); a list gives one
    # eval per tag, e.g. the in-distribution control and the shifted set
    test_tags = cfg.get("test_tag", cfg.tag) if cfg.get("test") else []
    # cache_suffix: {split: suffix} selects analysis variants of the caches, e.g. {test: _ref}
    suffix = (cfg.get("cache_suffix") or {}).get("test", "")
    evals = [("val", val)] + [(f"test_{t}", load_split("test", t, inventory, suffix)) for t in
                              ([test_tags] if isinstance(test_tags, str) else test_tags)]
    for split, data in evals:
        rows = val_rows if split == "val" else data[0]
        if not rows:                                 # a tag with no test questions (e.g. an extra training set)
            continue
        for name, source in sources.items():
            summary, tensors = evaluate(reader, rows, *data[1:], inventory, batch=cfg.eval_batch, device=device,
                                        source=source)
            result[f"{split}/{name}"] = summary
            torch.save(tensors, out / f"{split}_{name}_predictions.pt")
            print(f"FINAL {split} {name} | captured {summary['captured_mean']:.3f} | {line(summary)}", flush=True)
    (out / "summary.json").write_text(json.dumps(result, indent=1))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()

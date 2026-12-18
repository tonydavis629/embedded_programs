"""Answer-only real word problems: ``{question, answer_value}`` -> prompt tensors + gold ``(m, e)``.

The point of this loader is what it *refuses* to read. GSM8K ships its reasoning chain as
``<<a+b=c>>`` annotations and GSM-Symbolic inherits them; nothing here touches them. A
record contributes exactly one label — the final value — and the program (which numbers
are operands, in what order, under which operations, and every intermediate result) stays
latent, recovered only by the answer gradient through the compiled executor.

Two rules keep that honest:

* the prompt ends at ``Answer:`` (:func:`...number_extractor.tokenize_prompt`), so the result is
  never in the LLM's context;
* every number in the question competes as a leaf, and the leaves are found by the
  compiled :class:`ArithNumberExtractor` running on ``input_ids`` — the same tensor
  component the deployed graph uses, so no Python parsing decides what an operand is.

Eligibility is likewise program-free: a record is kept when its answer is representable
and the extractor finds between ``min_operands`` and the leaf budget numbers in the
question. Nothing about the gold chain enters that filter.
"""
from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import Dataset

from embedded_programs.gsm8k.program.number_extractor import ArithNumberExtractor
from embedded_programs.gsm8k.program.op_head import OP_NOOP
from embedded_programs.gsm8k.data.fiber_search import row_fiber_key
from embedded_programs.gsm8k.data.numeric_surface import value_to_sci_components
from embedded_programs.core.corpus import digit_twin, template_key
from embedded_programs.gsm8k.program.number_extractor import tokenize_prompt


def load_records(path: str | Path) -> list[dict[str, Any]]:
    """Read a corpus file: JSON list or JSONL of ``{question, answer_value}``."""
    text = Path(path).read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def pad_ids(id_lists: list[list[int]], pad_id: int, *, side: str = "right"):
    """Pad token-id lists -> ``(input_ids, attention_mask)``.

    ``side="left"`` is what batched ``generate`` needs: a row that continues from a pad
    column writes noise.
    """
    width = max(max(len(row) for row in id_lists), 1)
    ids = torch.full((len(id_lists), width), pad_id, dtype=torch.long)
    attn = torch.zeros(len(id_lists), width, dtype=torch.long)
    for i, row in enumerate(id_lists):
        sl = slice(0, len(row)) if side == "right" else slice(width - len(row), width)
        if row:
            ids[i, sl] = torch.tensor(row, dtype=torch.long)
            attn[i, sl] = 1
    return ids, attn


# ---- templates -------------------------------------------------------------------
# GSM-Symbolic instantiates one problem many times, changing only names and numbers, so a
# template (:func:`...data.corpus.template_key`) is the unit for two jobs: grouping siblings
# so one program has to explain all of them, and splitting train from eval (its templates
# are derived from GSM8K's test set, so a random row split would leak).

def _token_set(question: str) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"[a-z]+", question.lower()) if len(w) > 2)


def split_by_template(records: list[dict[str, Any]], *, eval_frac: float = 0.2,
                      seed: int = 0, jaccard_max: float = 0.8):
    """Template-disjoint split, with near-duplicates pulled out of the eval side.

    :func:`template_key` over-splits relative to the corpus's true templates (wording
    varies beyond names and numbers), so a key-level split alone can still put two views
    of one problem on opposite sides. Any eval record whose word set overlaps a train
    record above ``jaccard_max`` is therefore dropped — an explicit, checkable separation
    rather than a trusted key.
    """
    if eval_frac <= 0:                    # corpus already ships its held-out files
        return list(records), []
    by_key: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_key.setdefault(template_key(str(r["question"])), []).append(r)
    keys = sorted(by_key)
    random.Random(seed).shuffle(keys)
    n_eval = max(1, int(round(eval_frac * len(keys))))
    eval_keys, train_keys = set(keys[:n_eval]), keys[n_eval:]

    train = [r for k in train_keys for r in by_key[k]]
    index: dict[str, list[int]] = {}
    train_sets = [_token_set(str(r["question"])) for r in train]
    for i, ts in enumerate(train_sets):
        for w in ts:
            index.setdefault(w, []).append(i)

    kept = []
    for k in sorted(eval_keys):       # set iteration order varies per process; keep row order fixed
        for r in by_key[k]:
            ts = _token_set(str(r["question"]))
            cands = {i for w in ts for i in index.get(w, ())}
            if all(len(ts & train_sets[i]) / max(len(ts | train_sets[i]), 1) < jaccard_max
                   for i in cands):
                kept.append(r)
    return train, kept


class AnswerOnlyWPDataset(Dataset):
    """Tokenized prompts and answers, with optional answer-derived training fibers."""

    def __init__(self, records: list[dict[str, Any]], tokenizer, *, max_operands: int,
                 n_slots: int, max_len: int = 512, min_operands: int = 2,
                 limit: int | None = None, twin_seed: int = 20260810,
                 extractor=None, group_key=None, fiber_cache: str | Path | None = None,
                 fiber_v_cap: int = 16, max_ops: int = 10,
                 expose_leaf_values: bool = False, inline_programs: bool = False,
                 n_constants: int = 0, n_virtual: int = 0) -> None:
        """``extractor`` overrides the leaf finder (e.g. the composite digit+word one) so
        eligibility, curriculum, and grouping count the same leaves the head will see.

        ``group_key`` overrides how siblings are identified (e.g.
        :func:`...corpus.frame_key_builder`, which survives a varying entity noun). It
        affects batching and the consistency constraint only — the train/eval split is
        made before this, by :func:`split_by_template`, and is unchanged.

        ``inline_programs`` reads certified programs off the record's own ``programs``
        field instead of a content-addressed cache. The contrast-family corpus ships them
        that way, in the slot layout of the contract file: text leaves, then the residual
        constant bank, then post-order scratch. :func:`_remap_corpus_program` moves them
        into this head's layout; see it for why that remap is not optional."""
        self.pad_id = tokenizer.pad_token_id or 0
        if extractor is None:
            extractor = ArithNumberExtractor(tokenizer, max_operands=max_operands, n_slots=n_slots)
        group_key = group_key or template_key
        fibers = None
        if fiber_cache:
            fibers = {}
            with Path(fiber_cache).open(encoding="utf-8") as fh:
                for line in fh:
                    row = json.loads(line)
                    fibers[row["key"]] = (int(row["num_operands"]), row["programs"])
        rng = random.Random(twin_seed)
        self.samples: list[dict[str, Any]] = []
        self.n_rejected = {"answer": 0, "length": 0, "operands": 0, "twin": 0}
        for rec in records:
            me = value_to_sci_components(rec.get("answer_value"))
            if me is None:
                self.n_rejected["answer"] += 1
                continue
            ids = tokenize_prompt(tokenizer, str(rec["question"]))
            if len(ids) > max_len:
                self.n_rejected["length"] += 1
                continue
            _, leaf_m, leaf_e, n_found = extractor(torch.tensor([ids]))
            n_ops = int(n_found[0])
            if not (min_operands <= n_ops <= max_operands):
                self.n_rejected["operands"] += 1
                continue
            # The twin is the same question with every number replaced. It carries no label
            # and is kept only when it reads the same number of operands, so a pointer slot
            # means the same quantity in both copies.
            twin = tokenize_prompt(tokenizer, digit_twin(str(rec["question"]), rng))
            if len(twin) > max_len or int(extractor(torch.tensor([twin]))[3][0]) != n_ops:
                self.n_rejected["twin"] += 1
                twin = None
            # A corpus that ships its own sibling groups names them; otherwise the group is
            # inferred from the wording.
            sample = {"input_ids": ids, "twin_ids": twin,
                      "gold_m": me[0], "gold_e": me[1],
                      "num_operands": n_ops, "question": rec["question"],
                      "template": rec.get("group") or group_key(str(rec["question"]))}
            leaves = {"leaf_m": leaf_m[0, :n_ops].tolist(),
                      "leaf_e": leaf_e[0, :n_ops].tolist()}
            if inline_programs:
                progs = [_remap_corpus_program(prog, n_ops, n_constants, n_virtual, n_slots)
                         for prog in rec.get("programs") or ()]
                sample.update(_pack_programs([p for p in progs if p], fiber_v_cap, max_ops,
                                             n_ops, n_slots))
            elif fibers is not None:
                sample.update(_fiber_targets(sample | leaves, fibers, fiber_v_cap, max_ops))
            if expose_leaf_values:
                sample.update(leaves)
            self.samples.append(sample)
            if limit is not None and len(self.samples) >= limit:
                break

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> dict[str, Any]:
        return self.samples[i]

    def _pad(self, id_lists: list[list[int]]):
        return pad_ids(id_lists, self.pad_id)

    def collate(self, batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
        ids, attn = self._pad([s["input_ids"] for s in batch])
        # rows without a usable twin fall back to their own prompt and are excluded by
        # ``twin_ok``, so the invariance term simply does not see them
        has = [s.get("twin_ids") is not None for s in batch]
        twin, twin_attn = self._pad([s["twin_ids"] if ok else s["input_ids"]
                                     for s, ok in zip(batch, has)])
        # Group label = (template, operand count), assigned from the batch's own contents so
        # the labelling is right whatever order the sampler emitted. Rows with no sibling in
        # the batch get their own group, where pooling is the identity.
        keys: dict[tuple, int] = {}
        group_ids = []
        for s in batch:
            k = (s.get("template", id(s)), s["num_operands"])
            group_ids.append(keys.setdefault(k, len(keys)))
        out = {"input_ids": ids, "attention_mask": attn,
               "twin_input_ids": twin, "twin_attention_mask": twin_attn,
               "twin_ok": torch.tensor(has, dtype=torch.bool),
               "gold_m": torch.tensor([s["gold_m"] for s in batch], dtype=torch.long),
               "gold_e": torch.tensor([s["gold_e"] for s in batch], dtype=torch.long),
               "num_operands": torch.tensor([s["num_operands"] for s in batch], dtype=torch.long),
               "group_ids": torch.tensor(group_ids, dtype=torch.long)}
        if "fiber_op" in batch[0]:
            for key in ("fiber_op", "fiber_left", "fiber_right", "fiber_tgt"):
                out[key] = torch.tensor([s[key] for s in batch], dtype=torch.long)
            out["fiber_vmask"] = torch.tensor(
                [s["fiber_vmask"] for s in batch], dtype=torch.bool)
        return out


def _remap_corpus_program(program, n_text: int, n_constants: int, n_virtual: int,
                          n_slots: int) -> list[list[int]] | None:
    """Contrast-family slot indices -> this head's slot indices.

    The corpus contract lays a row out as ``[text | constant bank | scratch]``, so its
    ``num_operands`` is ``n_text + n_constants`` and step ``t`` writes ``n_text +
    n_constants + t``. The recurrent head instead packs scratch directly after the row's
    own text leaves and parks the constant bank in ``n_virtual`` slots at the very end.
    Feeding the corpus indices in unchanged is silent: every constant read lands on an
    empty text slot and every target is off by ``n_constants``, which trains the head on
    programs it cannot execute. Returns ``None`` if the program does not fit this head.
    """
    out = []
    for t, row in enumerate(program):
        if len(row) != 4:
            return None
        o, l, r, w = map(int, row)
        if (not 0 <= o < 4 or w != n_text + n_constants + t
                or not 0 <= l < w or not 0 <= r < w or w >= n_slots):
            return None
        # Parallel heads append the bank immediately after text leaves, exactly as
        # the certifier does. Only recurrent heads move it into virtual slots.
        if not n_virtual:
            out.append([o, l, r, w])
            continue
        mapped = []
        for idx in (l, r):
            if idx < n_text:                                   # text leaf: index preserved
                mapped.append(idx)
            elif idx < n_text + n_constants:                   # bank -> virtual block
                j = idx - n_text
                if j >= n_virtual:
                    return None
                mapped.append(n_slots - n_virtual + j)
            elif idx < n_text + n_constants + t:               # scratch, minus the bank
                mapped.append(idx - n_constants)
            else:
                return None
        out.append([o, mapped[0], mapped[1], n_text + t])
    return out


def _pack_programs(programs, v_cap: int, max_ops: int, n_text: int, n_slots: int) -> dict:
    """Programs already in head slot space -> the padded fiber tensors."""
    op = [[int(OP_NOOP)] * max_ops for _ in range(v_cap)]
    left = [[-100] * max_ops for _ in range(v_cap)]
    right = [[-100] * max_ops for _ in range(v_cap)]
    tgt = [[-100] * max_ops for _ in range(v_cap)]
    vmask = [False] * v_cap
    for v, program in enumerate(programs[:v_cap]):
        if len(program) > max_ops:
            continue
        for t, (o, l, r, w) in enumerate(program):
            op[v][t], left[v][t], right[v][t], tgt[v][t] = o, l, r, w
        vmask[v] = True
    return {"fiber_op": op, "fiber_left": left, "fiber_right": right,
            "fiber_tgt": tgt, "fiber_vmask": vmask}


def _fiber_targets(sample: dict[str, Any], fibers: dict, v_cap: int, max_ops: int) -> dict:
    """Pack content-addressed answer-fiber programs in the shared arith head vocabulary."""
    op = [[int(OP_NOOP)] * max_ops for _ in range(v_cap)]
    left = [[-100] * max_ops for _ in range(v_cap)]
    right = [[-100] * max_ops for _ in range(v_cap)]
    tgt = [[-100] * max_ops for _ in range(v_cap)]
    vmask = [False] * v_cap
    c = int(sample["num_operands"])
    key = row_fiber_key({
        "input_vals": sample["leaf_m"], "input_exponents": sample["leaf_e"],
        "num_operands": c, "output_mantissa": int(sample["gold_m"]),
        "output_exponent": int(sample["gold_e"]),
    })
    entry = fibers.get(key)
    if not entry or entry[0] != c:
        return {"fiber_op": op, "fiber_left": left, "fiber_right": right,
                "fiber_tgt": tgt, "fiber_vmask": vmask}
    for v, program in enumerate(entry[1][:v_cap]):
        if len(program) > max_ops:
            continue
        valid = True
        for t, row in enumerate(program):
            if len(row) != 4:
                valid = False
                break
            o, l, r, w = map(int, row)
            # Fiber search emits a canonical tree: step t writes C+t and can only
            # consume visible leaves or earlier scratch values.
            if not (0 <= o < 4 and 0 <= l < c + t and 0 <= r < c + t and w == c + t):
                valid = False
                break
            op[v][t], left[v][t], right[v][t], tgt[v][t] = o, l, r, w
        vmask[v] = valid
    return {"fiber_op": op, "fiber_left": left, "fiber_right": right,
            "fiber_tgt": tgt, "fiber_vmask": vmask}


class TemplateGroupBatchSampler:
    """Packs same-template siblings into the same batch so their programs can be pooled.

    Its only job is co-location. The group *labelling* comes from
    :meth:`AnswerOnlyWPDataset.collate`, which reads each row's (template, operand count) —
    so leftover rows with no sibling simply become their own groups, where pooling is the
    identity and the loss is the ordinary per-instance answer NLL.

    Siblings must share ``num_operands`` as well as the template: pointer slots are indexed
    by leaf position, so pooling across different operand counts would average unrelated
    slots.
    """

    def __init__(self, dataset, *, group_size: int, batch_size: int, seed: int = 0,
                 drop_last: bool = True) -> None:
        assert batch_size % group_size == 0, "batch_size must be a multiple of group_size"
        self.group_size = int(group_size)
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.drop_last = bool(drop_last)
        # Indices are relative to whatever was passed in (a Subset under the curriculum),
        # which is what DataLoader expects back.
        samples = getattr(dataset, "samples", None)
        if samples is None:
            samples = [dataset[i] for i in range(len(dataset))]
        self.by_template: dict[tuple, list[int]] = {}
        for i, s in enumerate(samples):
            self.by_template.setdefault((s["template"], s["num_operands"]), []).append(i)
        self.epoch = 0

    def _groups(self) -> list[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        groups, leftovers = [], []
        for idx in self.by_template.values():
            idx = list(idx)
            rng.shuffle(idx)
            for start in range(0, len(idx) - self.group_size + 1, self.group_size):
                groups.append(idx[start:start + self.group_size])
            leftovers.extend(idx[len(idx) - len(idx) % self.group_size:])
        rng.shuffle(leftovers)
        for start in range(0, len(leftovers) - self.group_size + 1, self.group_size):
            groups.append(leftovers[start:start + self.group_size])
        rng.shuffle(groups)
        return groups

    def __iter__(self):
        groups = self._groups()
        self.epoch += 1
        per_batch = self.batch_size // self.group_size
        for start in range(0, len(groups), per_batch):
            chunk = groups[start:start + per_batch]
            if self.drop_last and len(chunk) < per_batch:
                return
            yield [i for g in chunk for i in g]

    def __len__(self) -> int:
        return len(self._groups()) // (self.batch_size // self.group_size)

    def group_fraction(self) -> float:
        """Share of rows that have at least ``group_size`` same-template siblings — how
        much of the corpus actually carries the consistency constraint."""
        n = sum(len(v) for v in self.by_template.values())
        grouped = sum(len(v) - len(v) % self.group_size
                      for v in self.by_template.values() if len(v) >= self.group_size)
        return grouped / max(n, 1)


__all__ = ["load_records", "pad_ids", "AnswerOnlyWPDataset", "TemplateGroupBatchSampler",
           "split_by_template", "template_key"]

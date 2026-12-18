"""The ``bird_identifier`` tool, compiled into the forward pass.

The deployed tool (``vlm_tools_eval.tools.bird_identifier``) takes *committed strings* — the VLM writes
``primary_color="red"``, one value per attribute category — looks each up in the CUB-200 class x
attribute database and returns the classes with the highest mean match percentage::

    match_pct(class) = mean over the selected attributes a of A[class, a]

That aggregation is a **sum over attributes**, so by the semiring law the answer integrates over the
reader's uncertainty and there is a Jensen gap to recover: scoring the posterior mean attribute
dominates scoring the committed one. This module is the same computation as one tensor contraction, so
the committed read stops being a hard boundary and becomes a knob.

The database is read straight from CUB-200-2011 rather than from the deployed tool's CSV copy of it
(which is not checked into ``vlm_tools_eval``). Two small differences from the deployed signature: it
exposes all 28 of CUB's attribute categories rather than 27 (the deployed tool omits ``wing_shape``),
and every category always reports, rather than the caller choosing which to fill in. Both arms of the
soft-vs-commit comparison see the same 28, so neither difference affects it.

``forward`` takes a per-category *distribution* ``p [B, K, V]`` and returns class scores. It is the
multilinear extension of the tool (:func:`..soft_logic.p_select` per category, summed):

* **one-hot ``p``** -> exactly the deployed tool's percentages on the committed strings (vertex-exact),
* **dense ``p``**   -> the expected match percentage under the reader's posterior (marginalized).

The only knob is input sparsity: no temperature, no mode flag, no branch. That makes "commit the
attributes then call the tool" and "pass the attribute distribution" the same code path, which is what
makes the comparison fair and the answer-only gradient possible.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from embedded_programs.core.soft_logic import p_select

CUB_ROOT = Path("data/raw/cub_200/CUB_200_2011")


# ---------------------------------------------------------------------------------------------
# the tool's database
# ---------------------------------------------------------------------------------------------
@dataclass
class BirdDB:
    """CUB-200's class x attribute database: the tool's lookup table, plus its category structure.

    ``attr`` ``[C, A]`` is the percentage of annotators who assigned attribute ``a`` to class ``c``
    (0-100) — exactly the numbers the deployed tool sums. The 312 attributes partition into ``K``
    categories (``bill_shape``, ``primary_color``, ...); ``members[k]`` lists category ``k``'s
    attribute ids, which is the set the VLM picks one value from."""

    attr: torch.Tensor                                   # [C, A] float, 0..100
    categories: list[str]                                # K category names, e.g. "primary_color"
    values: list[list[str]]                              # values[k] = category k's value names
    members: list[list[int]]                             # members[k] = category k's attribute ids
    class_names: list[str]

    @property
    def n_classes(self) -> int:
        return self.attr.shape[0]

    @property
    def attr_index(self) -> dict[str, int]:
        """``"primary_color::red" -> attribute id`` (the deployed tool's ``attr_name_to_id``, 0-based)."""
        return {f"{c}::{v}": a for k, c in enumerate(self.categories)
                for v, a in zip(self.values[k], self.members[k])}


def load_bird_db(root: Path = CUB_ROOT) -> BirdDB:
    """Read the database straight from CUB-200-2011 (the source the tool's CSVs were derived from)."""
    attr = torch.tensor([[float(x) for x in line.split()] for line in
                         (root / "attributes/class_attribute_labels_continuous.txt").read_text().splitlines()])
    cats: dict[str, tuple[list[str], list[int]]] = {}
    for line in (root / "attributes/attributes.txt").read_text().splitlines():
        aid, name = line.split(" ", 1)
        cat, val = name.split("::")
        cat = cat[4:] if cat.startswith("has_") else cat               # strip the "has_" prefix
        vals, ids = cats.setdefault(cat, ([], []))
        vals.append(val); ids.append(int(aid) - 1)
    names = [line.split(" ", 1)[1] for line in (root / "classes.txt").read_text().splitlines()]
    return BirdDB(attr=attr, categories=list(cats), values=[v for v, _ in cats.values()],
                  members=[i for _, i in cats.values()], class_names=names)


load_bird_db.available = lambda root=CUB_ROOT: (root / "attributes/attributes.txt").exists()


# ---------------------------------------------------------------------------------------------
# the compiled tool
# ---------------------------------------------------------------------------------------------
class BirdIdentifier(nn.Module):
    """Per-category attribute distributions -> per-class scores. Has no parameters: it *is* the tool.

    ``rule="tool"`` reproduces the deployed percentages. ``rule="loglik"`` keeps the same additive
    aggregation but weights by ``log P(value | class)`` instead of the raw percentage, which is a much
    sharper discriminator on the same database (the deployed weighting tops out near 0.69 even on a
    perfect read, because a mean of percentages barely separates similar species)."""

    def __init__(self, db: BirdDB, rule: str = "tool", floor: float = 1e-3):
        super().__init__()
        from embedded_programs.compilers.solver_compiler import compile_cub
        from embedded_programs.compilers.solver_schemas import cub_schema

        schema = cub_schema(db, rule=rule, floor=floor)
        self._install(schema, {k: v.to(db.attr.device) for k, v in compile_cub(schema).items()})

    def _install(self, schema, tensors):
        self.rule = schema.get('rule', 'tool')
        self.categories = [g['name'] for g in schema['categories']]
        self.values = [list(g['values']) for g in schema['categories']]
        self.cat_index = {c: k for k, c in enumerate(self.categories)}
        for name in ('weights', 'value_mask'):
            self.register_buffer(name, tensors[name].detach().clone())

    @classmethod
    def from_compiled(cls, schema, tensors):
        """Attach emitted tensors without reading a database or recompiling it."""
        model = cls.__new__(cls)
        nn.Module.__init__(model)
        model._install(schema, tensors)
        return model

    @property
    def n_cats(self) -> int:
        return self.value_mask.shape[0]

    @property
    def n_values(self) -> int:
        return self.value_mask.shape[1]

    @property
    def n_classes(self) -> int:
        return self.weights.shape[0]

    def forward(self, p: torch.Tensor, cat_mask: torch.Tensor | None = None) -> torch.Tensor:
        """``p`` ``[B, K, V]`` per-category value distributions, ``cat_mask`` ``[B, K]`` (1 = the reader
        reported this category). Returns class scores ``[B, C]``, averaged over the reported categories
        exactly as the tool normalizes by the number of attributes it was given."""
        if cat_mask is None:
            cat_mask = p.new_ones(p.shape[0], self.n_cats)
        w = self.weights.to(p.dtype)
        per_cat = p_select(p.unsqueeze(1), w.unsqueeze(0), dim=-1)     # [B, C, K] expectation per category
        num = (per_cat * cat_mask.unsqueeze(1)).sum(-1)                # [B, C]
        return num / cat_mask.sum(-1, keepdim=True).clamp(min=1.0)

    def commit(self, p: torch.Tensor) -> torch.Tensor:
        """MAP-commit: the reader's per-category argmax as a one-hot — i.e. the attribute strings the
        VLM would have written. Feeding this to ``forward`` reproduces the deployed pipeline."""
        idx = (p - (1 - self.value_mask) * 1e9).argmax(-1, keepdim=True)
        return torch.zeros_like(p).scatter_(-1, idx, 1.0)

    def encode(self, picks: dict[str, str]) -> tuple[torch.Tensor, torch.Tensor]:
        """``{"primary_color": "red", ...}`` -> ``(one-hot p [K, V], cat_mask [K])``. The committed
        tool call, as tensors."""
        p = self.value_mask.new_zeros(self.n_cats, self.n_values)
        m = self.value_mask.new_zeros(self.n_cats)
        for cat, val in picks.items():
            k = self.cat_index[cat]
            p[k, self.values[k].index(val)] = 1.0
            m[k] = 1.0
        return p, m

    def class_profiles(self) -> torch.Tensor:
        """Each class's own attribute profile as a per-category distribution ``[C, K, V]`` — the read a
        perfect reader would produce. Used for the oracle ceiling, never as a training signal."""
        w = self.weights if self.rule == "tool" else self.weights.exp() * self.value_mask
        return w / w.sum(-1, keepdim=True).clamp(min=1e-9)


__all__ = ["BirdDB", "BirdIdentifier", "load_bird_db", "CUB_ROOT"]

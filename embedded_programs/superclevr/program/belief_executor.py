"""Exact execution of a hard CLEVR program over an uncertain scene: the scene-belief pushforward.

Declared factorization. K slots are independent; slot ``k`` is one categorical over
``{combos, absent}`` (``SceneBelief.state()``). Relation ``r[j, k, rel]`` is an independent
Bernoulli for "slot k is rel of slot j". The executor returns, for each answer ``y``,
``P(answer = y and every unique sees exactly one object)`` under this product measure, and the
complementary ``invalid`` mass. It is the multilinear extension of ``executor.py``: equal to
it at one-hot scenes, the product-measure expectation inside. Nothing is divided.

How the joint is kept exact.

* **Local variables.** Each slot carries its state plus, while they are needed, the relation
  bits that point *at* it. Every set is then a 0/1 indicator of a slot's local variables, and
  every event is a product over slots of per-slot sums. Relation bits are added to the state
  at their ``relate`` node with law ``r[anchor, k, rel]`` and summed out once dead.
* **Contexts.** A ``unique`` whose object feeds ``relate`` or ``same_*`` is enumerated: one
  context per anchor slot ``j``, in which slot ``j`` is conditioned in the set and every
  other slot out. ``same_attr`` further enumerates the anchor's value. Conditioning is a
  multiply by 0/1, so contexts partition the legal event exactly.
* **Deferred reads.** ``count``/``exist`` and a ``unique`` read only by ``query`` are
  evaluated at the root on the final state: counts by the Poisson-binomial mass DP, a final
  pick by ``pick_one``, two picks or two counts over shared slots by the joint DP.
* **Shared relation bits.** Two ``relate`` nodes whose anchors can land on the same slot with
  the same relation read the *same* Bernoulli (three_hop, and relations in both branches of a
  comparison or a union/intersect). The later bit is added as a copy of the earlier one in
  exactly those contexts, which is what keeps these programs exact.
* **Coarse cells.** Per program, combos are merged into the cells of the partition generated
  by its filter blocks (and the ``same_*`` attribute). Every operation is measurable with
  respect to it, so summing the state inside a cell is exact. Queried attributes are read
  through ``Q[k, cell, value]`` at the root, so they never refine the partition.

* **Parts.** ``parts_role -> filter_p* -> owners`` is one per-object predicate; its bits join
  the cell axis (``cells x 2^Q`` masks, law from :func:`part_belief.pass_joint`), so an owners
  block is an ordinary filter that reads one bit. ``part_of -> query_p*`` reads a named part's
  attribute law per cell (:func:`part_belief.query_factors`); two picks on one object use the
  same-object joint (:func:`part_belief.pair_joint`) in ``equal_*``.

What the factorization does not model: physical couplings between relations (left/right are
complementary, transitivity) and two slots on one object. The reader must learn those; they
are not executor approximations.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable, NamedTuple

import torch
from torch import Tensor

from embedded_programs.core.discrete_aggregate import mass_count_dp, mass_count_dp2
from embedded_programs.core.soft_logic import pick_one
from embedded_programs.superclevr.program.part_belief import PartSpace, default_part_space, pair_joint, pass_joint, query_factors_ids, query_mass
from embedded_programs.superclevr.program.belief_tables import argument_tables, block_filters as tensor_block_filters
from embedded_programs.superclevr.program.program_inventory import B_MAX, R_MAX, Skeleton, key_slot, parse_skeleton
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, AttributeSpace
from embedded_programs.superclevr.data.dataset import ANSWER_INDEX, ANSWER_TYPES, format_answer

N_ANSWERS = len(ANSWER_INDEX)


class AnswerLaw(NamedTuple):
    mass: Tensor        # [R, 46] P(answer = y and every unique is legal)
    invalid: Tensor     # [R]     P(some unique saw zero or several objects)


# ---------------------------------------------------------------------------------------------
# per-skeleton compiler plan (static)
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Plan:
    kinds: tuple[str, ...]
    anchor: dict             # relate/same node -> unique node giving its anchor
    coincide: dict           # relate node -> earlier relate nodes that may read the same bit
    release: dict            # node position -> relation tags summed out after it
    same_attr: str | None
    query_attr: str | None   # the one attribute every query_* / query_p* node reads
    predicates: tuple        # owners nodes in order; predicate q reads mask bit q
    part_query: dict         # query node -> part_of node (object queries are absent)

    @property
    def has_parts(self) -> bool:
        return bool(self.predicates or self.part_query)


def _query_attribute(function: str) -> str:
    return function.removeprefix("query_p") if function.startswith("query_p") else function.removeprefix("query_")


@lru_cache(maxsize=None)
def plan_of(key: str) -> _Plan:
    nodes = parse_skeleton(key).nodes
    consumer = {i: j for j, node in enumerate(nodes) for i in node.inputs}
    root = len(nodes) - 1
    kinds = []
    for i, node in enumerate(nodes):
        f = node.function
        if f == "unique":
            parent = nodes[consumer[i]].function
            kinds.append("pick" if parent.startswith("query_") or parent == "part_of" else "context")
        elif f.startswith("same_"):
            kinds.append("same")
        elif f.startswith("query_"):
            kinds.append("query")
        elif f in ("equal_integer", "less_than", "greater_than"):
            kinds.append("compare")
        elif f.startswith("equal_"):
            kinds.append("equal_attr")
        elif f == "parts_role":
            kinds.append("parts")
        elif f == "part_of":
            kinds.append("part")
        else:
            kinds.append(f)                    # scene relate union intersect owners count exist
    assert kinds[root] in ("count", "exist", "query", "equal_attr", "compare"), key
    for i, kind in enumerate(kinds[:root]):
        parent = kinds[consumer[i]]
        assert kind not in ("query", "count", "exist") or parent in ("equal_attr", "compare"), key
        assert kind != "part" or parent == "query", key
    # tags: relation bits a set's membership reads; requires: bits its membership implies are 1
    tags, requires = {}, {}
    for i, node in enumerate(nodes):
        if kinds[i] == "relate":
            tags[i] = requires[i] = frozenset({i})
        elif kinds[i] in ("scene", "same"):
            tags[i] = requires[i] = frozenset()
        elif kinds[i] in ("union", "intersect"):
            a, b = node.inputs
            tags[i] = tags[a] | tags[b]
            requires[i] = requires[a] | requires[b] if kinds[i] == "intersect" else requires[a] & requires[b]
        elif kinds[i] in ("parts", "owners"):      # membership passes through the part chain
            tags[i], requires[i] = tags[node.inputs[0]], requires[node.inputs[0]]
    anchor = {i: node.inputs[0] for i, node in enumerate(nodes) if kinds[i] in ("relate", "same")}
    relates = [i for i, kind in enumerate(kinds) if kind == "relate"]
    # an anchor picked from a set that implies bit n can never be n's own anchor (r[a, a] = 0)
    coincide = {n: tuple(m for m in relates if m < n and m not in requires[nodes[anchor[n]].inputs[0]])
                for n in relates}
    last: dict[int, int] = {}
    for i, node in enumerate(nodes):
        for s in node.inputs:
            deferred = kinds[i] in ("pick", "count", "exist")
            for tag in tags.get(s, ()):
                last[tag] = max(last.get(tag, -1), root if deferred else i)
    for n, earlier in coincide.items():
        for m in earlier:
            last[m] = max(last[m], n)
    release: dict[int, tuple[int, ...]] = {}
    for tag, position in last.items():
        if position < root:
            release[position] = release.get(position, ()) + (tag,)
    same = {n.function.removeprefix("same_") for n in nodes if n.function.startswith("same_")}
    query = {_query_attribute(n.function) for n in nodes if n.function.startswith("query_")}
    assert len(same) <= 1 and len(query) <= 1, key
    predicates = tuple(i for i, kind in enumerate(kinds) if kind == "owners")
    part_query = {i: node.inputs[0] for i, node in enumerate(nodes)
                  if kinds[i] == "query" and kinds[node.inputs[0]] == "part"}
    return _Plan(tuple(kinds), anchor, coincide, release, next(iter(same), None), next(iter(query), None),
                 predicates, part_query)


def block_filters(key: str, slot_ids: Tensor, space: AttributeSpace, like: Tensor) -> Tensor:
    """Shared tensor filter indicators for the exact and mean-field executors."""
    return tensor_block_filters(parse_skeleton(key), slot_ids, space, like)


# ---------------------------------------------------------------------------------------------
# execution
# ---------------------------------------------------------------------------------------------
class _Run:
    """One skeleton over R rows. ``g [R, X, K, 2^L, N]`` is the conditioning factor per context
    x, slot k, live relation bits, and cell; the slot's mass in a cell is ``S * g``."""

    def __init__(self, skeleton: Skeleton, plan: _Plan, space: AttributeSpace, S, Q, rel, relations,
                 block, same, Q_body=None, factors=None, tables=None):
        self.skeleton, self.plan, self.space = skeleton, plan, space
        self.S, self.Q, self.rel, self.relations = S, Q, rel, relations       # Q: query node -> [R,K,N,V]
        self.block, self.same, self.Q_body, self.factors = block, same, Q_body, factors or {}
        self.tables = tables
        self.same_part = None                           # [R] bool for equal_* over two part reads
        R, K, N = S.shape
        self.K = K
        self.g = S.new_ones(R, 1, K, 1, N)
        self.X = 1
        self.tags: list[int] = []
        self.coord: dict[int, Tensor] = {}
        self.sets: dict[int, tuple[Tensor, int, tuple]] = {}
        self.arange = torch.arange(K, device=S.device)
        # context lineage: generation -> for every current context, its index at that generation.
        # Sets are stored with the generation they were built at and realigned through the map,
        # which is what lets zero-weight contexts be dropped (exact) without breaking earlier sets.
        self.gen = 0
        self.maps: dict[int, Tensor] = {0: torch.zeros(1, dtype=torch.long, device=S.device)}

    # -- bookkeeping ---------------------------------------------------------------------------
    def _grow(self, f: int) -> Tensor:
        """Append a context axis of size ``f`` (minor); return the new coordinate ``[X]``."""
        for node in self.coord:
            self.coord[node] = self.coord[node].repeat_interleave(f)
        for gen in self.maps:
            self.maps[gen] = self.maps[gen].repeat_interleave(f)
        new = torch.arange(f, device=self.S.device).repeat(self.X)
        self.X *= f
        self.gen += 1
        self.maps[self.gen] = torch.arange(self.X, device=self.S.device)
        return new

    def _prune(self) -> None:
        """Drop zero-weight contexts only when their weights cannot carry gradients."""
        # A zero probability can have a nonzero derivative. Removing its context
        # preserves forward values but loses boundary gradients to slots or relations.
        if torch.is_grad_enabled() and (self.S.requires_grad or self.g.requires_grad):
            return
        weight = (self.g * self.S[:, None, :, None, :]).sum((3, 4)).prod(2)              # [R, X]
        alive = (weight > 0).any(0)
        if bool(alive.all()):
            return
        keep = alive.nonzero().flatten()
        self.g = self.g.index_select(1, keep)
        for node in self.coord:
            self.coord[node] = self.coord[node][keep]
        for gen in self.maps:
            self.maps[gen] = self.maps[gen][keep]
        self.X = len(keep)
        self.gen += 1
        self.maps[self.gen] = torch.arange(self.X, device=self.S.device)

    def _align(self, value) -> Tensor:
        t, gen_t, tags_t = value
        if t.shape[1] > 1 and gen_t != self.gen:
            t = t.index_select(1, self.maps[gen_t])
        if t.shape[3] > 1 and tuple(tags_t) != tuple(self.tags):
            where = tuple(self.tags.index(tag) for tag in tags_t)
            t = t.index_select(3, _bit_map(where, len(self.tags), t.device))
        return t

    def _put(self, node: int, m: Tensor) -> None:
        self.sets[node] = (m, self.gen, tuple(self.tags) if m.shape[3] > 1 else ())

    def _filtered(self, block: int) -> Tensor:
        return self.block[:, block][:, None, None, None, :]            # [R, 1, 1, 1, N]

    def _release(self, tags) -> None:
        for tag in tags:
            L, p = len(self.tags), self.tags.index(tag)
            R, X, K, _, N = self.g.shape
            g = self.g.reshape(R, X, K, *([2] * L), N)                   # bit L-1 is the major axis
            self.g = g.sum(3 + (L - 1 - p)).reshape(R, X, K, 1 << (L - 1), N)
            self.tags.remove(tag)

    # -- set producers -------------------------------------------------------------------------
    def _relate(self, n: int, node) -> None:
        R, K = self.S.shape[:2]
        a = self.coord[self.plan.anchor[n]]                              # [X]
        rv = self.relations[:, node.relate]                              # [R]
        rel = self.rel.gather(3, rv[:, None, None, None].expand(R, K, K, 1)).squeeze(3)
        r = rel[:, a, :] * (a[:, None] != self.arange[None, :])          # [R, X, K]; r[a, a] = 0
        p1 = r[..., None]                                                # [R, X, K, 1 | 2^L]
        for m in self.plan.coincide[n]:
            same = ((self.coord[self.plan.anchor[m]] == a)[None, :]
                    & (self.relations[:, self.skeleton.nodes[m].relate] == rv)[:, None])
            bit = ((torch.arange(1 << len(self.tags), device=r.device) >> self.tags.index(m)) & 1).to(r.dtype)
            p1 = torch.where(same[:, :, None, None], bit, p1)            # the same Bernoulli, copied
        self.g = torch.cat([self.g * (1 - p1)[..., None], self.g * p1[..., None]], dim=3)
        self.tags.append(n)
        f = self.block[:, node.block]                                    # [R, N]
        self.sets[n] = (torch.stack([torch.zeros_like(f), f], 1)[:, None, None], self.gen, (n,))

    def _context(self, n: int, s: int) -> None:
        m = self._align(self.sets[s])[:, :, None]                        # [R, X|1, 1, K|1, B|1, N]
        eye = torch.eye(self.K, dtype=torch.bool, device=m.device)[:, :, None, None]
        g = self.g[:, :, None] * torch.where(eye, m, 1 - m)              # [R, X, Kj, Kk, B, N]
        R, X, K, _, B, N = g.shape
        self.g = g.reshape(R, X * K, K, B, N)
        self.coord[n] = self._grow(K)
        self._prune()

    def _same(self, n: int, node) -> None:
        u = self.plan.anchor[n]
        V = len(self.space.values(self.plan.same_attr))
        values = torch.arange(V, device=self.S.device)
        match = (self.same[:, None, :] == values[None, :, None]).to(self.S.dtype)          # [R, V, N]
        is_anchor = self.arange[None, :] == self.coord[u][:, None]                          # [X, K]
        restrict = torch.where(is_anchor[None, :, None, :, None, None], match[:, None, :, None, None, :], 1.0)
        g = self.g[:, :, None] * restrict                                # anchor restricted to value v
        R, X, _, K, B, N = g.shape
        self.g = g.reshape(R, X * V, K, B, N)
        v = self._grow(V)
        not_anchor = (self.arange[None, :] != self.coord[u][:, None]).to(self.S.dtype)     # [X, K]
        member = (self.same[:, None, :] == v[None, :, None]).to(self.S.dtype)              # [R, X, N]
        m = member[:, :, None, None, :] * not_anchor[None, :, :, None, None] * self._filtered(node.block)
        self._put(n, m)
        self._prune()                                    # after the set is stored at this generation

    # -- root reads ----------------------------------------------------------------------------
    def _mass(self, m: Tensor) -> Tensor:
        """``[R, X, K]``: each slot's mass on the event ``m``."""
        return (self.g * m * self.S[:, None, :, None, :]).sum((3, 4))

    def _mass_by_value(self, m: Tensor, Q: Tensor) -> Tensor:
        """``[R, X, K, V]``: the same, split by the queried attribute's value."""
        return torch.einsum("rxkbn,rknv->rxkv", self.g * m, Q)

    def _set_of_pick(self, query: int) -> Tensor:
        pick = self.skeleton.nodes[query].inputs[0]
        if self.plan.kinds[pick] == "part":                          # query_p* <- part_of <- unique
            pick = self.skeleton.nodes[pick].inputs[0]
        return self._align(self.sets[self.skeleton.nodes[pick].inputs[0]])

    def root(self, n: int, node):
        kind, R, K = self.plan.kinds[n], self.S.shape[0], self.K
        mass = self.S.new_zeros(R, N_ANSWERS)
        if kind in ("count", "exist"):
            m = self._align(self.sets[node.inputs[0]])
            law = mass_count_dp(self._mass(m), self._mass(1 - m)).sum(1)                   # [R, K+1]
            if kind == "count":
                return mass.index_add(1, torch.arange(2, 3 + K, device=mass.device), law)
            return mass.index_add(1, torch.tensor([0, 1], device=mass.device),
                                  torch.stack([law[:, 0], law[:, 1:].sum(1)], 1))
        if kind == "compare":
            a, b = (self._align(self.sets[self.skeleton.nodes[c].inputs[0]]) for c in node.inputs)
            joint = mass_count_dp2(self._mass(a * b), self._mass(a * (1 - b)), self._mass((1 - a) * b),
                                   self._mass((1 - a) * (1 - b))).sum(1)                   # [R, K+1, K+1]
            i, j = torch.arange(K + 1, device=mass.device)[:, None], torch.arange(K + 1, device=mass.device)[None]
            test = {"equal_integer": i == j, "less_than": i < j, "greater_than": i > j}[node.function]
            yes, no = (joint * test).sum((1, 2)), (joint * ~test).sum((1, 2))
            return torch.stack([no, yes], 1) @ torch.eye(2, N_ANSWERS, dtype=mass.dtype, device=mass.device)
        if kind == "query":
            m = self._set_of_pick(n)
            law = pick_one(self._mass_by_value(m, self.Q[n]), self._mass(1 - m)[..., None], dim=2).sum(1)
            indices = (answer_indices(self.space, self.plan.query_attr, mass.device) if self.tables is None
                       else self.tables['answer_' + self.plan.query_attr])
            return mass.index_add(1, indices, law)
        # equal_attr: two picks over the same slots, value-matched. One object picked by both sides
        # follows the same-object joint of its two reads (equal for object attributes, and for two
        # inherited parts; two colored parts may differ).
        qa, qb = node.inputs
        a, b = self._set_of_pick(qa), self._set_of_pick(qb)
        Qa, Qb = self.Q[qa], self.Q[qb]
        V = Qa.shape[-1]
        Qb_other = Qb @ (1 - torch.eye(V, dtype=Qb.dtype, device=Qb.device))
        joint = pair_joint(self.factors[qa], self.factors[qb], self.S, self.Q_body)      # [R,K,N,V,V]
        diagonal = joint.diagonal(dim1=-2, dim2=-1)
        off_diagonal = joint.sum(-1) - diagonal
        if self.same_part is not None:                  # both sides name the same part: one variable
            same = self.same_part[:, None, None, None]
            diagonal = torch.where(same, Qa, diagonal)
            off_diagonal = torch.where(same, torch.zeros_like(off_diagonal), off_diagonal)
        m00 = self._mass((1 - a) * (1 - b))[:, :, None, :].expand(-1, -1, V, -1)
        per_value = lambda m, Q: self._mass_by_value(m, Q).transpose(2, 3)             # noqa: E731 [R,X,V,K]
        m10 = per_value(a * (1 - b), Qa)
        yes = mass_count_dp2(per_value(a * b, diagonal), m10, per_value((1 - a) * b, Qb), m00, max_count=1)[..., 1, 1]
        no = mass_count_dp2(per_value(a * b, off_diagonal), m10, per_value((1 - a) * b, Qb_other), m00,
                            max_count=1)[..., 1, 1]
        return torch.stack([no.sum((1, 2)), yes.sum((1, 2))], 1) @ torch.eye(
            2, N_ANSWERS, dtype=mass.dtype, device=mass.device)


@lru_cache(maxsize=None)
def answer_indices(space: AttributeSpace, attribute: str, device) -> Tensor:
    return torch.tensor([ANSWER_INDEX[format_answer(v)] for v in space.values(attribute)], device=device)


@lru_cache(maxsize=None)
def _bit_map(where: tuple[int, ...], n_bits: int, device) -> Tensor:
    """Index from a layout of ``n_bits`` live bits to a tensor holding only bits ``where``."""
    return torch.tensor([sum(((b >> p) & 1) << i for i, p in enumerate(where)) for b in range(1 << n_bits)],
                        device=device)


def execute_belief(skeleton: Skeleton, slot_ids: Tensor, state: Tensor, rel: Tensor,
                   space: AttributeSpace = DEFAULT_SPACE, parts: Tensor | None = None,
                   part_space: PartSpace | None = None, *, plan=None, tables=None) -> AnswerLaw:
    """Run one skeleton on R rows. ``slot_ids [R, N_SLOTS]`` (hard program values),
    ``state [R, K, C+1]`` (``SceneBelief.state()``), ``rel [R, K, K, 4]``, and for programs with
    part nodes ``parts [R, K, NPART, S]`` (``SceneBelief.parts``)."""

    plan = plan_of(skeleton.key) if plan is None else plan
    slot_ids = slot_ids.to(state.device)
    if plan.has_parts:
        assert parts is not None, "this program reads parts"
        part_space = part_space or default_part_space(space)
    t = argument_tables(skeleton, plan, slot_ids, space, state, part_space if plan.has_parts else None,
                        tables=tables)
    R, K, C1 = state.shape
    C, N = C1 - 1, t["N"]
    index = t["cells"][:, None, :].expand(R, K, C)
    S = torch.cat([state.new_zeros(R, K, N - 1).scatter_add(2, index, state[..., :C]), state[..., C:]], -1)
    Q_body = None
    if plan.query_attr:
        values = (torch.as_tensor(space.combo_attribute(plan.query_attr), device=state.device) if tables is None
                  else tables['combo_' + plan.query_attr])
        V = len(space.values(plan.query_attr))
        Q_body = state.new_zeros(R, K, (N - 1) * V).scatter_add(2, index * V + values, state[..., :C])
        Q_body = torch.cat([Q_body.view(R, K, N - 1, V), Q_body.new_zeros(R, K, 1, V)], 2)  # absent: no value
    block, same = t["block"], t["same"]
    factors, Q = {}, {}
    if plan.has_parts:
        # named-part reads per cell, before the mask expansion
        for query, part in plan.part_query.items():
            colored, inherited = query_factors_ids(parts, part_space,
                slot_ids[:, key_slot(skeleton.nodes[part].part_of)], plan.query_attr, t["shape"], tables=tables)
            factors[query] = (colored, inherited)
    if plan.predicates:
        M = 1 << len(plan.predicates)
        dist = pass_joint(parts, part_space, t["roles"], t["values"], t["shape"], t["body"], tables=tables)
        S = (S[..., None] * dist).reshape(R, K, N * M)
        bits = ((torch.arange(M, device=state.device)[None, :] >> torch.arange(len(plan.predicates),
                                                                              device=state.device)[:, None]) & 1)
        gate = torch.ones(skeleton.n_blocks, M, dtype=state.dtype, device=state.device)
        for q, owners in enumerate(plan.predicates):
            gate[skeleton.nodes[owners].block] = bits[q].to(state.dtype)
        block = (block[..., None] * gate[None, :, None, :]).reshape(R, skeleton.n_blocks, N * M)
        same = same[..., None].expand(R, N, M).reshape(R, N * M)
        if Q_body is not None:
            Q_body = (Q_body[..., None, :] * dist[..., None]).reshape(R, K, N * M, -1)
        factors = {n: ((c[..., None, :].expand(R, K, N, M, -1)).reshape(R, K, N * M, -1),
                       i[..., None].expand(R, K, N, M).reshape(R, K, N * M)) for n, (c, i) in factors.items()}
    for n in (i for i, kind in enumerate(plan.kinds) if kind == "query"):
        if n in factors:
            Q[n] = query_mass(factors[n][0], factors[n][1], S, Q_body)
        else:
            factors[n] = (torch.zeros_like(Q_body), torch.ones_like(S))
            Q[n] = Q_body
    relations = slot_ids[:, 4 * B_MAX: 4 * B_MAX + R_MAX].to(state.device)
    run = _Run(skeleton, plan, space, S, Q, rel, relations, block, same, Q_body, factors, tables)
    if len(plan.part_query) == 2:
        keys = [key_slot(skeleton.nodes[part].part_of) for part in plan.part_query.values()]
        run.same_part = slot_ids[:, keys[0]] == slot_ids[:, keys[1]]
    root = len(skeleton.nodes) - 1
    for n, node in enumerate(skeleton.nodes[:root]):
        kind = plan.kinds[n]
        if kind == "scene":
            run._put(n, run._filtered(node.block))
        elif kind == "relate":
            run._relate(n, node)
        elif kind == "same":
            run._same(n, node)
        elif kind == "context":
            run._context(n, node.inputs[0])
        elif kind in ("union", "intersect"):
            a, b = (run._align(run.sets[i]) for i in node.inputs)
            m = a + b - a * b if kind == "union" else a * b
            run._put(n, m * run._filtered(node.block))
        elif kind == "parts":
            run.sets[n] = run.sets[node.inputs[0]]
        elif kind == "owners":
            run._put(n, run._align(run.sets[node.inputs[0]]) * run._filtered(node.block))
        run._release(plan.release.get(n, ()))
    mass = run.root(root, skeleton.nodes[root])
    return AnswerLaw(mass, 1 - mass.sum(-1))


Executor = Callable[..., AnswerLaw]


def row_cost(skeleton: Skeleton, K: int, n_cells: int = 32, *, plan=None) -> float:
    """Elements of the conditioning tensor ``g`` for one row at the widest point:
    contexts (K per enumerated unique, |attr| per same_*) x K slots x 2^relates x cells."""
    plan = plan_of(skeleton.key) if plan is None else plan
    contexts = K ** plan.kinds.count("context") * (21 ** plan.kinds.count("same"))
    return float(contexts * K * 2 ** plan.kinds.count("relate") * n_cells)


def execute_programs(skeletons, skel_ids: Tensor, slot_ids: Tensor, state: Tensor, rel: Tensor,
                     space: AttributeSpace = DEFAULT_SPACE, executor: Executor = execute_belief,
                     parts: Tensor | None = None, part_space: PartSpace | None = None,
                     chunk: int = 48, budget: float = 2e8, plans=None) -> AnswerLaw:
    """Rows with mixed skeletons: group by skeleton, run each group in chunks of at most
    ``chunk`` rows and at most ``budget`` elements of the largest working tensor (a five-hop
    chain enumerates 10^5 contexts per row), scatter back in order."""

    ids = skel_ids.cpu()                                         # batch dispatch only
    slot_ids = slot_ids.to(state.device)
    order = torch.argsort(ids, stable=True)
    groups = torch.unique_consecutive(ids[order], return_counts=True)
    masses, invalids = [], []
    K = state.shape[1]
    for s, group in zip(groups[0].tolist(), order.split(groups[1].tolist())):
        plan = plans[skeletons[s].key] if plans is not None else None
        for rows in group.split(max(1, min(chunk, int(budget // row_cost(skeletons[s], K, plan=plan))))):
            on_device = rows.to(state.device, non_blocking=True)
            law = executor(skeletons[s], slot_ids[on_device], state[on_device], rel[on_device], space,
                           None if parts is None else parts[on_device], part_space)
            masses.append(law.mass)
            invalids.append(law.invalid)
    inverse = torch.argsort(order).to(state.device)
    return AnswerLaw(torch.cat(masses)[inverse], torch.cat(invalids)[inverse])


def answer_type_mask(device=None) -> dict[str, Tensor]:
    """Name -> ``[46]`` bool mask of that answer type (for per-type baselines)."""

    out = {}
    for name, sl in ANSWER_TYPES.items():
        mask = torch.zeros(N_ANSWERS, dtype=torch.bool, device=device)
        mask[sl] = True
        out[name] = mask
    return out


__all__ = ["AnswerLaw", "N_ANSWERS", "answer_indices", "answer_type_mask", "block_filters", "execute_belief",
           "execute_programs", "plan_of", "row_cost"]

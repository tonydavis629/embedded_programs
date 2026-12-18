"""Program skeletons: a CLEVR program with its filter chains lifted into typed value slots.

A skeleton is the postfix sequence of a program's non-filter functions (the query, same, and
equal attributes stay in the function name). Every set-producing node (scene, relate, same_*,
union, intersect) owns one *filter block* of four slots in the fixed order size, color,
material, shape, each either a value or ``any``. Filters commute, so a block's slots fully
describe its chain. Each relate node owns one 4-way relation slot.

The program belief the reader emits is therefore one softmax over skeletons and one softmax
per slot. Slots are shared across skeletons by position (block ``b`` of a skeleton is its
``b``-th set-producing node in postfix order); a skeleton ignores the slots it does not use.

Slot layout (global): slot ``4*b + a`` is attribute ``a`` of block ``b`` for ``b < B_MAX``;
slot ``4*B_MAX + r`` is relate ``r``; then per part block ``j`` (a ``parts_role`` node) three
part-filter slots (color, material, size) and its role slot; then one key slot per ``part_of``.
Filter slot value 0 is ``any``; value ``i > 0`` is the ``i``-th value. Relate values index
``RELATIONS``, role values ``VALUE_DOMAINS["parts_role"]``, keys ``PART_KEYS``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import torch

from embedded_programs.superclevr.program.programs import FUNCTIONS, RELATIONS, VALUE_DOMAINS, Node, Program, validate
from embedded_programs.superclevr.data.dataset import CACHE_ROOT, FILTER_ATTRIBUTES, FILTER_VALUES
from embedded_programs.superclevr.data.parts import PART_ATTRIBUTES, PART_KEYS

B_MAX = 6                    # most object filter blocks (a five-hop chain: scene + 5 relates)
R_MAX = 5                    # most relate nodes
PB_MAX = 2                   # most part blocks (parts_role nodes)
PO_MAX = 2                   # most part_of nodes
N_SLOTS = 4 * B_MAX + R_MAX + 4 * PB_MAX + PO_MAX
PART_FILTER_VALUES = {a: FILTER_VALUES[a] for a in PART_ATTRIBUTES}
SLOT_SIZES = (tuple(1 + len(FILTER_VALUES[a]) for _ in range(B_MAX) for a in FILTER_ATTRIBUTES)
              + (len(RELATIONS),) * R_MAX
              + tuple(v for _ in range(PB_MAX) for v in (*(1 + len(PART_FILTER_VALUES[a]) for a in PART_ATTRIBUTES),
                                                        len(VALUE_DOMAINS["parts_role"])))
              + (len(PART_KEYS),) * PO_MAX)
V_MAX = max(SLOT_SIZES)
SET_FUNCTIONS = frozenset({"scene", "relate", "union", "intersect", "same_color", "same_shape",
                           "same_size", "same_material", "owners"})


def filter_slot(block: int, attribute: str) -> int:
    return 4 * block + FILTER_ATTRIBUTES.index(attribute)


def relate_slot(relate: int) -> int:
    return 4 * B_MAX + relate


def part_filter_slot(part_block: int, attribute: str) -> int:
    return 4 * B_MAX + R_MAX + 4 * part_block + PART_ATTRIBUTES.index(attribute)


def role_slot(part_block: int) -> int:
    return 4 * B_MAX + R_MAX + 4 * part_block + 3


def key_slot(part_of: int) -> int:
    return 4 * B_MAX + R_MAX + 4 * PB_MAX + part_of


@dataclass(frozen=True)
class SkelNode:
    function: str
    inputs: tuple[int, ...]
    block: int | None = None       # object filter block owned by a set-producing node
    relate: int | None = None      # relation slot owned by a relate node
    part_block: int | None = None  # part filter block + role slot owned by a parts_role node
    part_of: int | None = None     # key slot owned by a part_of node


@dataclass(frozen=True)
class Skeleton:
    key: str
    nodes: tuple[SkelNode, ...]

    @property
    def n_blocks(self) -> int:
        return sum(node.block is not None for node in self.nodes)

    @property
    def n_relates(self) -> int:
        return sum(node.relate is not None for node in self.nodes)

    @property
    def n_part_blocks(self) -> int:
        return sum(node.part_block is not None for node in self.nodes)

    @property
    def n_part_of(self) -> int:
        return sum(node.part_of is not None for node in self.nodes)

    def used_slots(self) -> list[int]:
        return ([filter_slot(b, a) for b in range(self.n_blocks) for a in FILTER_ATTRIBUTES]
                + [relate_slot(r) for r in range(self.n_relates)]
                + [s for j in range(self.n_part_blocks)
                   for s in (*(part_filter_slot(j, a) for a in PART_ATTRIBUTES), role_slot(j))]
                + [key_slot(o) for o in range(self.n_part_of)])


@cache
def parse_skeleton(key: str) -> Skeleton:
    """Rebuild the typed tree from the postfix function sequence (arity alone parses it)."""

    nodes: list[SkelNode] = []
    stack: list[int] = []
    blocks = relates = part_blocks = part_ofs = 0
    for function in key.split():
        arity = len(FUNCTIONS[function].inputs)
        inputs = tuple(stack[len(stack) - arity:]) if arity else ()
        del stack[len(stack) - arity:]
        block = relate = part_block = part_of = None
        if function in SET_FUNCTIONS:
            block, blocks = blocks, blocks + 1
        if function == "relate":
            relate, relates = relates, relates + 1
        if function == "parts_role":
            part_block, part_blocks = part_blocks, part_blocks + 1
        if function == "part_of":
            part_of, part_ofs = part_ofs, part_ofs + 1
        nodes.append(SkelNode(function, inputs, block, relate, part_block, part_of))
        stack.append(len(nodes) - 1)
    assert len(stack) == 1, key
    return Skeleton(key, tuple(nodes))


def skeleton_key(program: Program) -> str:
    """Functions in postfix order without the (object or part) filter chains."""
    return " ".join(node.function for node in program if not node.function.startswith("filter_"))


class Inventory:
    """The closed set of training skeletons, and the program <-> (skeleton, slots) codec."""

    def __init__(self, keys: list[str], counts: list[int]):
        self.keys, self.counts = list(keys), list(counts)
        self.skeletons = [parse_skeleton(key) for key in keys]
        self.index = {key: i for i, key in enumerate(keys)}
        assert max(s.n_blocks for s in self.skeletons) <= B_MAX
        assert max(s.n_relates for s in self.skeletons) <= R_MAX
        assert max(s.n_part_blocks for s in self.skeletons) <= PB_MAX
        assert max(s.n_part_of for s in self.skeletons) <= PO_MAX
        self.used = torch.zeros(len(keys), N_SLOTS, dtype=torch.bool)
        for i, skeleton in enumerate(self.skeletons):
            self.used[i, skeleton.used_slots()] = True

    def encode(self, program: Program) -> tuple[int, tuple[int, ...]]:
        """Program -> (skeleton id, slot values). Raises KeyError for an unseen skeleton."""

        skeleton = parse_skeleton(skeleton_key(program))
        skeleton_id = self.index[skeleton.key]
        slots = [0] * N_SLOTS
        base: dict[int, int] = {}                   # program node -> skeleton node
        position = 0
        for index, node in enumerate(program):
            if node.function.startswith("filter_p"):
                base[index] = base[node.inputs[0]]
                attribute = node.function.removeprefix("filter_p")
                slot = part_filter_slot(skeleton.nodes[base[index]].part_block, attribute)
                assert slots[slot] == 0, "repeated attribute in one part filter chain"
                slots[slot] = 1 + PART_FILTER_VALUES[attribute].index(node.value)
                continue
            if node.function.startswith("filter_"):
                base[index] = base[node.inputs[0]]
                attribute = node.function.removeprefix("filter_")
                slot = filter_slot(skeleton.nodes[base[index]].block, attribute)
                assert slots[slot] == 0, "repeated attribute in one filter chain"
                slots[slot] = 1 + FILTER_VALUES[attribute].index(node.value)
                continue
            base[index] = position
            skel_node = skeleton.nodes[position]
            if skel_node.relate is not None:
                slots[relate_slot(skel_node.relate)] = RELATIONS.index(node.value)
            if skel_node.part_block is not None:
                slots[role_slot(skel_node.part_block)] = VALUE_DOMAINS["parts_role"].index(node.value)
            if skel_node.part_of is not None:
                slots[key_slot(skel_node.part_of)] = PART_KEYS.index(node.value)
            position += 1
        return skeleton_id, tuple(slots)

    def materialize(self, skeleton_id: int, slots) -> Program:
        """(skeleton id, slot values) -> a valid canonical program; ``any`` slots emit nothing."""

        skeleton = self.skeletons[skeleton_id]
        slots = [int(v) for v in slots]
        nodes: list[Node] = []
        last: dict[int, int] = {}                   # skeleton node -> last program node of its chain
        for index, skel_node in enumerate(skeleton.nodes):
            value = None
            if skel_node.relate is not None:
                value = RELATIONS[slots[relate_slot(skel_node.relate)]]
            elif skel_node.part_block is not None:
                value = VALUE_DOMAINS["parts_role"][slots[role_slot(skel_node.part_block)]]
            elif skel_node.part_of is not None:
                value = PART_KEYS[slots[key_slot(skel_node.part_of)]]
            nodes.append(Node(skel_node.function, value, tuple(last[i] for i in skel_node.inputs)))
            if skel_node.block is not None:
                for attribute in FILTER_ATTRIBUTES:
                    v = slots[filter_slot(skel_node.block, attribute)]
                    if v:
                        nodes.append(Node(f"filter_{attribute}", FILTER_VALUES[attribute][v - 1],
                                          (len(nodes) - 1,)))
            if skel_node.part_block is not None:
                for attribute in PART_ATTRIBUTES:
                    v = slots[part_filter_slot(skel_node.part_block, attribute)]
                    if v:
                        nodes.append(Node(f"filter_p{attribute}", PART_FILTER_VALUES[attribute][v - 1],
                                          (len(nodes) - 1,)))
            last[index] = len(nodes) - 1
        program = tuple(nodes)
        validate(program)
        return program

    def to_json(self) -> dict:
        return {"b_max": B_MAX, "r_max": R_MAX, "pb_max": PB_MAX, "po_max": PO_MAX,
                "skeletons": [{"key": k, "count": c} for k, c in zip(self.keys, self.counts)]}


def build_inventory(programs) -> Inventory:
    """Skeletons of the given (training) programs, sorted by key: skeleton ids must not move when
    more training questions are generated (a program head trained on an older inventory would
    otherwise decode to the wrong skeletons)."""

    counts: dict[str, int] = {}
    for program in programs:
        key = skeleton_key(program)
        counts[key] = counts.get(key, 0) + 1
    keys = sorted(counts)
    return Inventory(keys, [counts[key] for key in keys])


def inventory_from_cache(cache_root: Path = CACHE_ROOT) -> Inventory:
    """Build the inventory from every ``gold_programs_train*.json`` (original and generated
    questions), assert that every val and test program is covered, and save it."""
    from embedded_programs.superclevr.program.programs import parse

    def programs(glob):
        for path in sorted(cache_root.glob(glob)):
            yield from (parse(tokens) for tokens in json.loads(path.read_text()).values())

    inventory = build_inventory(programs("gold_programs_train*.json"))
    for split in ("val", "test"):
        uncovered = {skeleton_key(p) for p in programs(f"gold_programs_{split}*.json")} - set(inventory.index)
        assert not uncovered, (split, sorted(uncovered))
    save_inventory(inventory, cache_root / "inventory.json")
    return inventory


def save_inventory(inventory: Inventory, path: Path = CACHE_ROOT / "inventory.json") -> None:
    path.write_text(json.dumps(inventory.to_json(), indent=1))


def load_inventory(path: Path = CACHE_ROOT / "inventory.json") -> Inventory:
    payload = json.loads(Path(path).read_text())
    assert (payload["b_max"], payload["r_max"], payload.get("pb_max", 0), payload.get("po_max", 0)) == (B_MAX, R_MAX, PB_MAX, PO_MAX)
    return Inventory([s["key"] for s in payload["skeletons"]], [s["count"] for s in payload["skeletons"]])


def slot_value_mask(device=None) -> torch.Tensor:
    """``[N_SLOTS, V_MAX]`` True where a slot value exists (slots have different vocabularies)."""

    sizes = torch.tensor(SLOT_SIZES, device=device)
    return torch.arange(V_MAX, device=device)[None, :] < sizes[:, None]


@torch.no_grad()
def _top_k_indices(skel_logp, slot_logp, used, k):
    B, n_skel = skel_logp.shape
    S, V = slot_logp.shape[-2:]
    neg = torch.finfo(slot_logp.dtype).min
    # an unused slot is a point mass on value 0, so it contributes log 1 = 0 and never branches
    delta = torch.full((V,), neg, dtype=slot_logp.dtype, device=slot_logp.device)
    delta[0] = 0
    laws = slot_logp if slot_logp.dim() == 4 else slot_logp[:, None]           # per-skeleton or shared laws
    dist = torch.where(used[None, :, :, None], laws, delta)                     # [B, n_skel, S, V]
    beam = torch.full((B, n_skel, k), neg, dtype=slot_logp.dtype, device=slot_logp.device)
    beam[..., 0] = 0
    picks = torch.zeros(B, n_skel, k, S, dtype=torch.long, device=slot_logp.device)
    for s in range(S):
        # keeping the k best prefixes at every step is exact for a product of nonnegative factors
        scores = (beam[..., :, None] + dist[:, :, s, None, :]).reshape(B, n_skel, k * V)
        beam, flat = scores.topk(k, dim=-1)
        picks = picks.gather(2, (flat // V)[..., None].expand(-1, -1, -1, S)).clone()
        picks[..., s] = flat % V
    total = (beam + skel_logp[..., None]).reshape(B, n_skel * k)
    _, best = total.topk(k, dim=-1)
    skel_ids = best // k
    slot_ids = picks.reshape(B, n_skel * k, S).gather(1, best[..., None].expand(-1, -1, S))
    return skel_ids, slot_ids


def top_k_assignments(skel_logp: torch.Tensor, slot_logp: torch.Tensor, used: torch.Tensor, k: int):
    """The ``k`` most probable joint (skeleton, slot values) under independent slot laws.

    ``skel_logp [B, n_skel]``, ``slot_logp [B, S, V]`` (``-inf`` on values a slot lacks),
    ``used [n_skel, S]``. Returns ``(skel_ids [B, k], slot_ids [B, k, S], logp [B, k])``;
    unused slots are 0. Selection is not differentiable; ``logp`` is (a gather)."""

    skel_ids, slot_ids = _top_k_indices(skel_logp, slot_logp, used.to(slot_logp.device), k)
    return skel_ids, slot_ids, assignment_logp(skel_logp, slot_logp, used, skel_ids, slot_ids)


def candidate_laws(slot_logp: torch.Tensor, skel_ids: torch.Tensor) -> torch.Tensor:
    """``[B, M, S, V]`` slot laws of each candidate: shared ``[B, S, V]`` laws, or the candidate
    skeleton's own row of per-skeleton ``[B, n_skel, S, V]`` laws."""
    if slot_logp.dim() == 4:
        return slot_logp.gather(1, skel_ids[..., None, None].expand(-1, -1, *slot_logp.shape[2:]))
    return slot_logp[:, None].expand(-1, skel_ids.shape[1], -1, -1)


def assignment_logp(skel_logp, slot_logp, used, skel_ids, slot_ids) -> torch.Tensor:
    """Differentiable log-probability of given joint assignments: ``[B, k]``."""

    per_slot = candidate_laws(slot_logp, skel_ids).gather(3, slot_ids[..., None]).squeeze(-1)   # [B, k, S]
    mask = used.to(slot_logp.device)[skel_ids]
    # where(), not a product: an unused slot may hold an off-vocabulary id (-inf), and -inf * 0 is NaN
    return skel_logp.gather(1, skel_ids) + torch.where(mask, per_slot, 0.0).sum(-1)


__all__ = ["B_MAX", "Inventory", "N_SLOTS", "candidate_laws", "PB_MAX", "PO_MAX", "PART_FILTER_VALUES", "R_MAX", "SLOT_SIZES",
           "SET_FUNCTIONS", "SkelNode", "Skeleton", "V_MAX", "assignment_logp", "build_inventory", "filter_slot",
           "inventory_from_cache", "key_slot", "load_inventory", "parse_skeleton", "part_filter_slot", "relate_slot", "role_slot",
           "save_inventory", "skeleton_key", "slot_value_mask", "top_k_assignments"]

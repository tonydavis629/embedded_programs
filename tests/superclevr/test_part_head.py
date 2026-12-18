import torch

from embedded_programs.superclevr.program.belief_executor import execute_belief
from embedded_programs.superclevr.program.part_belief import default_part_space
from embedded_programs.superclevr.program.program_inventory import Inventory, skeleton_key
from embedded_programs.superclevr.program.programs import parse
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, SceneBelief
from embedded_programs.superclevr.data.dataset import ANSWER_INDEX
from embedded_programs.superclevr.reader.part_head import PartReadHead, gather_object_tokens

PART_SPACE = default_part_space(DEFAULT_SPACE)
H = 48


def _head():
    torch.manual_seed(0)
    return PartReadHead(PART_SPACE, hidden=H, dim=32, n_layers=1)


def test_part_head_laws_respect_the_shape_universe_and_padding():
    head = _head().eval()
    tokens, pos, mask = torch.randn(2, 12, H), torch.rand(2, 12, 2), torch.ones(2, 12)
    mask[1, 4:] = 0
    shapes = torch.tensor([PART_SPACE.universe.index(next(u for u in PART_SPACE.universe if u[0] == "sedan")),
                           PART_SPACE.universe.index(next(u for u in PART_SPACE.universe if u[0] == "jet"))])
    law = head(tokens, pos, mask, shapes)
    assert torch.allclose(law.sum(-1), torch.ones(2, len(PART_SPACE.names)), atol=1e-5)
    hood = PART_SPACE.names.index("hood")
    assert law[1, hood, 0] == 1.0                                   # a jet has no hood: inherited, ignored
    assert law[0, hood, 0] < 1.0
    tokens2 = tokens.clone()
    tokens2[1, 4:] += 50
    assert torch.allclose(head(tokens2, pos, mask, shapes)[1], law[1], atol=1e-5)


def test_answer_loss_reaches_the_part_head_through_the_executor():
    head = _head()
    program = parse(["scene", "filter_shape=sedan", "unique", "part_of=hood", "query_pcolor"])
    inventory = Inventory([skeleton_key(program)], [1])
    skeleton_id, slots = inventory.encode(program)
    tokens, pos, mask = torch.randn(1, 12, H), torch.rand(1, 12, 2), torch.ones(1, 12)
    sedan = next(i for i, (s, _) in enumerate(PART_SPACE.universe) if s == "sedan")
    parts = head(tokens, pos, mask, torch.tensor([sedan]))[None]     # [1, K=1, NPART, S]
    presence = torch.ones(1, 1)
    attrs = torch.zeros(1, 1, DEFAULT_SPACE.n_combos)
    attrs[0, 0, DEFAULT_SPACE.combo_index({"color": "red", "material": "metal", "size": "large", "shape": "sedan"})] = 1
    scene = SceneBelief(presence, attrs, torch.zeros(1, 1, 1, 4), parts)
    law = execute_belief(inventory.skeletons[skeleton_id], torch.tensor([slots]), scene.state(), scene.rel,
                         DEFAULT_SPACE, scene.parts, PART_SPACE)
    (-law.mass[0, ANSWER_INDEX["blue"]].log()).backward()
    assert head.part.weight.grad.abs().sum() > 0 and head.out.weight.grad.abs().sum() > 0
    assert law.mass[0, ANSWER_INDEX["red"]] > law.mass[0, ANSWER_INDEX["blue"]]   # inherited red body dominates at init


def test_gather_object_tokens_pads_and_truncates():
    cache = {"tokens": torch.arange(10.0)[:, None].expand(10, 3).clone(), "positions": torch.rand(10, 2),
             "index": {7: [(0, 4), (4, 4), (4, 10)]}}
    tokens, positions, mask = gather_object_tokens(cache, [(7, 0), (7, 1), (7, 2)], "cpu", max_tokens=5)
    assert tokens.shape == (3, 5, 3) and mask.sum(1).tolist() == [4, 0, 5]
    assert tokens[2, :, 0].tolist() == [4, 5, 6, 7, 8]

import pytest

from embedded_programs.superclevr.program.executor import execute
from embedded_programs.superclevr.program.programs import parse
from embedded_programs.superclevr.data.parts import (
    PART_KEYS, PART_ROLES, PARTS_BY_SHAPE, object_parts, part_display, part_key, part_role)

SCENE = {
    "objects": [
        {"color": "red", "shape": "truck", "size": "large", "material": "metal",
         "parts": {"front_left_wheel": {"color": "blue", "material": "rubber", "size": "small"},
                   "trunk": {"color": "green", "material": "metal", "size": "small"}}},
        {"color": "blue", "shape": "road", "size": "small", "material": "rubber",
         "parts": {"wheel_front": {"color": "red", "material": "metal", "size": "large"}}},
        {"color": "red", "shape": "jet", "size": "small", "material": "rubber", "parts": {}},
    ],
    "relationships": {"left": [[], [0], [0, 1]], "right": [[1, 2], [2], []], "front": [[], [], []], "behind": [[], [], []]},
}


def test_part_universe_and_display_names():
    assert len(PARTS_BY_SHAPE) == 21 and all(len(set(map(part_key, ps))) == len(ps) for ps in PARTS_BY_SHAPE.values())
    assert part_display("wheel_back_left") == "back left wheel" == part_display("back_left_wheel")
    assert part_role("front_left_wheel") == part_role("wheel_front") == "wheel" and "wheel" in PART_ROLES
    assert "front left wheel" in PART_KEYS


def test_uncolored_parts_inherit_the_body():
    parts = object_parts(SCENE["objects"][0])
    assert parts["front_left_wheel"]["color"] == "blue" and parts["back_left_wheel"]["color"] == "red"
    assert parts["hood"] == {"color": "red", "material": "metal", "size": "large"}
    assert set(parts) == set(PARTS_BY_SHAPE["truck"])


def test_part_programs_execute():
    run = lambda *tokens: execute(parse(tokens), SCENE)  # noqa: E731
    assert run("scene", "filter_shape=truck", "unique", "part_of=front left wheel", "query_pcolor") == "blue"
    assert run("scene", "filter_shape=truck", "unique", "part_of=hood", "query_pmaterial") == "metal"  # inherited
    # red wheels: the truck (back wheels are body-red), the road bike (colored), the jet (body-red)
    assert run("scene", "parts_role=wheel", "filter_pcolor=red", "owners", "count") == "3"
    assert run("scene", "parts_role=wheel", "filter_pcolor=blue", "owners", "count") == "2"   # truck, road bike
    assert run("scene", "filter_size=small", "parts_role=part", "filter_pcolor=green", "owners", "exist") == "no"
    assert run("scene", "parts_role=trunk", "filter_pcolor=green", "owners", "unique", "query_shape") == "truck"
    with pytest.raises(ValueError):                                       # a jet has no trunk
        run("scene", "filter_shape=jet", "unique", "part_of=trunk", "query_pcolor")

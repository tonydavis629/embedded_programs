"""Super-CLEVR parts: the part universe of each shape, roles, display names, and part attributes.

Every rendered object of a given shape has the same fixed set of parts (``PARTS_BY_SHAPE``,
derived once from the per-part masks of all 30,000 scenes). Three parts per object are given
their own color, material and size in the scene file; every other part inherits the body's.
Questions name a part either by its fine name ("front left wheel") or by its role ("wheel").
"""

from __future__ import annotations

from functools import cache

PARTS_BY_SHAPE: dict[str, tuple[str, ...]] = {k: tuple(v) for k, v in {
    "airliner": ["door_left_s", "door_right_s", "engine_left", "engine_right", "fin", "propeller", "tailplane_left", "tailplane_right", "wheel_back_left", "wheel_back_right", "wheel_front", "wing_left", "wing_right"],
    "articulated": ["bumper_back", "door_back_right", "door_front_right", "door_mid_right", "head_light_left", "head_light_right", "license_plate_back", "license_plate_front", "mirror_left", "mirror_right", "roof", "tail_light_left", "tail_light_right", "trunk", "wheel_back_left", "wheel_back_right", "wheel_front_left", "wheel_front_right"],
    "biplane": ["fin", "propeller", "tailplane_left", "tailplane_right", "wheel_front", "wing_left", "wing_right"],
    "chopper": ["drive_chain", "engine", "exhaust_right_s", "fender_back", "fender_front", "footrest_left_s", "footrest_right_s", "fork", "gas_tank", "handle_left", "handle_right", "headlight_center", "mirror_left", "mirror_right", "panel", "seat", "taillight_center", "wheel_back", "wheel_front", "windscreen"],
    "cruiser": ["cover_back", "cover_front", "drive_chain", "exhaust_left_s", "exhaust_right_s", "fender_back", "fender_front", "footrest_left_s", "footrest_right_s", "fork", "gas_tank", "handle_left", "handle_right", "headlight_center", "headlight_left", "headlight_right", "license_plate", "mirror_left", "mirror_right", "panel", "seat", "taillight_left", "taillight_right", "wheel_back", "wheel_front", "windscreen"],
    "dirtbike": ["cover_back", "cover_front", "drive_chain", "engine", "exhaust_right_s", "fender_front", "footrest_left_s", "footrest_right_s", "fork", "gas_tank", "handle_left", "handle_right", "panel", "seat", "wheel_back", "wheel_front"],
    "double": ["bumper_back", "bumper_front", "door_front_left", "door_front_right", "door_mid_left", "door_mid_right", "head_light_left", "head_light_right", "license_plate_back", "license_plate_front", "mirror_left", "mirror_right", "roof", "tail_light_left", "tail_light_right", "trunk", "wheel_back_left", "wheel_back_right", "wheel_front_left", "wheel_front_right"],
    "fighter": ["engine_left", "engine_right", "fin", "tailplane_left", "tailplane_right", "wing_left", "wing_right"],
    "jet": ["door_left_s", "engine_left", "engine_right", "fin", "propeller", "tailplane_left", "tailplane_right", "wheel_back_left", "wheel_back_right", "wheel_front", "wing_left", "wing_right"],
    "minivan": ["back_bumper", "back_left_door", "back_left_wheel", "back_license_plate", "back_right_door", "back_right_wheel", "front_bumper", "front_left_door", "front_left_wheel", "front_license_plate", "front_right_door", "front_right_wheel", "hood", "left_head_light", "left_mirror", "left_tail_light", "right_head_light", "right_mirror", "right_tail_light", "roof", "trunk"],
    "mountain": ["brake_system", "crank_arm_left", "crank_arm_right", "drive_chain", "fork", "handle_left", "handle_right", "pedal_left", "pedal_right", "saddle", "wheel_back", "wheel_front"],
    "regular": ["bumper_back", "bumper_front", "door_back_right", "door_front_right", "door_mid_right", "head_light_left", "head_light_right", "license_plate_back", "license_plate_front", "mirror_left", "mirror_right", "roof", "tail_light_left", "tail_light_right", "trunk", "wheel_back_left", "wheel_back_right", "wheel_front_left", "wheel_front_right"],
    "road": ["brake_system", "crank_arm_left", "crank_arm_right", "drive_chain", "fork", "handle_left", "handle_right", "pedal_left", "pedal_right", "saddle", "wheel_back", "wheel_front"],
    "school": ["bumper_back", "bumper_front", "door_front_right", "door_mid_left", "head_light_left", "head_light_right", "license_plate_back", "license_plate_front", "mirror_left", "mirror_right", "roof", "tail_light_left", "tail_light_right", "wheel_back_left", "wheel_back_right", "wheel_front_left", "wheel_front_right"],
    "scooter": ["cover_back", "cover_front", "drive_chain", "engine", "exhaust_left_s", "fender_back", "fork", "handle_left", "handle_right", "headlight_center", "mirror_left", "mirror_right", "panel", "seat", "taillight_center", "wheel_back", "wheel_front"],
    "sedan": ["back_bumper", "back_left_door", "back_left_wheel", "back_license_plate", "back_right_door", "back_right_wheel", "front_bumper", "front_left_door", "front_left_wheel", "front_license_plate", "front_right_door", "front_right_wheel", "hood", "left_head_light", "left_mirror", "left_tail_light", "right_head_light", "right_mirror", "right_tail_light", "roof", "trunk"],
    "suv": ["back_bumper", "back_left_door", "back_left_wheel", "back_right_door", "back_right_wheel", "front_bumper", "front_left_door", "front_left_wheel", "front_right_door", "front_right_wheel", "hood", "left_head_light", "left_mirror", "left_tail_light", "right_head_light", "right_mirror", "right_tail_light", "roof", "trunk"],
    "tandem": ["fender_back", "fender_front", "fork", "rearlight", "wheel_back", "wheel_front"],
    "truck": ["back_bumper", "back_left_wheel", "back_right_wheel", "front_bumper", "front_left_door", "front_left_wheel", "front_license_plate", "front_right_door", "front_right_wheel", "hood", "left_head_light", "left_mirror", "left_tail_light", "right_head_light", "right_mirror", "right_tail_light", "roof", "trunk"],
    "utility": ["brake_system", "carrier", "crank_arm_left", "crank_arm_right", "drive_chain", "fender_back", "fender_front", "fork", "handle_left", "handle_right", "pedal_left", "pedal_right", "saddle", "side_stand", "wheel_back", "wheel_front"],
    "wagon": ["back_bumper", "back_left_door", "back_left_wheel", "back_license_plate", "back_right_door", "back_right_wheel", "front_bumper", "front_left_door", "front_left_wheel", "front_license_plate", "front_right_door", "front_right_wheel", "hood", "left_head_light", "left_mirror", "left_tail_light", "right_head_light", "right_mirror", "right_tail_light", "roof", "trunk"],
}.items()}
PART_NAMES: tuple[str, ...] = tuple(sorted({p for parts in PARTS_BY_SHAPE.values() for p in parts}))

_ROLE_RULES = (("wheel", "wheel"), ("door", "door"), ("bumper", "bumper"), ("license_plate", "license plate"),
               ("head_light", "headlight"), ("headlight", "headlight"), ("tail_light", "taillight"),
               ("taillight", "taillight"), ("rearlight", "taillight"), ("mirror", "mirror"), ("roof", "roof"),
               ("hood", "hood"), ("trunk", "trunk"), ("fender", "fender"), ("fork", "fork"), ("handle", "handle"),
               ("pedal", "pedal"), ("crank_arm", "crank arm"), ("saddle", "seat"), ("seat", "seat"),
               ("drive_chain", "chain"), ("brake_system", "brake"), ("carrier", "carrier"), ("side_stand", "stand"),
               ("cover", "cover"), ("engine", "engine"), ("exhaust", "exhaust"), ("footrest", "footrest"),
               ("gas_tank", "gas tank"), ("panel", "panel"), ("fin", "fin"), ("wing", "wing"),
               ("tailplane", "tailplane"), ("propeller", "propeller"), ("windscreen", "windscreen"))
_QUALIFIERS = ("front", "back", "mid", "left", "right", "center")


def part_role(name: str) -> str:
    return next(role for key, role in _ROLE_RULES if key in name)


PART_ROLES: tuple[str, ...] = tuple(sorted({part_role(p) for p in PART_NAMES}))
PART_ATTRIBUTES = ("color", "material", "size")


@cache
def part_display(name: str) -> str:
    """``wheel_back_left`` -> ``back left wheel``; ``brake_system`` -> ``brake system``."""
    words = name.removesuffix("_s").split("_")
    qualifiers = [w for w in words if w in _QUALIFIERS]
    role = " ".join(w for w in words if w not in _QUALIFIERS)
    role = {"head light": "headlight", "tail light": "taillight", "rearlight": "rear light"}.get(role, role)
    order = {q: i for i, q in enumerate(("front", "back", "mid", "center", "left", "right"))}
    return " ".join(sorted(qualifiers, key=order.get) + [role])


# Questions name a part by its display text; shapes spell the same part differently
# (``wheel_front_left`` and ``front_left_wheel``), so the display text is the part's identity.
PART_KEYS: tuple[str, ...] = tuple(sorted({part_display(p) for p in PART_NAMES}))


def part_key(name: str) -> str:
    return part_display(name)


def object_parts(obj: dict) -> dict[str, dict[str, str]]:
    """Every part of the object with its attributes: the scene's own entries for the colored
    parts, the body's attributes for the rest. Colored entries outside the shape's part list are
    not rendered and are dropped (0.05% of entries)."""
    body = {a: obj[a] for a in PART_ATTRIBUTES}
    colored = obj.get("parts", {})
    return {p: dict(colored[p]) if p in colored else body for p in PARTS_BY_SHAPE[obj["shape"]]}


__all__ = ["PARTS_BY_SHAPE", "PART_ATTRIBUTES", "PART_KEYS", "PART_NAMES", "PART_ROLES", "object_parts",
           "part_display", "part_key", "part_role"]

"""Canonical typed CLEVR programs and a reversible postfix token format."""

from dataclasses import dataclass
from typing import Any, NamedTuple, Sequence


OBJECT_SET = "ObjectSet"
OBJECT = "Object"
PART_SET = "PartSet"
PART = "Part"
INT = "Int"
BOOL = "Bool"
ATTR = "Attr"


class ProgramError(ValueError):
    """A malformed or ill-typed CLEVR program."""


class Node(NamedTuple):
    """One canonical node; inputs refer to earlier nodes by index."""

    function: str
    value: str | None
    inputs: tuple[int, ...]


Program = tuple[Node, ...]


@dataclass(frozen=True)
class FunctionSpec:
    inputs: tuple[str, ...]
    output: str
    takes_value: bool = False


FUNCTIONS: dict[str, FunctionSpec] = {
    "scene": FunctionSpec((), OBJECT_SET),
    "unique": FunctionSpec((OBJECT_SET,), OBJECT),
    "count": FunctionSpec((OBJECT_SET,), INT),
    "exist": FunctionSpec((OBJECT_SET,), BOOL),
    "relate": FunctionSpec((OBJECT,), OBJECT_SET, True),
    "union": FunctionSpec((OBJECT_SET, OBJECT_SET), OBJECT_SET),
    "intersect": FunctionSpec((OBJECT_SET, OBJECT_SET), OBJECT_SET),
    "equal_integer": FunctionSpec((INT, INT), BOOL),
    "less_than": FunctionSpec((INT, INT), BOOL),
    "greater_than": FunctionSpec((INT, INT), BOOL),
}
for _attribute in ("color", "shape", "size", "material"):
    FUNCTIONS[f"filter_{_attribute}"] = FunctionSpec((OBJECT_SET,), OBJECT_SET, True)
    FUNCTIONS[f"query_{_attribute}"] = FunctionSpec((OBJECT,), ATTR)
    FUNCTIONS[f"same_{_attribute}"] = FunctionSpec((OBJECT,), OBJECT_SET)
    FUNCTIONS[f"equal_{_attribute}"] = FunctionSpec((ATTR, ATTR), BOOL)
# Super-CLEVR parts (see ``superclevr_parts``): a part set is every part of a role on every object
# of a set; ``owners`` returns the objects with at least one part left in the set; ``part_of``
# names one part of one object (invalid if the object's shape lacks it, like ``unique``).
FUNCTIONS["parts_role"] = FunctionSpec((OBJECT_SET,), PART_SET, True)
FUNCTIONS["owners"] = FunctionSpec((PART_SET,), OBJECT_SET)
FUNCTIONS["part_of"] = FunctionSpec((OBJECT,), PART, True)
for _attribute in ("color", "size", "material"):
    FUNCTIONS[f"filter_p{_attribute}"] = FunctionSpec((PART_SET,), PART_SET, True)
    FUNCTIONS[f"query_p{_attribute}"] = FunctionSpec((PART,), ATTR)


# Super-CLEVR vehicles: filters may name a coarse category, objects always carry a fine shape.
SHAPE_CATEGORIES = {
    "aeroplane": ("airliner", "biplane", "fighter", "jet"),
    "bicycle": ("mountain", "road", "tandem", "utility"),
    "bus": ("articulated", "double", "regular", "school"),
    "car": ("minivan", "sedan", "suv", "truck", "wagon"),
    "motorbike": ("chopper", "cruiser", "dirtbike", "scooter"),
}
SUPERCLEVR_SHAPES = tuple(sorted(s for members in SHAPE_CATEGORIES.values() for s in members))

# Values an object can have. CLEVR and Super-CLEVR share colors, sizes, and materials.
ATTRIBUTE_VALUES = {
    "color": ("blue", "brown", "cyan", "gray", "green", "purple", "red", "yellow"),
    "shape": ("cube", "cylinder", "sphere", *SUPERCLEVR_SHAPES),
    "size": ("large", "small"),
    "material": ("metal", "rubber"),
}
RELATIONS = ("behind", "front", "left", "right")
VALUE_DOMAINS = {
    **{f"filter_{name}": values for name, values in ATTRIBUTE_VALUES.items()},
    "relate": RELATIONS,
}
VALUE_DOMAINS["filter_shape"] = ATTRIBUTE_VALUES["shape"] + tuple(SHAPE_CATEGORIES)
from embedded_programs.superclevr.data.parts import PART_KEYS, PART_ROLES
ANY_ROLE = "part"
VALUE_DOMAINS["parts_role"] = (ANY_ROLE, *PART_ROLES)
VALUE_DOMAINS["part_of"] = PART_KEYS
for _attribute in ("color", "size", "material"):
    VALUE_DOMAINS[f"filter_p{_attribute}"] = ATTRIBUTE_VALUES[_attribute]


def attribute_matches(attribute: str, value: str, actual: str) -> bool:
    """The one filter test: a coarse shape matches its members; everything else is equality."""

    if attribute == "shape" and value in SHAPE_CATEGORIES:
        return actual in SHAPE_CATEGORIES[value]
    return actual == value


def normalize_node(raw: dict[str, Any]) -> Node:
    """Normalize the field aliases used by CLEVR and CLOSURE."""

    function = raw.get("function", raw.get("type"))
    values = raw.get("value_inputs", raw.get("side_inputs", ()))
    if function is None:
        raise ProgramError("node has no function/type")
    if len(values) > 1:
        raise ProgramError(f"{function} has more than one value")
    return Node(function, str(values[0]) if values else None, tuple(raw.get("inputs", ())))


def normalize_program(raw: Sequence[dict[str, Any] | Node]) -> Program:
    """Convert JSON nodes to a canonical postfix tree.

    Source programs are DAGs in some CLEVR families because filters can share a
    ``scene`` node. Canonical programs expand that sharing so typed arity alone
    is sufficient to parse the token stream back without pointer tokens.
    """

    source = tuple(node if isinstance(node, Node) else normalize_node(node) for node in raw)
    if not source:
        return ()
    result: list[Node] = []

    def emit(source_index: int) -> int:
        node = source[source_index]
        inputs = tuple(emit(index) for index in node.inputs)
        result.append(Node(node.function, node.value, inputs))
        return len(result) - 1

    emit(len(source) - 1)
    return tuple(result)


def validate(program: Program) -> str:
    """Validate arity, values, references, and input/output types."""

    if not program:
        raise ProgramError("empty program")
    output_types: list[str] = []
    use_counts = [0] * len(program)
    for index, node in enumerate(program):
        if node.function not in FUNCTIONS:
            raise ProgramError(f"unknown function {node.function}")
        spec = FUNCTIONS[node.function]
        if len(node.inputs) != len(spec.inputs):
            raise ProgramError(f"{node.function} expects {len(spec.inputs)} inputs")
        if spec.takes_value != (node.value is not None):
            raise ProgramError(f"wrong value arity for {node.function}")
        if node.value is not None and node.value not in VALUE_DOMAINS[node.function]:
            raise ProgramError(f"invalid value {node.value} for {node.function}")
        for position, (source, wanted) in enumerate(zip(node.inputs, spec.inputs)):
            if source < 0 or source >= index:
                raise ProgramError(f"node {index} has non-prior input {source}")
            use_counts[source] += 1
            actual = output_types[source]
            if actual != wanted:
                raise ProgramError(
                    f"node {index} input type {actual} at {position}; expected {wanted}"
                )
        output_types.append(spec.output)
    if any(count != 1 for count in use_counts[:-1]) or use_counts[-1] != 0:
        raise ProgramError("program must be one tree in postfix order")
    return output_types[-1]


def linearize(program: Program) -> tuple[str, ...]:
    """Serialize a program as one function[=value] token per postfix node."""

    validate(program)
    return tuple(
        node.function if node.value is None else f"{node.function}={node.value}"
        for node in program
    )


def parse(tokens: Sequence[str]) -> Program:
    """Parse the canonical postfix format using typed function arities."""

    nodes: list[Node] = []
    stack: list[int] = []
    for token in tokens:
        function, separator, value = token.partition("=")
        if function not in FUNCTIONS:
            raise ProgramError(f"unknown function {function}")
        arity = len(FUNCTIONS[function].inputs)
        if len(stack) < arity:
            raise ProgramError(f"not enough inputs for {function}")
        inputs = tuple(stack[-arity:]) if arity else ()
        if arity:
            del stack[-arity:]
        nodes.append(Node(function, value if separator else None, inputs))
        stack.append(len(nodes) - 1)
    if len(stack) != 1:
        raise ProgramError("tokens do not form one program")
    program = tuple(nodes)
    validate(program)
    return program

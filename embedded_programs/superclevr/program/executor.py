"""Exact discrete execution of typed CLEVR programs over scene graphs."""

from typing import Any

from embedded_programs.superclevr.program.programs import ANY_ROLE, Program, attribute_matches, validate
from embedded_programs.superclevr.data.dataset import format_answer
from embedded_programs.superclevr.data.parts import object_parts, part_key, part_role


def _attribute(function: str) -> str:
    return function.rsplit("_", 1)[1]


def execute_value(program: Program, scene: dict[str, Any]) -> int | bool | str:
    """Execute a program and return its native final value."""

    validate(program)
    objects = scene["objects"]
    values: list[Any] = []
    for node in program:
        args = [values[index] for index in node.inputs]
        function = node.function
        # parts: a part is (object index, part name); attributes come from ``object_parts``
        if function == "parts_role":
            result = frozenset(
                (i, part) for i in args[0] for part in object_parts(objects[i])
                if node.value == ANY_ROLE or part_role(part) == node.value
            )
        elif function.startswith("filter_p"):
            attribute = function.removeprefix("filter_p")
            result = frozenset(
                (i, part) for i, part in args[0] if object_parts(objects[i])[part][attribute] == node.value
            )
        elif function == "owners":
            result = frozenset(i for i, _ in args[0])
        elif function == "part_of":
            named = [part for part in object_parts(objects[args[0]]) if part_key(part) == node.value]
            if len(named) != 1:
                raise ValueError(f"part_of expected one {node.value}, got {len(named)}")
            result = (args[0], named[0])
        elif function.startswith("query_p"):
            i, part = args[0]
            result = object_parts(objects[i])[part][function.removeprefix("query_p")]
        elif function == "scene":
            result = frozenset(range(len(objects)))
        elif function.startswith("filter_"):
            attribute = _attribute(function)
            result = frozenset(
                i for i in args[0] if attribute_matches(attribute, node.value, objects[i][attribute])
            )
        elif function == "unique":
            if len(args[0]) != 1:
                raise ValueError(f"unique expected one object, got {len(args[0])}")
            result = next(iter(args[0]))
        elif function == "relate":
            result = frozenset(scene["relationships"][node.value][args[0]])
        elif function.startswith("same_"):
            attribute = _attribute(function)
            source = args[0]
            result = frozenset(
                i for i, obj in enumerate(objects)
                if i != source and obj[attribute] == objects[source][attribute]
            )
        elif function == "union":
            result = args[0] | args[1]
        elif function == "intersect":
            result = args[0] & args[1]
        elif function == "count":
            result = len(args[0])
        elif function == "exist":
            result = bool(args[0])
        elif function.startswith("query_"):
            result = objects[args[0]][_attribute(function)]
        elif function.startswith("equal_"):
            result = args[0] == args[1]
        elif function == "less_than":
            result = args[0] < args[1]
        elif function == "greater_than":
            result = args[0] > args[1]
        else:  # validate() makes this unreachable.
            raise AssertionError(function)
        values.append(result)
    return values[-1]


def execute(program: Program, scene: dict[str, Any]) -> str:
    """Execute and format the answer exactly as stored by CLEVR and Super-CLEVR."""

    return format_answer(execute_value(program, scene))


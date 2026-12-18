"""Question generation over Super-CLEVR scene graphs: part-level questions and deep relation chains.

Every question is built as a program first, executed on the gold scene graph for its answer, and
rendered to text from the same program, so the stored answer is exact by construction. Families:

  part_query      What color is the front left wheel of the large red truck?
  part_count      How many small vehicles have a blue wheel?
  part_exist      Is there a metallic bus with a green door?
  part_equal      Is the hood of the red sedan the same color as the roof of the small bus?
  part_compare    Are there more things with a red wheel than things with a metal door?
  deep_query      What size is the thing left of the bus that is behind the jet that is ...?   (3-5 hops)
  deep_count      How many things are in front of the sedan that is left of the ...?

A question is kept only if every ``unique`` and ``part_of`` in its program is legal. Part questions
record the queried part's mask area (the visibility knob) as analysis metadata.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from embedded_programs.superclevr.program.executor import execute
from embedded_programs.superclevr.program.programs import ANY_ROLE, RELATIONS, attribute_matches, parse
from embedded_programs.superclevr.data.dataset import SHAPE_CATEGORIES, format_answer
from embedded_programs.superclevr.data.parts import PART_ROLES, object_parts, part_key, part_role

SIZE_WORDS = {"large": ("large", "big"), "small": ("small", "tiny")}
MATERIAL_WORDS = {"metal": ("metal", "metallic", "shiny"), "rubber": ("rubber", "matte")}
CATEGORY_WORDS = {"car": ("car",), "bus": ("bus",), "bicycle": ("bicycle", "bike"),
                  "motorbike": ("motorbike", "motorcycle"), "aeroplane": ("aeroplane", "airplane", "plane")}
GENERIC_WORDS = ("thing", "object", "vehicle")
RELATION_WORDS = {"left": ("left of", "to the left of"), "right": ("right of", "to the right of"),
                  "front": ("in front of",), "behind": ("behind",)}
ATTRIBUTE_QUESTION = {"color": "What color is", "material": "What material is", "size": "What size is"}
CATEGORY_OF = {fine: category for category, fines in SHAPE_CATEGORIES.items() for fine in fines}


def plural(noun: str) -> str:
    return noun + ("es" if noun.endswith("s") else "s")


@dataclass
class Desc:
    """A noun phrase and the filter tokens that select the same objects."""

    words: list[str] = field(default_factory=list)      # adjectives in CLEVR order, then the noun
    filters: list[str] = field(default_factory=list)    # e.g. ["filter_size=large", "filter_shape=car"]

    @property
    def singular(self) -> str:
        return " ".join(self.words)

    @property
    def plural(self) -> str:
        return " ".join(self.words[:-1] + [plural(self.words[-1])])


def matches(obj: dict, filters: list[str]) -> bool:
    for token in filters:
        function, value = token.split("=", 1)
        if not attribute_matches(function.removeprefix("filter_"), value, obj[function.removeprefix("filter_")]):
            return False
    return True


def describe(objects: list[dict], target: int, rng: random.Random, candidates=None, exclude: str | None = None
             ) -> Desc | None:
    """A description of ``objects[target]`` that is unique among ``candidates`` (default: all).
    Picks the smallest random attribute subset that works; ``None`` if none does. ``exclude``
    keeps the queried attribute out of the description so the question cannot name its answer."""

    candidates = list(range(len(objects))) if candidates is None else list(candidates)
    obj = objects[target]
    options = []
    for attribute in ("size", "color", "material"):
        if attribute != exclude:
            options.append((attribute, obj[attribute], f"filter_{attribute}={obj[attribute]}"))
    if exclude != "shape":
        if rng.random() < 0.5:
            options.append(("shape", obj["shape"], f"filter_shape={obj['shape']}"))
        else:
            category = CATEGORY_OF[obj["shape"]]
            options.append(("shape", category, f"filter_shape={category}"))
    for size in range(0, len(options) + 1):
        subsets = [rng.sample(options, size) for _ in range(6)] if size else [[]]
        for subset in subsets:
            filters = [token for _, _, token in subset]
            if sum(matches(objects[c], filters) for c in candidates) == 1 and matches(obj, filters):
                return _render(subset, rng, filters)
    return None


def _render(subset, rng: random.Random, filters: list[str]) -> Desc:
    chosen = {attribute: value for attribute, value, _ in subset}
    words = []
    if "size" in chosen:
        words.append(rng.choice(SIZE_WORDS[chosen["size"]]))
    if "color" in chosen:
        words.append(chosen["color"])
    if "material" in chosen:
        words.append(rng.choice(MATERIAL_WORDS[chosen["material"]]))
    if "shape" in chosen:
        value = chosen["shape"]
        words.append(rng.choice(CATEGORY_WORDS[value]) if value in CATEGORY_WORDS else format_answer(value))
    else:
        words.append(rng.choice(GENERIC_WORDS))
    order = {"size": 0, "color": 1, "material": 2, "shape": 3}
    filters = sorted(filters, key=lambda t: order[t.split("=")[0].removeprefix("filter_")])
    return Desc(words, filters)


def set_description(objects: list[dict], rng: random.Random) -> Desc:
    """A possibly non-unique description of a subset, for count/exist questions."""

    obj = rng.choice(objects)
    options = [("size", obj["size"]), ("color", obj["color"]), ("material", obj["material"]),
               ("shape", CATEGORY_OF[obj["shape"]] if rng.random() < 0.7 else obj["shape"])]
    subset = rng.sample(options, rng.choice([0, 0, 1, 1, 2]))
    subset = [(a, v, f"filter_{a}={v}") for a, v in subset]
    return _render(subset, rng, [t for _, _, t in subset])


def part_phrase(attribute: str, value: str, role: str, rng: random.Random) -> str:
    word = value if attribute == "color" else rng.choice((MATERIAL_WORDS if attribute == "material" else SIZE_WORDS)[value])
    noun = "part" if role == ANY_ROLE else role
    article = "an" if word[0] in "aeiou" else "a"
    return f"{article} {word} {noun}"


def unique_object(objects, rng, hops: int = 0, relationships=None, exclude: str | None = None,
                  target: int | None = None) -> tuple[list[str], str, int] | None:
    """Program tokens and text for one uniquely described object, optionally at the end of a
    relation chain of ``hops`` hops. Returns ``(tokens, text, object index)``. ``exclude`` is
    kept out of the final object's description."""

    chain = [rng.randrange(len(objects)) if target is None else target]
    relations = []
    for _ in range(hops):           # walk backwards: pick an anchor that has the current object as a relatum
        options = [(r, j) for r in RELATIONS for j in range(len(objects)) if chain[-1] in relationships[r][j]]
        if not options:
            return None
        r, j = rng.choice(options)
        relations.append(r)
        chain.append(j)
    chain.reverse()
    relations.reverse()
    # chain[i+1] is relations[i] of chain[i]; the program starts at the anchor chain[0]
    desc = describe(objects, chain[0], rng, exclude=exclude if not relations else None)
    if desc is None:
        return None
    tokens = ["scene", *desc.filters, "unique"]
    texts = [desc.singular]
    for i, r in enumerate(relations):
        candidates = relationships[r][chain[i]]
        step = describe(objects, chain[i + 1], rng, candidates, exclude if i == len(relations) - 1 else None)
        if step is None:
            return None
        tokens += [f"relate={r}", *step.filters, "unique"]
        texts.append(step.singular)
    text = texts[-1]
    for i in range(len(relations) - 1, -1, -1):
        text = f"{text} that is {rng.choice(RELATION_WORDS[relations[i]])} the {texts[i]}"
    return tokens, text, chain[-1]


def part_query(scene, rng, hops=0):
    objects = scene["objects"]
    index = rng.randrange(len(objects))
    parts = object_parts(objects[index])
    colored = [p for p in parts if p in objects[index].get("parts", {})]
    pool = colored if colored and rng.random() < 0.7 else list(parts)
    part = rng.choice(pool)
    attribute = rng.choice(("color", "color", "material", "size"))
    # an inherited part has the body's attribute: never name that attribute in the description
    exclude = attribute if part not in colored else None
    picked = unique_object(objects, rng, hops, scene["relationships"], exclude=exclude, target=index)
    if picked is None:
        return None
    tokens, text, _ = picked
    tokens += [f"part_of={part_key(part)}", f"query_p{attribute}"]
    question = f"{ATTRIBUTE_QUESTION[attribute]} the {part_key(part)} of the {text}?"
    if attribute == "material" and rng.random() < 0.5:
        question = f"What is the {part_key(part)} of the {text} made of?"
    box = objects[index].get("part_boxes", {}).get(part)
    return tokens, question, {"part": part, "part_area": box[2] * box[3] if box else None,
                              "colored": part in colored, "hops": hops}


def _part_predicate(scene, rng):
    objects = scene["objects"]
    obj = rng.choice(objects)
    parts = object_parts(obj)
    part = rng.choice(list(parts))
    role = part_role(part) if rng.random() < 0.85 else ANY_ROLE
    attribute = rng.choice(("color", "color", "material", "size"))
    value = parts[part][attribute] if rng.random() < 0.7 else rng.choice(
        {"color": ("blue", "brown", "cyan", "gray", "green", "purple", "red", "yellow"),
         "material": ("metal", "rubber"), "size": ("large", "small")}[attribute])
    return [f"parts_role={role}", f"filter_p{attribute}={value}", "owners"], part_phrase(attribute, value, role, rng)


def part_count(scene, rng):
    desc = set_description(scene["objects"], rng)
    predicate, phrase = _part_predicate(scene, rng)
    tokens = ["scene", *desc.filters, *predicate, "count"]
    return tokens, f"How many {desc.plural} have {phrase}?", {}


def part_exist(scene, rng):
    desc = set_description(scene["objects"], rng)
    predicate, phrase = _part_predicate(scene, rng)
    tokens = ["scene", *desc.filters, *predicate, "exist"]
    text = (f"Is there a {desc.singular} with {phrase}?" if rng.random() < 0.5
            else f"Are there any {desc.plural} with {phrase}?")
    return tokens, text, {}


def part_equal(scene, rng):
    objects = scene["objects"]
    a, b = (unique_object(objects, rng, rng.choice([0, 0, 1]), scene["relationships"]) for _ in range(2))
    if a is None or b is None or a[2] == b[2]:
        return None
    attribute = rng.choice(("color", "material", "size"))
    parts = []
    for tokens, _, index in (a, b):
        options = list(object_parts(objects[index]))
        parts.append(rng.choice(options))
    tokens = [*a[0], f"part_of={part_key(parts[0])}", f"query_p{attribute}",
              *b[0], f"part_of={part_key(parts[1])}", f"query_p{attribute}", f"equal_{attribute}"]
    text = (f"Is the {part_key(parts[0])} of the {a[1]} the same {attribute} as the "
            f"{part_key(parts[1])} of the {b[1]}?")
    return tokens, text, {"attribute": attribute}


def part_compare(scene, rng):
    descs = [set_description(scene["objects"], rng) for _ in range(2)]
    predicates = [_part_predicate(scene, rng) for _ in range(2)]
    comparison = rng.choice(("less_than", "greater_than", "equal_integer"))
    tokens = ["scene", *descs[0].filters, *predicates[0][0], "count",
              "scene", *descs[1].filters, *predicates[1][0], "count", comparison]
    left, right = (f"{d.plural} with {p[1]}" for d, p in zip(descs, predicates))
    text = {"less_than": f"Are there fewer {left} than {right}?",
            "greater_than": f"Are there more {left} than {right}?",
            "equal_integer": f"Are there the same number of {left} and {right}?"}[comparison]
    return tokens, text, {}


def deep_query(scene, rng, hops):
    attribute = rng.choice(("color", "material", "size", "shape"))
    picked = unique_object(scene["objects"], rng, hops, scene["relationships"], exclude=attribute)
    if picked is None:
        return None
    tokens, text, _ = picked
    question = {"color": f"What color is the {text}?", "material": f"What is the {text} made of?",
                "size": f"What size is the {text}?", "shape": f"What kind of vehicle is the {text}?"}[attribute]
    return tokens + [f"query_{attribute}"], question, {"hops": hops}


def deep_count(scene, rng, hops):
    """How many <set> are <rel> the <chain of hops-1 hops>?"""
    picked = unique_object(scene["objects"], rng, hops - 1, scene["relationships"])
    if picked is None:
        return None
    tokens, text, _ = picked
    relation = rng.choice(RELATIONS)
    desc = set_description(scene["objects"], rng)
    tokens += [f"relate={relation}", *desc.filters, "count"]
    return tokens, f"How many {desc.plural} are {rng.choice(RELATION_WORDS[relation])} the {text}?", {"hops": hops}


FAMILIES = {
    "part_query": lambda scene, rng: part_query(scene, rng, hops=rng.choice([0, 0, 1])),
    "part_count": part_count,
    "part_exist": part_exist,
    "part_equal": part_equal,
    "part_compare": part_compare,
    "deep_query": lambda scene, rng: deep_query(scene, rng, hops=rng.choice([3, 4, 5])),
    "deep_count": lambda scene, rng: deep_count(scene, rng, hops=rng.choice([3, 4, 5])),
}


def generate(scene: dict, family: str, rng: random.Random, tries: int = 20) -> dict | None:
    """One legal question of ``family`` for ``scene``, or ``None`` after ``tries`` attempts."""

    for _ in range(tries):
        built = FAMILIES[family](scene, rng)
        if built is None:
            continue
        tokens, text, meta = built
        program = parse(tokens)
        try:
            answer = execute(program, scene)
        except ValueError:
            continue
        return {"question": text, "answer": answer, "program": tokens, "template": family, "meta": meta}
    return None


__all__ = ["FAMILIES", "Desc", "describe", "generate", "unique_object"]

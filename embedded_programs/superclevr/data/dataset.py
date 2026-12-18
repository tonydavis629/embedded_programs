"""Super-CLEVR: vocabulary, the 46-way answer space, image splits, and cached loaders.

Super-CLEVR (Li et al., 2023) keeps CLEVR's 26 program functions and replaces the three
primitive shapes with 21 textured vehicles in 5 categories. A ``filter_shape`` may name a
category ("car") or a fine shape ("sedan"); objects and ``query_shape`` answers are always
fine. Eight fine shapes are written with a category suffix in the answers ("utility" ->
"utility bike"), so every answer goes through :func:`format_answer`.

Splits are by image: the public release has no split, and questions about one image must
not straddle train and eval.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from embedded_programs.superclevr.program.programs import ATTRIBUTE_VALUES, RELATIONS, SHAPE_CATEGORIES, SUPERCLEVR_SHAPES

DATA_ROOT = Path("data/raw/superclevr")
IMAGE_DIR = DATA_ROOT / "images/images"
QUESTIONS_PATH = DATA_ROOT / "superCLEVR_questions_30k.json"
SCENES_PATH = DATA_ROOT / "superCLEVR_scenes.json"
CACHE_ROOT = Path("data/superclevr/big_questions")
IMAGE_SIZE = (640, 480)
MAX_OBJECTS = 10

COLORS = ATTRIBUTE_VALUES["color"]
MATERIALS = ATTRIBUTE_VALUES["material"]
SIZES = ATTRIBUTE_VALUES["size"]
FINE_SHAPES = SUPERCLEVR_SHAPES
SHAPE_DISPLAY = {
    "mountain": "mountain bike", "road": "road bike", "tandem": "tandem bike",
    "utility": "utility bike", "articulated": "articulated bus", "double": "double bus",
    "regular": "regular bus", "school": "school bus",
}
JUNK_SHAPE = "addi"                      # an out-of-vocabulary filter value in 1,335 questions

# Object attributes in the order of the joint combo axis (8 x 2 x 2 x 21 = 672).
SCENE_ATTRIBUTES = {"color": COLORS, "material": MATERIALS, "size": SIZES, "shape": FINE_SHAPES}
# Filter slots inside one block, and the values each may take besides "any".
FILTER_ATTRIBUTES = ("size", "color", "material", "shape")
FILTER_VALUES = {"size": SIZES, "color": COLORS, "material": MATERIALS,
                 "shape": FINE_SHAPES + tuple(SHAPE_CATEGORIES)}


def format_answer(value) -> str:
    """Native executor value or stored answer -> the answer string (CLEVR values unchanged)."""

    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, int):
        return str(value)
    return SHAPE_DISPLAY.get(value, value)


ANSWER_VOCAB = ("no", "yes", *(str(i) for i in range(MAX_OBJECTS + 1)), *COLORS, *MATERIALS,
                *SIZES, *(format_answer(shape) for shape in FINE_SHAPES))
ANSWER_INDEX = {answer: index for index, answer in enumerate(ANSWER_VOCAB)}
ANSWER_TYPES = {"bool": slice(0, 2), "count": slice(2, 13), "color": slice(13, 21),
                "material": slice(21, 23), "size": slice(23, 25), "shape": slice(25, 46)}
assert len(ANSWER_VOCAB) == 46


def answer_index(value) -> int:
    return ANSWER_INDEX[format_answer(value)]


SPLITS = {"train": range(0, 24_000), "val": range(24_000, 27_000), "test": range(27_000, 30_000)}


def split_of(image_index: int) -> str:
    return next(name for name, indices in SPLITS.items() if image_index in indices)


# ---------------------------------------------------------------------------------------------
# raw data -> compact cache
# ---------------------------------------------------------------------------------------------
def load_raw_questions() -> list[dict]:
    with QUESTIONS_PATH.open() as f:
        return json.load(f)["questions"]


def load_raw_scenes() -> list[dict]:
    with SCENES_PATH.open() as f:
        return json.load(f)["scenes"]


def compact_scene(scene: dict) -> dict:
    """Keep what the executors, the generator, and the probes read: body attributes, the centre
    and box of every object, the colored parts with their attributes, and each rendered part's
    mask box (its pixel area is the visibility knob). Mask run-lengths are dropped."""

    objects = []
    for k, obj in enumerate(scene["objects"]):
        masks = scene["obj_mask_box"].get(str(k), {})
        objects.append({key: obj[key] for key in ("color", "shape", "size", "material")}
                       | {"pixel": obj["pixel_coords"][0][:2], "bbox": masks["obj"][0] if "obj" in masks else None,
                          "parts": obj.get("parts", {}),
                          "part_boxes": {p: box[0] for p, box in masks.items() if p not in ("obj", "info")}})
    return {"image_index": scene["image_index"], "objects": objects,
            "relationships": {name: scene["relationships"][name] for name in RELATIONS}}


def is_junk(question: dict) -> bool:
    return any(JUNK_SHAPE in node.get("value_inputs", ()) for node in question["program"])


def question_row(question: dict) -> dict:
    """The model-visible row. The answer is the only label; programs live elsewhere."""

    return {
        "question_index": question["question_index"],
        "image_index": question["image_index"],
        "question": question["question"],
        "answer": format_answer(question["answer"]),
        "answer_index": answer_index(question["answer"]),
        "template": question["template_filename"].removesuffix(".json"),
        "question_family_index": question["question_family_index"],
    }


def load_scenes() -> list[dict]:
    """Compact scenes, indexed by image_index."""

    with (CACHE_ROOT / "scenes.json").open() as f:
        return json.load(f)


def load_questions(split: str) -> list[dict]:
    with (CACHE_ROOT / f"questions_{split}.json").open() as f:
        return json.load(f)


def question_type(question: str) -> str:
    """count / exist / query / compare, read from the question text alone (for slicing).
    Agrees with the gold program's root on every Super-CLEVR question (checked in tests)."""

    main = question.lower().split(";")[-1].strip()
    if re.search(r"\b(how many|what number of)\b", main):
        return "count"
    if re.search(r"\b(same number|equal number|the number of)\b|\b(more|fewer)\b.*\bthan\b", main):
        return "compare"
    if re.search(r"\b(what|which)\b|how big", main):
        return "query"
    if re.match(r"(is there|are there|are any|is anything)\b", main):
        return "exist"
    return "compare" if "same" in main else "query"


def load_gold_programs(split: str) -> dict[int, list[str]]:
    """ANALYSIS AND REFERENCE-ARM SUPERVISION ONLY: question_index -> linearized program."""

    with (CACHE_ROOT / f"gold_programs_{split}.json").open() as f:
        return {int(key): value for key, value in json.load(f).items()}


__all__ = ["ANSWER_INDEX", "ANSWER_TYPES", "ANSWER_VOCAB", "CACHE_ROOT", "COLORS", "FILTER_ATTRIBUTES",
           "FILTER_VALUES", "FINE_SHAPES", "IMAGE_DIR", "MATERIALS", "MAX_OBJECTS", "SCENE_ATTRIBUTES",
           "SHAPE_CATEGORIES", "SHAPE_DISPLAY", "SIZES", "SPLITS", "answer_index", "compact_scene",
           "format_answer", "is_junk", "load_gold_programs", "load_questions", "load_raw_questions",
           "load_raw_scenes", "load_scenes", "question_row", "question_type", "split_of"]

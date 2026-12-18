"""CLOSURE coverage census against CLEVR training programs only."""

import argparse
import json
import pickle
from pathlib import Path
from typing import Iterable

from embedded_programs.superclevr.program.programs import Program, linearize, normalize_program


CLEVR_ROOT = Path("data/clevr/CLEVR_v1.0")
CLOSURE_ROOT = Path("data/closure")
CACHE_ROOT = Path("data/clevr/cache")
OUTPUT_PATH = CLOSURE_ROOT / "census_v1.json"
FAMILIES = (
    "and_mat_spa",
    "compare_mat",
    "compare_mat_spa",
    "embed_mat_spa",
    "embed_spa_mat",
    "or_mat",
    "or_mat_spa",
)
GRANULARITIES = ("function", "function_value", "edge", "hyperedge", "context2", "skeleton", "program")


def load_normalized(split: str) -> list[Program]:
    """Load normalized CLEVR programs, caching the expensive train conversion."""

    cache = CACHE_ROOT / f"CLEVR_{split}_programs_v1.pkl"
    if cache.exists():
        with cache.open("rb") as f:
            return pickle.load(f)
    source = CLEVR_ROOT / f"questions/CLEVR_{split}_questions.json"
    with source.open() as f:
        questions = json.load(f)["questions"]
    programs = [normalize_program(question["program"]) for question in questions]
    CACHE_ROOT.mkdir(parents=True, exist_ok=True)
    with cache.open("wb") as f:
        pickle.dump(programs, f, protocol=pickle.HIGHEST_PROTOCOL)
    return programs


def _load_closure(family: str) -> list[Program]:
    with (CLOSURE_ROOT / f"{family}_test.json").open() as f:
        questions = json.load(f)["questions"]
    return [normalize_program(question["program"]) for question in questions]


def pieces(program: Program, granularity: str) -> set[str]:
    """Return the named coverage pieces for one canonical program."""

    if granularity == "function":
        return {node.function for node in program}
    if granularity == "function_value":
        return set(linearize(program))
    if granularity == "edge":
        return {
            f"{node.function}->{program[source].function}"
            for node in program
            for source in node.inputs
        }
    if granularity == "hyperedge":
        # one rule application: a parent function with the ordered tuple of its children's functions
        return {
            node.function + "(" + ",".join(program[source].function for source in node.inputs) + ")"
            for node in program
        }
    if granularity == "context2":
        # a function conditioned on its parent and grandparent (degree-2 tree context)
        parent = {source: index for index, node in enumerate(program) for source in node.inputs}
        out = set()
        for index, node in enumerate(program):
            up = parent.get(index)
            up2 = parent.get(up) if up is not None else None
            out.add(f"{program[up2].function if up2 is not None else '^'}>"
                    f"{program[up].function if up is not None else '^'}>{node.function}")
        return out
    if granularity == "skeleton":
        return {" ".join(node.function for node in program)}
    if granularity == "program":
        return {" ".join(linearize(program))}
    raise ValueError(granularity)


def _inventory(programs: Iterable[Program]) -> dict[str, set[str]]:
    inventory = {name: set() for name in GRANULARITIES}
    for program in programs:
        for name in GRANULARITIES:
            inventory[name].update(pieces(program, name))
    return inventory


def _coverage(programs: list[Program], train: dict[str, set[str]]) -> tuple[dict[str, float], dict[str, int]]:
    covered: dict[str, int] = {}
    for name in GRANULARITIES:
        known = train[name]
        covered[name] = sum(pieces(program, name) <= known for program in programs)
    return ({name: covered[name] / len(programs) for name in GRANULARITIES}, covered)


def census(*, save: bool = True) -> dict:
    """Compute program-piece coverage for CLOSURE test and CLEVR val."""

    train_programs = load_normalized("train")
    train = _inventory(train_programs)
    evaluations = {"clevr_val": load_normalized("val")}
    evaluations.update({family: _load_closure(family) for family in FAMILIES})

    coverage: dict[str, dict[str, float]] = {}
    covered_counts: dict[str, dict[str, int]] = {}
    for name, programs in evaluations.items():
        coverage[name], covered_counts[name] = _coverage(programs, train)

    fully_covered = [name for name in GRANULARITIES if coverage["clevr_val"][name] == 1.0]
    control_finest = fully_covered[-1]
    uncovered = {
        family: sorted(
            set().union(*(pieces(program, control_finest) for program in evaluations[family]))
            - train[control_finest]
        )
        for family in FAMILIES
    }
    result = {
        "version": 1,
        "train_questions": len(train_programs),
        "families": list(FAMILIES),
        "granularities": list(GRANULARITIES),
        "test_questions": {name: len(programs) for name, programs in evaluations.items()},
        "coverage": coverage,
        "covered_counts": covered_counts,
        "clevr_val_finest_fully_covered": control_finest,
        "uncovered_pieces": uncovered,
    }
    if save:
        with OUTPUT_PATH.open("w") as f:
            json.dump(result, f, indent=2, sort_keys=True)
            f.write("\n")
    return result


def format_table(result: dict) -> str:
    """Format the census as a compact Markdown table."""

    header = "| family | " + " | ".join(GRANULARITIES) + " |"
    rule = "|---" * (len(GRANULARITIES) + 1) + "|"
    rows = [header, rule]
    for family in ("clevr_val", *FAMILIES):
        cells = [f"{result['coverage'][family][name]:.6f}" for name in GRANULARITIES]
        rows.append(f"| {family} | " + " | ".join(cells) + " |")
    return "\n".join(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()
    result = census(save=not args.no_save)
    print(format_table(result))
    finest = result["clevr_val_finest_fully_covered"]
    print(f"\nUncovered pieces at CLEVR val's finest fully covered granularity ({finest}):")
    for family in FAMILIES:
        print(f"{family}: {result['uncovered_pieces'][family]}")


if __name__ == "__main__":
    main()

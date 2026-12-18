"""GPT-backed SATBench condition phrasing for generated SAT records.

Production generation is source-anchored: a real SATBench row supplies the
scenario, variable mapping, and final question verbatim, while GPT translates
only the newly sampled CNF clauses into natural-language conditions.

The older two-pass SATBench prompt helpers remain for prompt-regression tests,
but dataset builders call the source-anchored entry points below.
"""
from __future__ import annotations

import asyncio
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from openai import AsyncOpenAI, OpenAI

from embedded_programs.sat.data._satbench import decode as _decode_var

_PROMPTS_PATH = Path(__file__).resolve().parent / "_satbench" / "gen_prompts.yaml"
GPT_MODEL = "gpt-5.4"


def _load_prompts() -> dict[str, Any]:
    with _PROMPTS_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


_PROMPTS = _load_prompts()


def _readable_from_clauses(clauses: list[list[int]], dims: tuple[int, ...]) -> str:
    """Render clauses as ``(x(0,1) ∨ ¬x(2,)) ∧ ...`` in SATBench's format."""
    def lit(l: int) -> str:
        idx = _decode_var(abs(l), list(dims))
        idx_str = ", ".join(str(i) for i in idx)
        if len(idx) == 1:
            idx_str += ","
        var = f"x({idx_str})"
        return var if l > 0 else f"¬{var}"

    parts = ["(" + " ∨ ".join(lit(l) for l in clause) + ")" for clause in clauses]
    return " ∧ ".join(parts)


@dataclass
class PhrasedRecord:
    scenario: str
    variable_mapping: str
    conditions: list[str]
    question: str
    readable: str


_SCENARIO_RE = re.compile(
    r"<scenario description>\s*(.*?)\s*<variable explanation>",
    re.DOTALL | re.IGNORECASE,
)
_MAPPING_RE = re.compile(r"<variable explanation>\s*(.*?)$", re.DOTALL | re.IGNORECASE)
_CONDITIONS_RE = re.compile(r"<conditions>\s*(.*?)\s*<final question>", re.DOTALL | re.IGNORECASE)
_QUESTION_RE = re.compile(r"<final question>\s*(.*?)$", re.DOTALL | re.IGNORECASE)


def _parse_scenario(text: str) -> tuple[str, str]:
    s = _SCENARIO_RE.search(text)
    m = _MAPPING_RE.search(text)
    if s and m:
        return s.group(1).strip(), m.group(1).strip()
    if m:
        scenario = text[: m.start()].replace("<scenario description>", "").strip()
        mapping = m.group(1).strip()
        if scenario and mapping:
            return scenario, mapping
    marker = re.search(r"\bLet\s+x\s*\(", text)
    if marker:
        scenario = text[: marker.start()].replace("<scenario description>", "").strip()
        mapping = text[marker.start() :].strip()
        if scenario and mapping:
            return scenario, mapping
    raise ValueError(f"could not parse scenario response: {text!r}")


def _parse_puzzle(text: str) -> tuple[list[str], str]:
    c = _CONDITIONS_RE.search(text)
    q = _QUESTION_RE.search(text)
    if not c or not q:
        raise ValueError(f"could not parse puzzle response: {text!r}")
    raw_conditions = c.group(1).strip()
    items: list[str] = []
    for line in raw_conditions.splitlines():
        line = line.strip()
        if not line:
            continue
        # Allow numbered lines like "1. ..." or "1) ..."
        line = re.sub(r"^\d+[\.)]\s*", "", line)
        items.append(line)
    return items, q.group(1).strip()


def _parse_conditions_only(text: str) -> list[str]:
    """Parse a source-anchored conditions-only response."""
    match = re.search(
        r"<conditions>\s*(.*?)(?:\s*<final question>.*)?$",
        text,
        re.DOTALL | re.IGNORECASE,
    )
    raw_conditions = match.group(1).strip() if match else text.strip()
    items: list[str] = []
    for line in raw_conditions.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.match(r"</?\s*(final question|question)\s*>", line, re.I):
            break
        line = re.sub(r"^\d+[\.)]\s*", "", line)
        if line:
            items.append(line)
    if not items:
        raise ValueError(f"could not parse source-anchored conditions response: {text!r}")
    return items


def _budget_instruction(token_budget: int | None) -> str:
    if not token_budget:
        return ""
    return (
        "\n\nKeep the final SATBench-style puzzle compact: target roughly "
        f"{max(40, int(token_budget))} words across scenario, variable mapping, "
        "conditions, and final question. Use short scenario prose and concise "
        "conditions."
    )


def _scenario_prompt(readable: str, token_budget: int | None = None) -> str:
    return _PROMPTS["scenario_mapping"]["system"].replace("{readable}", readable) + _budget_instruction(token_budget)


def _puzzle_prompt(readable: str, scenario: str, mapping: str, token_budget: int | None = None) -> str:
    header = _PROMPTS["puzzle_generation"]["system"].format(
        readable=readable,
        scenario=scenario,
        variable_mapping=mapping,
        # ``conditions`` and ``question`` are referenced by other prompt
        # templates inside the same yaml block; keep them empty for the
        # puzzle_generation prompt's f-string.
        conditions="",
        question="",
    )
    generation = _PROMPTS["generation"]["system"].format(
        readable=readable,
        scenario=scenario,
        variable_mapping=mapping,
    )
    return header.strip() + "\n\n" + generation + _budget_instruction(token_budget)


def _source_anchored_conditions_prompt(
    readable: str,
    *,
    source_scenario: str,
    source_variable_mapping: str,
    source_question: str,
    source_conditions: list[str] | tuple[str, ...],
    token_budget: int | None = None,
) -> str:
    """Prompt for only clause conditions while anchoring all other prose."""
    examples = "\n".join(str(condition).strip() for condition in source_conditions if str(condition).strip())
    if not examples:
        examples = "No source conditions were provided."
    return (
        "You are translating a CNF formula into SATBench-style natural-language conditions.\n\n"
        "Use the source SATBench row below as the exact surface anchor. Do not write a scenario. "
        "Do not rewrite the variable explanation. Do not write or revise the final question.\n\n"
        "<source scenario>\n"
        f"{source_scenario}\n\n"
        "<source variable explanation>\n"
        f"{source_variable_mapping}\n\n"
        "<source final question>\n"
        f"{source_question}\n\n"
        "<source condition style examples>\n"
        f"{examples}\n\n"
        "<new readable CNF formula>\n"
        f"{readable}\n\n"
        "Write exactly one numbered condition for each clause in the new formula, in order. "
        "Translate each disjunction directly using the source entities and wording style. "
        "Avoid implication phrasing, 'or both', 'or alternatively', and generic 'At least one of the following must hold' wording. "
        "Output only:\n"
        "<conditions>\n"
        "1. ...\n"
        "2. ..."
        + _budget_instruction(token_budget)
    )


def _consistency_prompt(phrased: PhrasedRecord) -> str:
    return _PROMPTS["consistency_check"]["system"].format(
        scenario=phrased.scenario,
        variable_mapping=phrased.variable_mapping,
        conditions="\n".join(
            f"{i + 1}. {condition.strip()}"
            for i, condition in enumerate(phrased.conditions)
        ),
        question=phrased.question,
        readable=phrased.readable,
    )


def phrase_record_sync(
    clauses: list[list[int]],
    n_vars: int,
    *,
    dims: tuple[int, ...] | None = None,
    client: OpenAI | None = None,
    model: str = GPT_MODEL,
    token_budget: int | None = None,
) -> PhrasedRecord:
    """One synchronous round-trip producing scenario + conditions for one CNF."""
    if dims is None:
        dims = (n_vars,)
    if client is None:
        client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or None)
    readable = _readable_from_clauses(clauses, dims)
    scenario_text = _chat_sync(client, model, _scenario_prompt(readable, token_budget))
    scenario, mapping = _parse_scenario(scenario_text)
    puzzle_text = _chat_sync(
        client, model, _puzzle_prompt(readable, scenario, mapping, token_budget)
    )
    conditions, question = _parse_puzzle(puzzle_text)
    if len(conditions) != len(clauses):
        raise ValueError(
            f"condition count mismatch: expected {len(clauses)}, got {len(conditions)}"
        )
    return PhrasedRecord(
        scenario=scenario,
        variable_mapping=mapping,
        conditions=conditions,
        question=question,
        readable=readable,
    )


def phrase_source_anchored_record_sync(
    clauses: list[list[int]],
    n_vars: int,
    *,
    dims: tuple[int, ...] | None = None,
    source_scenario: str,
    source_variable_mapping: str,
    source_question: str,
    source_conditions: list[str] | tuple[str, ...],
    client: OpenAI | None = None,
    model: str = GPT_MODEL,
    token_budget: int | None = None,
) -> PhrasedRecord:
    """Generate only conditions, copying source scenario/mapping/question."""
    if dims is None:
        dims = (n_vars,)
    if client is None:
        client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or None)
    readable = _readable_from_clauses(clauses, dims)
    text = _chat_sync(
        client,
        model,
        _source_anchored_conditions_prompt(
            readable,
            source_scenario=source_scenario,
            source_variable_mapping=source_variable_mapping,
            source_question=source_question,
            source_conditions=source_conditions,
            token_budget=token_budget,
        ),
    )
    conditions = _parse_conditions_only(text)
    if len(conditions) != len(clauses):
        raise ValueError(
            f"condition count mismatch: expected {len(clauses)}, got {len(conditions)}"
        )
    return PhrasedRecord(
        scenario=str(source_scenario),
        variable_mapping=str(source_variable_mapping),
        conditions=conditions,
        question=str(source_question),
        readable=readable,
    )


def _chat_sync(client: OpenAI, model: str, prompt: str) -> str:
    res = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.9,
    )
    return (res.choices[0].message.content or "").strip()


def _chat_sync_temperature(client: OpenAI, model: str, prompt: str, temperature: float) -> str:
    res = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return (res.choices[0].message.content or "").strip()


async def _chat_async(client: AsyncOpenAI, model: str, prompt: str) -> str:
    res = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.9,
    )
    return (res.choices[0].message.content or "").strip()


async def _chat_async_temperature(
    client: AsyncOpenAI,
    model: str,
    prompt: str,
    temperature: float,
) -> str:
    res = await client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return (res.choices[0].message.content or "").strip()


def check_record_consistency_sync(
    phrased: PhrasedRecord,
    *,
    client: OpenAI | None = None,
    model: str = GPT_MODEL,
) -> tuple[bool, str]:
    """Ask an independent model whether NL clauses match the readable CNF."""
    if client is None:
        client = OpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or None)
    try:
        text = _chat_sync_temperature(client, model, _consistency_prompt(phrased), 0.0)
    except Exception as exc:
        return False, f"consistency_api_error:{type(exc).__name__}"
    marker = text.strip().splitlines()[-1].strip() if text.strip() else ""
    if marker == "[CONSISTENT]":
        return True, "consistent"
    if marker == "[INCONSISTENT]":
        return False, "inconsistent"
    return False, "consistency_no_marker"


async def phrase_record_async(
    clauses: list[list[int]],
    n_vars: int,
    *,
    dims: tuple[int, ...] | None = None,
    client: AsyncOpenAI | None = None,
    model: str = GPT_MODEL,
    token_budget: int | None = None,
) -> PhrasedRecord:
    if dims is None:
        dims = (n_vars,)
    if client is None:
        client = AsyncOpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or None)
    readable = _readable_from_clauses(clauses, dims)
    scenario_text = await _chat_async(client, model, _scenario_prompt(readable, token_budget))
    scenario, mapping = _parse_scenario(scenario_text)
    puzzle_text = await _chat_async(
        client, model, _puzzle_prompt(readable, scenario, mapping, token_budget)
    )
    conditions, question = _parse_puzzle(puzzle_text)
    if len(conditions) != len(clauses):
        raise ValueError(
            f"condition count mismatch: expected {len(clauses)}, got {len(conditions)}"
        )
    return PhrasedRecord(
        scenario=scenario,
        variable_mapping=mapping,
        conditions=conditions,
        question=question,
        readable=readable,
    )


async def phrase_source_anchored_record_async(
    clauses: list[list[int]],
    n_vars: int,
    *,
    dims: tuple[int, ...] | None = None,
    source_scenario: str,
    source_variable_mapping: str,
    source_question: str,
    source_conditions: list[str] | tuple[str, ...],
    client: AsyncOpenAI | None = None,
    model: str = GPT_MODEL,
    token_budget: int | None = None,
) -> PhrasedRecord:
    """Async source-anchored condition generation."""
    if dims is None:
        dims = (n_vars,)
    if client is None:
        client = AsyncOpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or None)
    readable = _readable_from_clauses(clauses, dims)
    text = await _chat_async(
        client,
        model,
        _source_anchored_conditions_prompt(
            readable,
            source_scenario=source_scenario,
            source_variable_mapping=source_variable_mapping,
            source_question=source_question,
            source_conditions=source_conditions,
            token_budget=token_budget,
        ),
    )
    conditions = _parse_conditions_only(text)
    if len(conditions) != len(clauses):
        raise ValueError(
            f"condition count mismatch: expected {len(clauses)}, got {len(conditions)}"
        )
    return PhrasedRecord(
        scenario=str(source_scenario),
        variable_mapping=str(source_variable_mapping),
        conditions=conditions,
        question=str(source_question),
        readable=readable,
    )


async def check_record_consistency_async(
    phrased: PhrasedRecord,
    *,
    client: AsyncOpenAI | None = None,
    model: str = GPT_MODEL,
) -> tuple[bool, str]:
    """Async consistency check for generated SATBench-style rows."""
    if client is None:
        client = AsyncOpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or None)
    try:
        text = await _chat_async_temperature(
            client, model, _consistency_prompt(phrased), 0.0
        )
    except Exception as exc:
        return False, f"consistency_api_error:{type(exc).__name__}"
    marker = text.strip().splitlines()[-1].strip() if text.strip() else ""
    if marker == "[CONSISTENT]":
        return True, "consistent"
    if marker == "[INCONSISTENT]":
        return False, "inconsistent"
    return False, "consistency_no_marker"


async def phrase_records_async(
    items: list[tuple[list[list[int]], int, tuple[int, ...]]],
    *,
    concurrency: int = 32,
    model: str = GPT_MODEL,
    client: AsyncOpenAI | None = None,
) -> list[PhrasedRecord | None]:
    """Phrase a batch of CNFs in parallel, returning None for any failure.

    ``items`` is ``(clauses, n_vars, dims)``.
    """
    client = client or AsyncOpenAI(base_url=os.environ.get("OPENAI_BASE_URL") or None)
    sem = asyncio.Semaphore(concurrency)

    async def _one(idx: int, item: tuple[list[list[int]], int, tuple[int, ...]]) -> PhrasedRecord | None:
        clauses, n_vars, dims = item
        async with sem:
            try:
                return await phrase_record_async(
                    clauses, n_vars, dims=dims, client=client, model=model
                )
            except Exception as e:  # pragma: no cover
                print(f"[phrase_records_async] item {idx} failed: {e}", flush=True)
                return None

    return await asyncio.gather(*(_one(i, it) for i, it in enumerate(items)))


__all__ = [
    "GPT_MODEL",
    "PhrasedRecord",
    "check_record_consistency_sync",
    "check_record_consistency_async",
    "phrase_record_sync",
    "phrase_record_async",
    "phrase_source_anchored_record_sync",
    "phrase_source_anchored_record_async",
    "phrase_records_async",
]

"""Prompting for native Qwen SAT-program generation.

The SAT-specific chat instruction; the model-agnostic loader and runtime config are in
:mod:`embedded_programs.core.lm_family`. The instruction teaches the model to emit
the canonical CNF program parsed by
:class:`~embedded_programs.sat.reader.cnf_interpreter.SatCnfInterpreter`.
"""
from __future__ import annotations

# --- number grammar: the LM assigns variable numbers itself (first-appearance) ---
_SYSTEM_INSTRUCTION = (
    "Convert the problem into a CNF program. Each numbered condition becomes one "
    "CLAUSE line listing its literals. Number variables 1, 2, 3, ... by the order "
    "each distinct variable (a specific entity or entity-tuple) first appears "
    "across the conditions, and reuse a variable's number on every later mention. "
    "A literal is the positive number when the condition asserts that variable's "
    "statement, and the negative number when it asserts the negation. Emit one "
    "CLAUSE line per condition, in order, inside <SAT_PROGRAM> ... "
    "</SAT_PROGRAM>. Output only the program.\n\n"
    "Example conditions:\n"
    "1. Diego does not present the signature dish in the preliminary round.\n"
    "2. Either Chloe does not present dessert in the preliminary round, or Diego "
    "presents the signature dish in the final round.\n"
    "3. Either Diego does not present the signature dish in the final round, or "
    "Diego presents the signature dish in the preliminary round.\n"
    "4. Chloe presents dessert in the preliminary round.\n"
    "<SAT_PROGRAM>\n"
    "CLAUSE -1\n"
    "CLAUSE -2 3\n"
    "CLAUSE -3 1\n"
    "CLAUSE 2\n"
    "</SAT_PROGRAM>"
)

# --- coordinate grammar: the LM transcribes each atom's COORDINATES (i.j.k) and
# the interpreter assigns the numbering, so no global symbol table is needed. ---
_COORD_SYSTEM_INSTRUCTION = (
    "Convert the problem into a CNF program. The variable definition gives x(i, j, k) "
    "and the index of each entity. Each numbered condition becomes one CLAUSE line. "
    "Write each literal as the variable's coordinates 'i.j.k' (always three numbers, "
    "padding any unused axis with 0), taken straight from the text: map each entity "
    "to its stated index and read the other axes as the numbers given. Put a leading "
    "'-' for a negated statement. The SAME fact always gets the SAME coordinates. "
    "Emit one CLAUSE line per condition, in order, inside <SAT_PROGRAM> ... "
    "</SAT_PROGRAM>. Output only the program.\n\n"
    "Example definition: Let x(i, j, k) mean chef i serves dish j in round k. "
    "Chef 0 is Ana, chef 1 is Bo.\n"
    "Example conditions:\n"
    "1. Either Ana does not serve dish 2 in round 1, or Bo serves dish 0 in round 1.\n"
    "2. Either Bo does not serve dish 0 in round 1, or Ana serves dish 2 in round 1.\n"
    "3. Ana serves dish 2 in round 1.\n"
    "<SAT_PROGRAM>\n"
    "CLAUSE -0.2.1 1.0.1\n"
    "CLAUSE -1.0.1 0.2.1\n"
    "CLAUSE 0.2.1\n"
    "</SAT_PROGRAM>"
)

_GRAMMAR_INSTRUCTIONS = {"number": _SYSTEM_INSTRUCTION, "coord": _COORD_SYSTEM_INSTRUCTION}


def sat_cot_messages(problem: str, grammar: str = "number") -> list[dict[str, str]]:
    """Return chat messages for SAT-program generation in the given grammar."""
    return [
        {"role": "system", "content": _GRAMMAR_INSTRUCTIONS[grammar]},
        {"role": "user", "content": problem},
    ]


__all__ = ["sat_cot_messages"]

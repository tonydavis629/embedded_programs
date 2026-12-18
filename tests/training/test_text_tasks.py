"""Tool baselines execute only the model's written arguments, never a gold program."""
import json
from dataclasses import replace

import pytest

from embedded_programs.clutrr.data import load_task
from embedded_programs.training.text_tasks import get_task
from tests.resources import needs_clutrr_234, needs_clutrr_rules, needs_satbench


@needs_clutrr_234
def test_clutrr_faithful_edge_programs_compose_fifty_rows():
    task = get_task("clutrr")
    rows = load_task("gen_train234_test2to10")["train"][:50]
    for row in rows:
        text = "edges = " + json.dumps([[a, b, r] for (a, b), r in zip(row.edge_pairs, row.edge_relations)])
        # A poisoned target must not change prediction.
        assert task.predict("tool", text, replace(row, target="POISON")) == row.target


@needs_clutrr_234
def test_clutrr_rejects_disconnected_or_unknown_edges():
    task = get_task("clutrr")
    row = task.load("train")[0]
    edges = [[a, b, r] for (a, b), r in zip(row.edge_pairs, row.edge_relations)]
    edges[1][0] = "Unconnected"
    assert task.predict("tool", "edges = " + json.dumps(edges), row) is None
    edges = [[a, b, "unknown"] for a, b in row.edge_pairs]
    assert task.predict("tool", "edges = " + json.dumps(edges), row) is None


@needs_clutrr_rules
@pytest.mark.parametrize("wrapper", [lambda s: s, lambda s: "```json\n" + s + "\n```"])
def test_clutrr_accepts_unambiguous_bare_json_calls(wrapper):
    task = get_task("clutrr")
    public = {"query": ("Ann", "Cal"), "edge_pairs": (("Ann", "Bob"), ("Bob", "Cal"))}
    edges = [["Ann", "Bob", "son"], ["Bob", "Cal", "son"]]
    assert task.predict("tool", wrapper(json.dumps(edges)), public) == "grandson"
    assert task.predict("tool", wrapper(json.dumps(list(reversed(edges)))), public) is None


@needs_clutrr_rules
def test_clutrr_relation_arguments_use_only_the_supplied_chain():
    task = get_task("clutrr")
    public = {"query": ("Ann", "Cal"), "edge_pairs": (("Ann", "Bob"), ("Bob", "Cal"))}
    assert task.predict("tool", 'relations = ["son", "son"]', public) == "grandson"
    assert task.predict("tool", 'relations = ["son"]', public) is None
    assert task.predict("tool", 'relations = ["unknown", "son"]', public) is None


@pytest.mark.parametrize("name", ["gsm8k"])
def test_arithmetic_executes_written_expression_and_ignores_confidence_as_answer(name):
    task = get_task(name)
    row = {"answer_value": 999}
    assert task.predict("tool", "answer = 24 - 17\nConfidence: 0.2", row) == 7
    assert task.predict("cot", "Answer: 7\nConfidence: 0.2", row) == 7
    assert task.predict("cot", "Confidence: 0.7", row) is None


@needs_satbench
def test_sat_tool_verdicts_match_twenty_known_cnf_examples():
    task = get_task("satbench")
    rows = task.load("test")[:20]
    for row in rows:
        text = f"n_vars = {row['n_vars']}\nclauses = {row['clauses']}"
        pred = task.predict("tool", text, {"satisfiable": not row["satisfiable"]})
        assert pred == row["satisfiable"]


@pytest.mark.parametrize("name", ["clutrr", "gsm8k", "satbench"])
def test_both_modes_request_confidence(name):
    task = get_task(name)
    for mode in ("tool", "cot"):
        assert task.instruction(mode).endswith("that the answer is correct.")

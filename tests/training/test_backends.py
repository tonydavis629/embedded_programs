"""Public prediction interfaces and supervised argument targets remain separate."""
import pytest

from embedded_programs.evaluation.paper_study.backends import TextTool, text_instruction, text_body, kinship_row, argument_targets
from tests.resources import needs_clutrr_rules


def sample():
    return {"id": "a", "input": {"story": "[Ann] is [Bob]'s mother. [Bob] is [Cal]'s father.",
            "query": ["Ann", "Cal"], "edge_pairs": [["Ann", "Bob"], ["Bob", "Cal"]],
            "edge_sentences": ["[Ann] is [Bob]'s mother.", "[Bob] is [Cal]'s father."]},
            "metadata": {"length": 2, "group": "a"}}


def test_tool_prompt_has_no_answer_training_or_confidence_request():
    row = sample()
    assert "Ann" in text_body("clutrr", row) and "Cal" in text_body("clutrr", row)
    assert "edges" in text_instruction("clutrr")
    assert "confidence" not in text_instruction("clutrr").lower()
    public = kinship_row(row)
    assert public.target == "" and public.edge_relations == ()
    assert len(public.edge_inputs(False)) == 2


def test_argument_request_names_each_public_edge_and_does_not_ask_for_final_answer():
    body = text_body("clutrr", sample())
    assert "Bob is Ann's" in body and "Cal is Bob's" in body
    assert "Cal is Ann's" not in body
    assert "exactly 2" in body


def test_sft_targets_are_programs_even_when_answer_label_changes():
    labels = {"a": {"answer": "unrelated", "tool_target": "edges = [[\"Ann\",\"Bob\",\"son\"]]"}}
    target = argument_targets([sample()], labels)
    labels["a"]["answer"] = "grandmother"
    assert argument_targets([sample()], labels) == target
    assert "grandmother" not in target[0]
    labels["a"]["tool_target"] = None
    with pytest.raises(ValueError, match="argument target"):
        argument_targets([sample()], labels)


@needs_clutrr_rules
def test_tool_execution_accepts_json_manifest_chain_without_accessing_labels():
    from types import SimpleNamespace
    from embedded_programs.training.text_tasks import get_task
    tool = object.__new__(TextTool)
    tool.cfg = {"task": "clutrr"}
    tool.task = get_task("clutrr")
    tool.tokenizer = SimpleNamespace(decode=lambda *a, **k: 'edges = [["Ann","Bob","son"],["Bob","Cal","son"]]')
    assert tool.execute(sample(), [1]) == "grandson"


def test_completion_at_token_cap_is_complete_if_its_declared_stop_was_reached():
    from types import SimpleNamespace
    from embedded_programs.evaluation.paper_study.backends import completion_truncated
    tokenizer = SimpleNamespace(decode=lambda ids, **kw: ''.join(map(chr, ids)))
    check = lambda text, **kw: completion_truncated(list(map(ord, text)), tokenizer,
        max_new=3, eos=[0], stop_strings=[']'], **kw)
    assert not check('[]')
    assert not check('[0]')
    assert check('[0,')
    assert check(']xx')
    assert not completion_truncated([1, 2, 0], tokenizer, max_new=3, eos=[0])

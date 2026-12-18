"""Scientific controls: supervision provenance, isolated inputs, and actual budgets."""
import json

import pytest

from embedded_programs.evaluation.paper_study.protocol import (
    Budget, ExampleStream, supervision_record, eligible_checkpoint,
)
from embedded_programs.evaluation.paper_study.data import load_inputs, training_labels, write_task


def declaration(program="none", inherited=()):
    return {"method": "SPACE", "supervision": {"answers": True, "program": program,
            "program_sources": ["train.arguments.jsonl"] if program != "none" else [],
            "inherited": list(inherited)}}


def test_space_label_includes_inherited_program_supervision():
    clean = supervision_record(declaration())
    assert clean["label"] == "SPACE (answer-only; no program supervision)"
    direct = supervision_record(declaration("direct"))
    assert direct["program_supervised"] and "program-supervised" in direct["label"]
    inherited = supervision_record(declaration(inherited=[{
        "checkpoint": "/prior/parser", "program": "direct", "source": "parser training config"}]))
    assert inherited["program_supervised"] and "inherited" in inherited["label"]
    with pytest.raises(ValueError, match="provenance"):
        supervision_record(declaration(inherited=[{"checkpoint": "/unknown"}]))


def test_answer_only_claim_cannot_hide_program_loss_or_checkpoint():
    cfg = declaration()
    cfg["w_fiber"] = 1.0
    with pytest.raises(ValueError, match="program"):
        supervision_record(cfg)
    cfg = declaration()
    cfg["program_head"] = "/unrecorded/parser"
    with pytest.raises(ValueError, match="checkpoint"):
        supervision_record(cfg)


def test_method_labels_cannot_hide_answer_sft_or_program_supervised_grpo():
    cfg = declaration()
    cfg["method"] = "SFT"
    with pytest.raises(ValueError, match="SFT"):
        supervision_record(cfg)
    cfg = declaration("direct")
    cfg["method"] = "GRPO"
    with pytest.raises(ValueError, match="GRPO"):
        supervision_record(cfg)


def test_batch_sizes_share_the_same_example_order_and_resume():
    a, b = ExampleStream(11, seed=2), ExampleStream(11, seed=2)
    small = [i for _ in range(12) for i in a.take(2)]
    large = [i for _ in range(3) for i in b.take(8)]
    assert small == large
    assert sorted(small[:11]) == list(range(11))
    resumed = ExampleStream(11, seed=2, seen=24)
    assert resumed.take(17) == a.take(17)


def test_budget_counts_upstream_time_and_reports_crossed_checkpoints_once():
    budget = Budget(cap_seconds=100, initial_seconds=10, data_marks=[4, 8])
    assert budget.advance(seconds=16, examples=4, tokens=20) == ["data_4", "compute_25"]
    assert budget.advance(seconds=30, examples=4, tokens=30) == ["data_8", "compute_50"]
    resumed = Budget.from_state(budget.state())
    assert resumed.advance(seconds=45, examples=4, tokens=7) == ["compute_75", "compute_100"]
    assert resumed.exhausted and resumed.tokens == 57 and resumed.examples == 12


def test_compute_ceiling_never_selects_a_checkpoint_that_exceeded_it():
    checkpoints = [{"path": "before", "seconds": 24.8}, {"path": "after", "seconds": 25.2}]
    assert eligible_checkpoint(checkpoints, 25)["path"] == "before"
    assert eligible_checkpoint(checkpoints, 100)["path"] == "after"
    assert eligible_checkpoint(checkpoints, 20) is None


def records(split):
    return [{"id": split, "input": {"question": "Public question " + split},
             "metadata": {"group": split}, "answer": "secret answer",
             "arguments": {"tool_target": "secret program"}}]


def test_public_loading_cannot_read_answers_or_programs(tmp_path):
    manifest = write_task(tmp_path, "toy", {s: records(s) for s in ("train", "validation", "test")}, {})
    public = load_inputs(manifest, "validation")
    assert public == [{"id": "validation", "input": {"question": "Public question validation"},
                       "metadata": {"group": "validation"}}]
    assert "secret" not in json.dumps(public)
    # Inference continues with the answer-key file entirely absent.
    (tmp_path / "toy" / "validation.answers.jsonl").unlink()
    assert load_inputs(manifest, "validation") == public
    # Answer-only training has no dependency on the argument-label file.
    (tmp_path / "toy" / "train.arguments.jsonl").unlink()
    assert training_labels(manifest, programs=False) == {"train": {"answer": "secret answer"}}


def test_manifest_rejects_group_leakage_and_never_exports_eval_programs(tmp_path):
    splits = {s: records(s) for s in ("train", "validation", "test")}
    splits["validation"][0]["metadata"]["group"] = "train"
    with pytest.raises(ValueError, match="group overlap"):
        write_task(tmp_path, "toy", splits, {})
    splits["validation"][0]["metadata"]["group"] = "validation"
    write_task(tmp_path, "toy", splits, {})
    assert not (tmp_path / "toy" / "validation.arguments.jsonl").exists()
    assert not (tmp_path / "toy" / "test.arguments.jsonl").exists()

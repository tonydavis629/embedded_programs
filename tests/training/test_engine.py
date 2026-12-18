"""Tiny complete jobs check public-only evaluation and strict ceilings."""
import json
from pathlib import Path

import pytest
import torch

from embedded_programs.evaluation.paper_study.data import write_task
from embedded_programs.evaluation.paper_study.engine import run


class Tiny:
    seen = []
    updates = 0
    advance_clock = None

    def __init__(self, cfg):
        self.model = torch.nn.Linear(1, 1)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=.1)

    def step(self, rows, labels):
        assert labels == {"train": {"answer": "yes"}}
        type(self).updates += 1
        if self.advance_clock:
            self.advance_clock()
        return {"tokens": 1, "loss": 0., "learning_rate": self.optimizer.param_groups[0]["lr"]}

    def parameter_counts(self):
        return {"total": 2, "trainable": 2}

    def runtime_metadata(self):
        return {"objective": "answer_nll"}

    def predict(self, rows):
        for r in rows:
            assert set(r) == {"id", "input", "metadata"}
            self.seen.append(r["id"])
        return [{"id": r["id"], "readout": "soft", "pred": "yes", "conf": .8,
                 "missing_conf": False, "truncated": False} for r in rows]

    def save(self, directory):
        Path(directory).mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), Path(directory) / "weights.pt")

    def restore(self, directory):
        self.model.load_state_dict(torch.load(Path(directory) / "weights.pt", weights_only=True))


@pytest.fixture
def job(tmp_path, monkeypatch):
    import embedded_programs.evaluation.paper_study.engine as engine
    Tiny.seen, Tiny.updates, Tiny.advance_clock = [], 0, None
    write_task(tmp_path / "data", "toy", {
        split: [{"id": split, "input": {"x": split}, "metadata": {"group": split},
                 "answer": "yes", "arguments": {"tool_target": "unused"}}]
        for split in ("train", "validation", "test")}, {})
    monkeypatch.setattr(engine, "build_backend", Tiny)
    return {"method": "SPACE", "task": "toy", "phase": "pilot", "device": "cpu", "seed": 0,
            "supervision": {"answers": True, "program": "none", "program_sources": [], "inherited": []},
            "manifest": str(tmp_path / "data/toy/manifest.json"), "output_dir": str(tmp_path / "run"),
            "cap_seconds": 10000, "max_steps": 2, "batch_size": 1, "eval_batch": 1,
            "validation_limit": 1, "data_marks": [1, 2], "evaluate_final": False}


def test_training_job_records_supervision_and_never_evaluates_test_in_pilot(job):
    result = run(job)
    assert result["budget"]["examples"] == 2
    assert result["supervision"]["program_supervised"] is False
    assert Tiny.seen and set(Tiny.seen) == {"validation"}
    for path in (Path(job["output_dir"]) / "checkpoints").glob("*/metadata.json"):
        assert json.loads(path.read_text())["supervision"]["label"].startswith("SPACE (answer-only")
    assert not list(Path(job["output_dir"]).glob("**/test*.jsonl"))


@pytest.mark.parametrize('step_seconds,expected_step,actual_seconds', [(3., 4, 12.), (7., 2, 14.), (2., 5, 10.)])
@pytest.mark.parametrize('dynamic', [False, True])
def test_clock_cutoff_saves_measured_crossing_and_continues_iso_data(
        job, monkeypatch, step_seconds, expected_step, actual_seconds, dynamic):
    import embedded_programs.evaluation.paper_study.engine as engine
    clock = [0.]
    monkeypatch.setattr(engine.time, 'monotonic', lambda: clock[0])
    Tiny.advance_clock = staticmethod(lambda: clock.__setitem__(0, clock[0] + step_seconds))
    cfg = job | {'max_steps': 5, 'data_marks': [5], 'clock_marks': [10.]}
    if dynamic:
        target = Path(job['output_dir']).parent / 'clock_target.json'
        target.write_text(json.dumps({'cutoff_seconds': 10.}))
        cfg.update(clock_marks=[], clock_marks_file=str(target))
    result = run(cfg)
    ledger = json.loads((Path(cfg['output_dir']) / 'accounting.json').read_text())
    crossing = [c for c in ledger['checkpoints'] if 'clock_10s' in c['marks']]
    assert len(crossing) == 1
    assert crossing[0]['step'] == expected_step
    assert crossing[0]['seconds'] == actual_seconds
    assert result['budget']['examples'] == 5
    assert len(Tiny.seen) == 1  # Saving the clock cutoff does not evaluate or select weights.


def test_unexpected_slow_step_cannot_produce_an_over_budget_selected_checkpoint(job, monkeypatch):
    import embedded_programs.evaluation.paper_study.engine as engine
    clock = [0.]
    monkeypatch.setattr(engine.time, "monotonic", lambda: clock[0])
    Tiny.advance_clock = lambda self: clock.__setitem__(0, clock[0] + 9.)
    job.update(cap_seconds=8, max_steps=100, step_reserve_seconds=.1)
    result = run(job)
    assert result["training_overrun_seconds"] == 1
    assert result["budget"]["examples"] == 1
    assert len(result["selection"]) == 4
    assert all(c["step"] == 0 for c in result["selection"])
    assert all(c["seconds"] <= 8 for c in result["selection"])
    assert Path(result["best_checkpoint"]).name == "step_0000000"

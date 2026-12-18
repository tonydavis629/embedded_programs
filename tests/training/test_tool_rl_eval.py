"""Evaluation scores finalized, input-only predictions on every requested row."""
from types import SimpleNamespace

from embedded_programs.training.text_tasks import get_task
from scripts.train.text_grpo import evaluate


def test_eval_keeps_failed_predictions_and_confidence_out_of_answers(monkeypatch):
    import scripts.train.text_grpo as trainer

    task = get_task("gsm8k")
    texts = {1: "Answer: 7\nConfidence: 0.8", 2: "Confidence: 0.9"}

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert all("999" not in m["content"] for m in messages)
            return "prompt"

        def encode(self, text, **kwargs):
            return [3]

        def decode(self, ids, **kwargs):
            return texts[ids[0]]

    class Model:
        def eval(self):
            return self

    monkeypatch.setattr(trainer, "generate", lambda *args, **kwargs: [[1], [2, 2]])
    rows = [{"id": "a", "question": "What is five plus two?", "answer_value": 7},
            {"id": "b", "question": "What is five plus two?", "answer_value": 999}]
    result = evaluate(Model(), Tokenizer(), task, rows,
                      {"mode": "cot", "max_new": 2, "gen_batch": 2, "device": "cpu"})
    assert result["metrics"]["n"] == 2
    assert result["metrics"]["acc"] == .5
    assert result["metrics"]["truncated_rate"] == .5
    assert result["rows"][0]["pred"] == 7
    assert result["rows"][1]["pred"] is None

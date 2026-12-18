"""The paper CLUTRR SPACE backend trained by sampled reward (adapter GRPO) instead of the exact answer gradient."""
from __future__ import annotations

import torch

import embedded_programs.clutrr.reader as kinship_model
from embedded_programs.evaluation.paper_study.backends import ClutrrSpace
from tests.clutrr.test_model_smoke import TinyReader


class WordReader(TinyReader):
    """TinyReader with a whitespace vocabulary, so the backend can encode its own edge prompts."""

    def __init__(self, texts):
        self.vocab = {w: i + 1 for i, w in enumerate(sorted({w.lower() for t in texts for w in t.split()}))}
        super().__init__(len(self.vocab) + 1, "roles")

    def encode(self, pairs, max_length):
        words = [f"{sentence} {query}".lower().split() for query, sentence in pairs]
        ids = torch.zeros(len(words), max(map(len, words)), dtype=torch.long)
        for i, sentence in enumerate(words):
            ids[i, :len(sentence)] = torch.tensor([self.vocab[w] for w in sentence])
        return {"input_ids": ids, "attention_mask": (ids > 0).long()}


def backend(monkeypatch, rows, objective):
    texts = [f"{s} {q}" for row in rows for q, s in row.edge_inputs(markers=False)]
    torch.manual_seed(0)
    monkeypatch.setattr(kinship_model, "build_model", lambda cfg: WordReader(texts))
    cfg = {"device": "cpu", "supervision": {"program": "none", "answers": True}, "learning_rate": 0.,
           "head_learning_rate": 0.04, "markers": False, "max_edge_length": 512, "contrast_weight": 0.,
           "objective": objective, "G": 16, "baseline": "mean_std", "entropy_bonus": 0.}
    return ClutrrSpace(cfg)


def public(row):
    return {"id": row.id, "metadata": {}, "input": {"story": row.story, "query": list(row.query),
            "edge_pairs": [list(p) for p in row.edge_pairs], "edge_sentences": list(row.edge_sentences)}}


def test_sampled_reward_trains_the_same_adapter_without_the_exact_gradient(clutrr, monkeypatch):
    rows = [row for row in clutrr["train"] if row.length == 2][:64]
    manifest_rows, labels = [public(r) for r in rows], {r.id: {"answer": r.target} for r in rows}
    space = backend(monkeypatch, rows, "grpo")
    first = space.step(manifest_rows, labels)
    # One discrete execution per sampled labeling, and the sampled-reward statistics, not the answer NLL.
    assert first["executor_calls"] == 64 * 16 and "answer_nll" not in first
    for _ in range(250):
        last = space.step(manifest_rows, labels)
    assert last["reward"] > first["reward"] + 0.5
    soft = [p for p in space.predict(manifest_rows) if p["readout"] == "soft"]
    assert sum(p["pred"] == labels[p["id"]]["answer"] for p in soft) / len(soft) >= 0.9


from __future__ import annotations

import re

import pytest
import torch
from torch import nn

from embedded_programs.clutrr.algebra import EDGE_RELATIONS, KinshipAlgebra
from embedded_programs.clutrr.program import KinshipExecutor
from embedded_programs.clutrr.reader import LMKinshipModel
from embedded_programs.core.lm_family import decoder_prefix
from tests.resources import needs_gpu, needs_models


class TinyReader(LMKinshipModel):
    """Small masked-mean text encoder for the answer-only overfit test."""

    def __init__(self, vocab_size: int, reader: str, hidden_size: int = 48):
        super().__init__(nn.Identity(), None, 1, hidden_size, reader, bottleneck=hidden_size)
        self.embedding = nn.Embedding(vocab_size, hidden_size)

    def _features(self, input_ids, attention_mask):
        hidden = self.embedding(input_ids)
        mask = attention_mask.unsqueeze(-1)
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp_min(1)
        return pooled


@pytest.mark.parametrize("reader", ["label", "roles"])
def test_factored_answer_overfits_64_two_edge_rows(clutrr, reader):
    rows = [row for row in clutrr["train"] if row.length == 2][:64]
    texts = [" ".join(pair) for row in rows for pair in row.edge_inputs(markers=False)]
    words = sorted({word.lower() for text in texts for word in text.split()})
    vocab = {word: i + 1 for i, word in enumerate(words)}
    width = max(len(text.split()) for text in texts)

    def encode(texts):
        ids = torch.zeros(len(texts), width, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, text in enumerate(texts):
            tokens = [vocab[word.lower()] for word in text.split()]
            ids[i, :len(tokens)] = torch.tensor(tokens)
            mask[i, :len(tokens)] = 1
        return ids, mask

    algebra = KinshipAlgebra()
    executor = KinshipExecutor(algebra)
    model = TinyReader(len(vocab) + 1, reader)
    ids, mask = encode(texts)
    targets = torch.tensor([algebra.index[row.target] for row in rows])
    opt = torch.optim.AdamW(model.parameters(), lr=0.04)
    for _ in range(180):
        beliefs = model.read_edges(input_ids=ids, attention_mask=mask).beliefs.view(len(rows), 2, len(EDGE_RELATIONS))
        answers = executor(beliefs, torch.full((len(rows),), 2))
        loss = -torch.log(answers.gather(1, targets[:, None]) + 1e-12).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    assert (answers.argmax(-1) == targets).float().mean() >= 0.95


@needs_models
@needs_gpu
@pytest.mark.slow
@pytest.mark.parametrize("family", ["qwen", "gemma"])
def test_local_lm_reads_text_and_lora_carries_signal(family):
    model = LMKinshipModel.from_pretrained(family, read_layer=4, device="cuda:0").to("cuda:0")
    batch = {k: v.to("cuda:0") for k, v in model.encode(
        [("James is Theresa's", "James is Theresa's father.")], 128).items()}
    prefix = decoder_prefix(model.trunk)
    trainable = [(n, p) for n, p in model.trunk.named_parameters() if p.requires_grad]
    assert trainable
    for name, _ in trainable:
        assert name.startswith(prefix + ".layers.")
        assert int(re.search(r"layers\.(\d+)", name)[1]) < 4
        assert not any(tower in name for tower in ("vision", "visual", "audio"))
    beliefs = model.read_edges(**batch).beliefs
    assert beliefs.shape == (1, len(EDGE_RELATIONS))
    loss = -beliefs[0, 0].log()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for _, p in trainable)
    model.eval()
    with torch.no_grad():
        before = model._features(**batch)
        for name, param in trainable:
            if "lora_B" in name:
                param.add_(torch.randn_like(param) * 0.02)
        after = model._features(**batch)
    assert not torch.allclose(before, after)
    del model, beliefs, loss, before, after, trainable, param
    torch.cuda.empty_cache()

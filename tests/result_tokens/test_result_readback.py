"""The result must reach later layers without exposing continuation tokens to the reader."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from embedded_programs.result_tokens.bridge import ResultReadback, ResultTokenBridge
from embedded_programs.evaluation.language_retention import TokenNLL


class CausalBlock(nn.Module):
    def forward(self, hidden):
        return hidden + hidden.cumsum(1) / 10


class TinyLM(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(17, 8)
        self.layers = nn.ModuleList([CausalBlock(), CausalBlock(), CausalBlock()])
        self.lm_head = nn.Linear(8, 17, bias=False)
        self.calls = 0

    def forward(self, input_ids, attention_mask=None, **kwargs):
        self.calls += 1
        hidden = self.embed(input_ids)
        for layer in self.layers:
            hidden = layer(hidden)
        return SimpleNamespace(logits=self.lm_head(hidden))


class PublicProgram(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(8, 3)
        self.seen = []

    def forward(self, hidden, input_ids, attention_mask, **public):
        self.seen.append((hidden.detach().clone(), input_ids.clone(), attention_mask.clone()))
        pooled = (hidden * attention_mask[..., None]).sum(1) / attention_mask.sum(1, keepdim=True)
        return self.projection(pooled).softmax(-1)


def fixture():
    torch.manual_seed(13)
    lm, program, bridge = TinyLM(), PublicProgram(), ResultTokenBridge(3, 8)
    return lm, program, ResultReadback(lm, program, bridge, read_layer=1)


def test_readback_changes_future_logits_and_carries_gradients_in_one_pass():
    lm, program, model = fixture()
    ids = torch.tensor([[1, 2, 3, 0, 4, 5]])
    baseline = lm(ids).logits.detach()
    lm.calls = 0
    output = model(input_ids=ids, attention_mask=torch.ones_like(ids), result_positions=torch.tensor([3]))
    assert lm.calls == 1
    assert torch.equal(output.logits[:, :3], baseline[:, :3])
    assert not torch.allclose(output.logits[:, 3:], baseline[:, 3:])
    output.logits[:, 4:].square().mean().backward()
    assert model.bridge.projection.weight.grad.abs().sum() > 0
    assert program.projection.weight.grad.abs().sum() > 0


def test_reader_cannot_see_teacher_forced_continuation_and_hooks_are_removed():
    lm, program, model = fixture()
    ids = torch.tensor([[1, 2, 3, 0, 4, 5], [6, 7, 0, 8, 9, 10]])
    pos = torch.tensor([3, 2])
    first = model(input_ids=ids, attention_mask=torch.ones_like(ids), result_positions=pos).logits
    changed = ids.clone()
    suffix = torch.arange(ids.shape[1])[None] >= pos[:, None]
    changed[suffix] = 16
    model(input_ids=changed, attention_mask=torch.ones_like(ids), result_positions=pos)
    for a, b in zip(program.seen[0], program.seen[1]):
        assert torch.equal(a, b)
    assert not torch.allclose(first, lm(ids).logits)
    assert len(lm.layers[0]._forward_hooks) == 0


def test_general_text_path_is_exactly_the_full_backbone():
    lm, program, model = fixture()
    ids = torch.tensor([[1, 2, 3, 4]])
    assert torch.equal(model(input_ids=ids).logits, lm(ids).logits)
    assert not program.seen


def test_perplexity_uses_token_weighting_and_ignores_padding():
    meter = TokenNLL()
    logits = torch.zeros(2, 4, 5)
    ids = torch.tensor([[1, 2, 3, 4], [1, 2, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    meter.update(logits, ids, mask)
    assert meter.tokens == 4
    assert meter.result()['perplexity'] == pytest.approx(5.)
    empty = TokenNLL()
    with pytest.raises(ValueError, match='scored tokens'):
        empty.result()


def test_raw_text_prepends_bos_even_when_tokenizer_does_not():
    from embedded_programs.evaluation.language_retention import encode_corpus

    class Tokenizer:
        bos_token_id = 2

        def __call__(self, *args, **kwargs):
            return {'input_ids': [[4, 5, 6, 7], [2, 8, 9]]}

    assert encode_corpus(Tokenizer(), ['a', 'b'], 4) == [[2, 4, 5, 6], [2, 8, 9]]


def test_response_only_vocabulary_projection_keeps_identical_loss_and_token_count():
    from scripts.train.result_tokens import task_logits

    class Model:
        def __call__(self, input_ids, logits_to_keep=0, **kwargs):
            logits = torch.arange(35, dtype=torch.float32).view(1,7,5).expand(2,-1,-1)
            return SimpleNamespace(logits=logits[:, -logits_to_keep:] if logits_to_keep else logits)

    ids=torch.tensor([[0,1,2,3,4,1,2],[0,1,2,3,4,1,0]])
    mask=torch.tensor([[1,1,1,1,1,1,1],[1,1,1,1,1,1,0]])
    score=torch.tensor([[0,0,0,0,0,1,1],[0,0,0,0,1,1,0]],dtype=torch.bool)
    inputs={'input_ids':ids,'attention_mask':mask}
    full=TokenNLL();full.update(Model()(**inputs).logits,ids,mask,score_mask=score)
    logits,start=task_logits(Model(),inputs,score)
    compact=TokenNLL();compact.update(logits,ids[:,start:],mask[:,start:],score_mask=score[:,start:])
    assert compact.result()==full.result()


def test_categorical_bridge_reads_tiny_executor_mass_without_changing_its_answer():
    bridge = ResultTokenBridge(3, 8, normalize_result=True)
    with torch.no_grad():
        bridge.projection.bias.fill_(.3)
    result = torch.tensor([[.1, .7, .2]])
    assert torch.allclose(bridge(result), bridge(result * 1e-20), atol=1e-6)
    assert not torch.allclose(bridge(result), bridge(result.roll(1, -1)))
    assert torch.isfinite(bridge(torch.zeros_like(result))).all()

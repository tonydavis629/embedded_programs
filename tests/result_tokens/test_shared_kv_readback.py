"""A result injected after Gemma's KV producers must still reach its text outputs."""
import torch
import pytest
from torch import nn

from embedded_programs.result_tokens.bridge import ResultReadback, ResultTokenBridge


class Result(nn.Module):
    def forward(self, hidden, input_ids, attention_mask):
        return hidden[:, 0, :3].softmax(-1)


def model(read_layer=2):
    from transformers import Gemma4TextConfig, Gemma4ForCausalLM

    torch.manual_seed(9)
    torch.set_num_threads(2)
    cfg=Gemma4TextConfig(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=4,
        num_attention_heads=4,num_key_value_heads=2,num_global_key_value_heads=2,
        head_dim=4,global_head_dim=4,hidden_size_per_layer_input=0,
        num_kv_shared_layers=2,layer_types=['sliding_attention','full_attention']*2,
        sliding_window=8,bos_token_id=1,eos_token_id=2,pad_token_id=0)
    cfg._attn_implementation='sdpa'
    backbone=Gemma4ForCausalLM(cfg).eval().requires_grad_(False)
    return ResultReadback(backbone,Result(),ResultTokenBridge(3,16),read_layer=read_layer)


def test_shared_attention_carries_bridge_gradients_to_future_tokens_only():
    network=model()
    ids=torch.tensor([[1,7,8,9,10,11]])
    base=network(input_ids=ids).logits.detach()
    output=network(input_ids=ids,result_positions=torch.tensor([3]),use_cache=False).logits
    assert torch.equal(output[:,:3],base[:,:3])
    output[:,4:].square().mean().backward()
    assert network.bridge.projection.weight.grad.abs().sum()>0


def test_reader_layer_can_also_be_a_shared_kv_provider():
    network=model(read_layer=1)
    ids=torch.tensor([[1,7,8,9,10,11]])
    output=network(input_ids=ids,result_positions=torch.tensor([3]),use_cache=False).logits
    output[:,4:].square().mean().backward()
    assert network.bridge.projection.weight.grad.abs().sum()>0


@pytest.mark.parametrize('length', [5, 12])
def test_shared_attention_cached_generation_matches_full_causal_forward(length):
    network=model().eval()
    ids=torch.arange(1,length+1)[None]
    mask=torch.ones_like(ids)
    result=network.generate(input_ids=ids,attention_mask=mask,result_positions=torch.tensor([3]),
        do_sample=False,max_new_tokens=10,return_dict_in_generate=True,output_scores=True,
        eos_token_id=None,pad_token_id=0)
    for step,score in enumerate(result.scores):
        tokens=result.sequences[:,:ids.shape[1]+step]
        expected=network(input_ids=tokens,attention_mask=torch.ones_like(tokens),
            result_positions=torch.tensor([3]),use_cache=False).logits[:,-1]
        torch.testing.assert_close(score,expected,atol=1e-5,rtol=1e-5)

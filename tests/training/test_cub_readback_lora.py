"""A future CUB speaker must retain its reader LoRA on the complete language stack."""
from copy import deepcopy
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from peft import get_peft_model_state_dict
from embedded_programs.superclevr.reader.vlm import attach_lora
from embedded_programs.core.lm_family import text_decoder


def test_cub_reader_lora_restores_without_truncating_speaker_layers(tmp_path):
    from embedded_programs.evaluation.language_retention import restore_cub_reader_lora
    torch.manual_seed(3)
    base=LlamaForCausalLM(LlamaConfig(vocab_size=24,hidden_size=16,intermediate_size=24,
        num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2)).eval()
    trained=attach_lora(deepcopy(base),rank=2,alpha=4,dropout=0.,read_layer=1).eval()
    with torch.no_grad():
        for name,p in trained.named_parameters():
            if 'lora_B' in name:p.fill_(.15)
    path=tmp_path/'reader.pt';torch.save({'args':{'read_layer':1,'lora_rank':2,'lora_alpha':4},
        'lora':get_peft_model_state_dict(trained)},path)
    restored,evidence=restore_cub_reader_lora(deepcopy(base),path)
    ids=torch.tensor([[1,2,3]])
    with torch.no_grad():
        expected=trained(ids,use_cache=False).logits
        observed=restored(ids,use_cache=False).logits
        frozen=base(ids,use_cache=False).logits
    assert torch.equal(expected,observed)
    assert not torch.equal(frozen,observed)
    assert len(text_decoder(restored).layers)==2
    assert not isinstance(text_decoder(restored).norm,torch.nn.Identity)
    assert evidence['sha256'] and evidence['read_layer']==1


def test_frozen_cub_reader_leaves_the_backbone_unchanged(tmp_path):
    from embedded_programs.evaluation.language_retention import restore_cub_reader_lora
    model=torch.nn.Linear(2,2);path=tmp_path/'reader.pt';torch.save({'head':{}},path)
    restored,evidence=restore_cub_reader_lora(model,path)
    assert restored is model and evidence is None

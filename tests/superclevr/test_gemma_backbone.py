"""Super-CLEVR must run on either backbone, not only Qwen.

The rerun trains a Gemma arm of every cohort, and Super-CLEVR was the one task whose
loader, gates and end-of-turn token were written for Qwen alone.
"""
import pytest
import torch
from torch import nn

from embedded_programs.core.lm_family import MODEL_PATHS
from tests.resources import needs_models


@needs_models
@pytest.mark.parametrize('backbone', ['qwen', 'gemma'])
def test_vision_tokens_resolve_for_both_backbones(backbone):
    """Image, end-of-image and end-of-turn ids come from the processor, never a literal."""
    from transformers import AutoProcessor
    from embedded_programs.superclevr.reader.vlm import vision_tokens

    processor = AutoProcessor.from_pretrained(MODEL_PATHS[backbone], local_files_only=True)
    tokens = vision_tokens(processor)
    assert len({tokens.image, tokens.vision_end, tokens.turn_end}) == 3
    for name, value in vars(tokens).items():
        assert isinstance(value, int) and value >= 0, name


@needs_models
def test_matched_read_layer_keeps_the_same_depth_fraction():
    """Qwen reads 18 of 32 text layers; Gemma has 42, so the same fraction is 24."""
    from embedded_programs.superclevr.reader.vlm import matched_read_layer

    assert matched_read_layer('qwen', reference_layer=18) == 18
    assert matched_read_layer('gemma', reference_layer=18) == 24


@pytest.mark.parametrize('backbone', ['qwen', 'gemma'])
def test_space_accepts_either_backbone(backbone):
    from embedded_programs.superclevr.space import validate_supervision

    validate_supervision({'backbone': backbone, 'supervision': {'answers': True, 'program': 'none'}})


def test_space_still_rejects_an_unknown_backbone_and_answer_free_supervision():
    from embedded_programs.superclevr.space import validate_supervision

    with pytest.raises(ValueError, match='backbone'):
        validate_supervision({'backbone': 'llama', 'supervision': {'answers': True, 'program': 'none'}})
    with pytest.raises(ValueError, match='answer supervision'):
        validate_supervision({'backbone': 'gemma', 'supervision': {'answers': False, 'program': 'none'}})


@pytest.mark.parametrize('backbone', ['qwen', 'gemma'])
def test_text_tool_gate_accepts_either_backbone(backbone):
    from embedded_programs.superclevr.text import validate_text_control

    validate_text_control({'backbone': backbone, 'method': 'SFT'})


def test_text_tool_gate_still_rejects_space_and_unknown_backbones():
    from embedded_programs.superclevr.text import validate_text_control

    with pytest.raises(ValueError, match='GRPO or argument SFT'):
        validate_text_control({'backbone': 'gemma', 'method': 'SPACE'})
    with pytest.raises(ValueError, match='backbone'):
        validate_text_control({'backbone': 'llama', 'method': 'SFT'})


def test_lora_targets_skip_qwen_linear_attention_on_a_gemma_stack():
    """Gemma has no gated delta-net, so its adapters must not ask for one."""
    from embedded_programs.superclevr.reader.vlm import lora_kwargs

    assert lora_kwargs('qwen')['linear_attention'] is True
    assert lora_kwargs('gemma')['linear_attention'] is False


def test_set_resolution_only_rewrites_the_qwen_processor():
    """Gemma's processor has no smart-resize to defeat; rewriting it would break its pipeline."""
    from embedded_programs.superclevr.reader.vlm import set_resolution

    class Stub:
        def __init__(self):
            self.image_processor = type('P', (), {})()

    qwen, gemma = Stub(), Stub()
    set_resolution(qwen, 2, backbone='qwen')
    set_resolution(gemma, 2, backbone='gemma')
    assert getattr(qwen.image_processor, 'max_pixels', None) == 640 * 2 * 480 * 2
    assert not hasattr(gemma.image_processor, 'max_pixels')


@needs_models
@pytest.mark.parametrize('backbone', ['qwen', 'gemma'])
def test_truncated_text_read_equals_the_full_models_read_layer(backbone):
    """SPACE reads the text stack directly, so truncation must reproduce that layer exactly.

    Gemma's per-layer embeddings are sized from the original depth, so truncating its stack
    is the step most likely to return something other than ``hidden_states[read_layer]``.
    """
    from embedded_programs.core.lm_family import text_decoder
    from embedded_programs.superclevr.reader.vlm import load_vlm, matched_read_layer

    if not torch.cuda.is_available():
        pytest.skip('needs a GPU')
    layer = matched_read_layer(backbone, reference_layer=18)
    full, processor = load_vlm(backbone, read_layer=None, device='cuda')
    tokens = processor.tokenizer(['How many red cars are there?', 'What shape is the blue thing?'],
                                 padding=True, return_tensors='pt').to('cuda')
    with torch.no_grad():
        reference = text_decoder(full)(**tokens, use_cache=False,
                                       output_hidden_states=True).hidden_states[layer]
    del full
    torch.cuda.empty_cache()

    truncated, _ = load_vlm(backbone, read_layer=layer, device='cuda')
    with torch.no_grad():
        read = text_decoder(truncated)(**tokens, use_cache=False).last_hidden_state
    real = tokens['attention_mask'].bool()
    torch.testing.assert_close(read[real], reference[real], rtol=0, atol=0)
    assert len(text_decoder(truncated).layers) == layer
    del truncated
    torch.cuda.empty_cache()


@needs_models
@pytest.mark.parametrize('backbone', ['qwen', 'gemma'])
def test_adapters_land_on_text_layers_below_the_read_layer_only(backbone):
    """LoRA must reach the text stack under the read layer and never a vision tower."""
    from embedded_programs.superclevr.reader.vlm import attach_lora, load_vlm, lora_kwargs, matched_read_layer

    if not torch.cuda.is_available():
        pytest.skip('needs a GPU')
    layer = matched_read_layer(backbone, reference_layer=18)
    model, _ = load_vlm(backbone, read_layer=layer, device='cuda')
    peft = attach_lora(model, rank=4, alpha=8, dropout=0., read_layer=layer, **lora_kwargs(backbone))
    names = [n for n, _ in peft.named_parameters() if 'lora_B' in n]
    assert names, 'no adapters were attached'
    assert any('self_attn.q_proj' in n for n in names)
    assert not any(tower in n for n in names for tower in ('visual', 'vision', 'audio'))
    assert any('linear_attn.in_proj_qkv' in n for n in names) == (backbone == 'qwen')
    del peft, model
    torch.cuda.empty_cache()

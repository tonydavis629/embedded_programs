"""Behavior shared by text readers on multimodal language backbones."""
import json
import re
from types import SimpleNamespace

import pytest
from torch import nn

from embedded_programs.core.lm_family import (
    chat_prompt, decoder_prefix, eos_ids, family_of, is_ple,
    lora_target_regex, text_decoder, truncate_layers,
)
from embedded_programs.sat.reader.extractor import (
    _decoder_layer_module, build_truncated_lm,
)


def multimodal(ple=True):
    def decoder(depth):
        stack = nn.Module()
        stack.layers = nn.ModuleList()
        stack.config = SimpleNamespace(num_hidden_layers=depth)
        stack.norm = nn.LayerNorm(2)
        for _ in range(depth):
            layer = nn.Module()
            layer.self_attn = nn.ModuleDict({f"{p}_proj": nn.Linear(2, 2) for p in "qkvo"})
            layer.mlp = nn.ModuleDict({f"{p}_proj": nn.Linear(2, 2) for p in ("gate", "up", "down")})
            stack.layers.append(layer)
        return stack

    model = nn.Module()
    model.vision_tower = decoder(5)
    model.language_model = decoder(8)
    if ple:
        model.language_model.per_layer_input = nn.Embedding(4, 2)
    return model


def test_text_read_hook_and_lora_exclude_vision():
    model = multimodal()
    assert text_decoder(model) is model.language_model
    assert decoder_prefix(model) == "language_model"
    assert _decoder_layer_module(model, 2) is model.language_model.layers[2]
    pattern = re.compile(lora_target_regex(model, layers=range(4)))
    names = {n for n, m in model.named_modules() if isinstance(m, nn.Linear) and pattern.fullmatch(n)}
    expected = {n for n, m in model.language_model.named_modules()
                if isinstance(m, nn.Linear) and int(n.split(".")[1]) < 4}
    assert names == {f"language_model.{n}" for n in expected}
    assert len(names) == 4 * 7


@pytest.mark.parametrize("ple", [False, True])
def test_truncation_preserves_ple_shape_and_text_selection(ple):
    model = multimodal(ple)
    truncate_layers(model, 4)
    assert text_decoder(model) is model.language_model
    assert len(text_decoder(model).layers) == 4
    assert is_ple(text_decoder(model)) == ple
    assert text_decoder(model).config.num_hidden_layers == (8 if ple else 4)


def test_compiled_reader_reuses_text_stack_after_truncation():
    model = multimodal()
    truncate_layers(model, 4)
    reader = build_truncated_lm(model, 4)
    assert reader.decoder is model.language_model
    assert isinstance(reader.decoder.norm, nn.Identity)
    assert reader.decoder.config.num_hidden_layers == 8


def test_chat_folds_instruction_into_first_user_and_retries():
    calls = []

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls.append((messages, kwargs))
            if "enable_thinking" in kwargs:
                raise TypeError("unsupported keyword")
            return "rendered"

    assert chat_prompt(Tokenizer(), "Solve.", "Question", shots=(("Example", "Answer"),)) == "rendered"
    assert len(calls) == 2
    assert calls[-1][0] == [
        {"role": "user", "content": "Solve.\n\nExample"},
        {"role": "assistant", "content": "Answer"},
        {"role": "user", "content": "Question"},
    ]
    assert calls[-1][1] == {"tokenize": False, "add_generation_prompt": True}


@pytest.mark.parametrize("value", [1, [1, 106], None])
def test_eos_combines_tokenizer_and_generation_config(value):
    tok = SimpleNamespace(eos_token_id=value)
    model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[1, 106]))
    assert eos_ids(tok, model) == {1, 106}
    assert eos_ids(tok) == (set() if value is None else {value} if isinstance(value, int) else set(value))


@pytest.mark.parametrize("model_type,family", [("qwen3_5", "qwen"), ("gemma4", "gemma")])
def test_family_comes_from_config_not_directory_name(tmp_path, model_type, family):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": model_type}))
    assert family_of(tmp_path) == family

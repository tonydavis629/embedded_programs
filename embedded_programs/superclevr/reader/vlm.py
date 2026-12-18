"""A local VLM as a vision-language reader: one truncated pass over ``[image][question]``.

The chat template puts the image before the question and attention is causal, so the image
tokens' hidden states at any layer are independent of the question: the scene read is
question-independent by construction. Heads read ``hidden_states[read_layer]``; truncating
the text stack there (final norm -> Identity) makes the inner model's ``last_hidden_state``
exactly that tensor while skipping the layers above it.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from torch import nn

from embedded_programs.superclevr.data.dataset import IMAGE_DIR, IMAGE_SIZE
from embedded_programs.core.lm_family import (
    MODEL_PATHS, apply_lora, family_of, text_decoder, truncate_layers,
)

QWEN_VLM = MODEL_PATHS["qwen"]
# Qwen's ids, read back by the closed-vocabulary text baselines. ``vision_tokens`` is the
# canon resolver for any backbone; a test asserts the two agree.
IMAGE_TOKEN_ID = 248056
VISION_END_ID = 248054
IM_END_ID = 248046
N_IMAGE_TOKENS = 300                # a native 640x480 Super-CLEVR image
N_QUESTION_TOKENS = 64

# The image soft token, the end of the image block and the end of the user turn, by name.
# Qwen wraps the image in <|vision_start|>...<|vision_end|>; Gemma closes it with <image|>.
TOKEN_NAMES = {
    "qwen":  {"image": "<|image_pad|>", "vision_end": "<|vision_end|>", "turn_end": "<|im_end|>"},
    "gemma": {"image": "<|image|>",     "vision_end": "<image|>",       "turn_end": "<turn|>"},
}
# Qwen3.5's gated delta-net sits in three of every four layers and the default LoRA
# regex misses it. Gemma has no such block, so asking for one would target nothing.
LINEAR_ATTENTION = {"qwen": True, "gemma": False}


def backbone_of(model_or_path) -> str:
    """The family name of a backbone key or a model directory."""
    return model_or_path if model_or_path in MODEL_PATHS else family_of(model_or_path)


def vision_tokens(processor, backbone: str | None = None) -> SimpleNamespace:
    """Resolve this processor's image, end-of-image and end-of-turn ids by token name."""
    tokenizer = processor.tokenizer if hasattr(processor, "tokenizer") else processor
    if backbone is None:
        backbone = next(family for family, names in TOKEN_NAMES.items()
                        if tokenizer.convert_tokens_to_ids(names["turn_end"]) not in (None, tokenizer.unk_token_id))
    return SimpleNamespace(**{key: int(tokenizer.convert_tokens_to_ids(name))
                              for key, name in TOKEN_NAMES[backbone].items()})


def text_depth(model_or_path) -> int:
    """The backbone's text-stack depth, from its config rather than a loaded model."""
    path = MODEL_PATHS.get(str(model_or_path), model_or_path)
    config = json.loads((Path(path) / "config.json").read_text())
    return config.get("text_config", config)["num_hidden_layers"]


def matched_read_layer(model_or_path, *, reference_layer: int, reference: str = "qwen") -> int:
    """The layer at the same depth fraction as ``reference_layer`` on ``reference``.

    The read layer is a depth choice, not a tuned one: Gemma-4-E4B has 42 text layers
    against Qwen's 32, so Qwen's 18 becomes 24. Never pick this by a test score.
    """
    return round(reference_layer * text_depth(model_or_path) / text_depth(reference))


def load_vlm(path=QWEN_VLM, *, read_layer: int | None, device="cuda", dtype=torch.bfloat16):
    """A frozen local VLM and its processor (left padding), for either backbone.

    ``read_layer=None`` keeps the full depth (text baselines and generation); otherwise the
    text stack is truncated there and its final norm becomes ``Identity``, so the inner
    model's ``last_hidden_state`` is exactly the read-layer states.
    """
    from transformers import AutoModelForImageTextToText, AutoProcessor

    path = MODEL_PATHS.get(str(path), path)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        path, dtype=dtype, attn_implementation="sdpa", local_files_only=True).to(device)
    model.config.use_cache = False
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if read_layer is not None:
        truncate_layers(model, read_layer)
        text_decoder(model).norm = nn.Identity()
    return model, processor


def lora_kwargs(model_or_path) -> dict:
    """The family-dependent LoRA targeting for this backbone."""
    return {"linear_attention": LINEAR_ATTENTION[backbone_of(model_or_path)]}


def attach_lora(model, *, rank: int, alpha: int, dropout: float, read_layer: int | None,
                linear_attention: bool = True):
    """LoRA on the text layers below the read layer (all layers for a full-depth model)."""
    layers = range(read_layer) if read_layer is not None else None
    return apply_lora(model, rank=rank, alpha=alpha, dropout=dropout, layers=layers,
                      linear_attention=linear_attention)


def inner_model(model):
    """The ``Qwen3_5Model`` (vision tower + text stack, no LM head), through a PEFT wrapper."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model


@lru_cache(maxsize=4096)
def load_image(image_index: int, scale: int = 1) -> Image.Image:
    """The image at ``scale`` times its native 640x480 (2x is what the baselines and the
    listing use: parts are a third of a token at 1x)."""
    image = Image.open(IMAGE_DIR / f"superCLEVR_new_{image_index:06d}.png").convert("RGB")
    return image if scale == 1 else image.resize((IMAGE_SIZE[0] * scale, IMAGE_SIZE[1] * scale))


def limit_pixels(processor, pixels: int) -> None:
    """Fix the Qwen processor's per-image pixel budget, so the image-token count is declared."""
    processor.image_processor.size = {"shortest_edge": 3136, "longest_edge": pixels}
    processor.image_processor.max_pixels = pixels


def set_resolution(processor, scale: int, *, backbone="qwen") -> None:
    """Let Qwen's processor keep a ``scale`` x native image whole (no smart-resize below it).

    Only Qwen smart-resizes by a pixel budget. Gemma has a fixed image grid, so rewriting
    these fields would not raise but would leave its pipeline inconsistent.
    """
    if backbone != "qwen":
        return
    limit_pixels(processor, IMAGE_SIZE[0] * scale * IMAGE_SIZE[1] * scale)


def chat(processor, images, texts, *, generation: bool, device):
    """Batch ``[image][text]`` user turns through the chat template (thinking off)."""
    convs = [[{"role": "user", "content": [{"type": "image", "image": image},
                                           {"type": "text", "text": text}]}]
             for image, text in zip(images, texts)]
    return processor.apply_chat_template(
        convs, add_generation_prompt=generation, tokenize=True, return_dict=True,
        return_tensors="pt", processor_kwargs={"padding": True}, enable_thinking=False).to(device)


def question_select(input_ids: torch.Tensor) -> torch.Tensor:
    """``[B, T]`` bool: the user text between ``<|vision_end|>`` and the next ``<|im_end|>``."""
    is_end = input_ids == VISION_END_ID
    after = (is_end.long().cumsum(1) > 0) & ~is_end
    return after & (((input_ids == IM_END_ID) & after).long().cumsum(1) == 0)


def prepare_inputs(processor, images, questions, device):
    """Model inputs plus the image-token and question-token selections."""
    inputs = chat(processor, images, questions, generation=False, device=device)
    ids = inputs["input_ids"]
    image_select = ids == IMAGE_TOKEN_ID
    assert bool((image_select.sum(1) == image_select[0].sum()).all()), image_select.sum(1)
    return inputs, image_select, question_select(ids)


def read_hidden(model, inputs) -> tuple[torch.Tensor, torch.Tensor]:
    """``(embeddings, read-layer states)``, each ``[B, T, H]``. At image positions the embeddings
    are the vision tower's outputs (LoRA never touches them); the read-layer states are the
    truncated stack's output."""
    out = inner_model(model)(**inputs, use_cache=False, output_hidden_states=True)
    return out.hidden_states[0], out.last_hidden_state


__all__ = ["IMAGE_TOKEN_ID", "IM_END_ID", "LINEAR_ATTENTION", "N_IMAGE_TOKENS", "N_QUESTION_TOKENS",
           "QWEN_VLM", "TOKEN_NAMES", "VISION_END_ID", "attach_lora", "backbone_of", "chat",
           "inner_model", "limit_pixels", "load_image", "load_vlm", "lora_kwargs",
           "matched_read_layer", "prepare_inputs", "question_select", "read_hidden",
           "set_resolution", "text_depth", "vision_tokens"]

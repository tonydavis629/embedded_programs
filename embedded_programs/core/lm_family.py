"""Shared loading, text-stack selection, LoRA targeting, and chat for local LLMs."""
from __future__ import annotations

import json
import re
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Sequence

import torch
from torch import nn

MODEL_PATHS = {
    "qwen": "models/qwen35_4b",
    "gemma": "models/gemma4_e4b_it",
}
QWEN35_4B_REPO_ID = "Qwen/Qwen3.5-4B"


def qwen35_4b_model_path() -> str:
    """Return the local Qwen3.5-4B snapshot when present, else the public repo id."""
    local = Path(MODEL_PATHS["qwen"])
    return str(local if local.exists() else QWEN35_4B_REPO_ID)


def family_of(path) -> str:
    """Identify the family from model metadata, independent of directory naming."""
    config = json.loads((Path(MODEL_PATHS.get(str(path), path)) / "config.json").read_text())
    model_type = config["model_type"]
    return next(family for family in MODEL_PATHS if model_type.startswith(family))


def load_causal_lm(path, *, device, padding_side, tokenizer_path=None, local_files_only=True):
    """Load a local text-capable wrapper and tokenizer with the same dtype policy."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = MODEL_PATHS.get(str(path), path)
    device = torch.device(device)
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path or path, trust_remote_code=True, local_files_only=local_files_only)
    tokenizer.padding_side = padding_side
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        attn_implementation="sdpa", trust_remote_code=True,
        local_files_only=local_files_only, low_cpu_mem_usage=True)
    model.config.use_cache = False
    return model.to(device), tokenizer


def text_decoder(model):
    """Find the longest text block stack, including through PEFT wrappers.

    Exclude auxiliary towers before comparing depth: after truncation the text stack
    can be shorter than Gemma's vision stack, but subsequent hooks must still read text.
    """
    candidates = [(name, module) for name, module in model.named_modules()
                  if isinstance(getattr(module, "layers", None), nn.ModuleList)]
    candidates = [(name, module) for name, module in candidates
                  if not any(tower in name for tower in ("vision", "visual", "audio"))]
    return max(candidates, key=lambda pair: len(pair[1].layers))[1]


def precise_linear_prefill(model):
    """Use Qwen3.5's FP32 PyTorch chunk rule; retain fast one-token recurrence.

    FLA's chunk solver explicitly uses reduced-precision matrix products, even
    under PyTorch's highest matmul setting. Those errors can change prefix scores
    between full and cached forwards. This changes only the supplied model.
    """
    from transformers.models.qwen3_5.modeling_qwen3_5 import torch_chunk_gated_delta_rule
    for layer in text_decoder(model).layers:
        if hasattr(layer, 'linear_attn'):
            layer.linear_attn.chunk_gated_delta_rule = torch_chunk_gated_delta_rule


def decoder_prefix(model) -> str:
    """The text decoder's exact module path in this (possibly wrapped) model."""
    decoder = text_decoder(model)
    return next(name for name, module in model.named_modules() if module is decoder)


def is_ple(decoder) -> bool:
    """Gemma's per-layer embeddings reshape using the original text depth."""
    return any("per_layer" in name for name, _ in decoder.named_modules())


def truncate_layers(model, n_keep: int):
    """Keep a text prefix while preserving the original PLE reshape dimensions."""
    decoder = text_decoder(model)
    decoder.layers = decoder.layers[:n_keep]
    if not is_ple(decoder) and hasattr(decoder, "config"):
        decoder.config.num_hidden_layers = n_keep


def lora_target_regex(model, *, layers=None, linear_attention=False) -> str:
    """Target only attention/MLP projections in the selected text layers.

    ``linear_attention`` also targets the input and output projections of Qwen3.5's
    gated delta-net layers (three of every four layers), which the default skips."""
    prefix = decoder_prefix(model)
    layer_pattern = r"\d+" if layers is None else "(" + "|".join(map(str, layers)) + ")"
    stem = re.escape(prefix) + r"\." if prefix else ""
    linear = r"|linear_attn\.(in_proj_qkv|out_proj)" if linear_attention else ""
    return (rf"^{stem}layers\.{layer_pattern}\."
            rf"(self_attn\.(q|k|v|o)_proj|mlp\.(gate|up|down)_proj{linear})$")


def apply_lora(model, *, rank, alpha, dropout, layers=None, linear_attention=False):
    """Freeze the backbone and attach trainable adapters only to text projections."""
    from peft import LoraConfig, get_peft_model

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return get_peft_model(model, LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none", task_type="CAUSAL_LM",
        target_modules=lora_target_regex(model, layers=layers, linear_attention=linear_attention)))


def checkpoint_text_mlps(model):
    """Recompute text MLPs without replaying Gemma's shared-KV attention writes.

    Wrapping forwards preserves module paths used by PEFT adapter checkpoints.
    Non-reentrant checkpointing also works when the incoming states are frozen.
    """
    from torch.utils.checkpoint import checkpoint

    def wrapped(module):
        original = module.forward

        @wraps(original)
        def forward(*args, **kwargs):
            if module.training and torch.is_grad_enabled():
                return checkpoint(original, *args, use_reentrant=False, **kwargs)
            return original(*args, **kwargs)
        return forward

    for layer in text_decoder(model).layers:
        layer.mlp.forward = wrapped(layer.mlp)


def chat_prompt(tok, instruction, body, *, thinking=False, shots=()) -> str:
    """Render one chat, folding the instruction into the first user turn."""
    messages = []
    for question, answer in shots:
        messages.extend([{"role": "user", "content": question},
                         {"role": "assistant", "content": answer}])
    messages.append({"role": "user", "content": body})
    if instruction:
        messages[0]["content"] = instruction + "\n\n" + messages[0]["content"]
    kwargs = dict(tokenize=False, add_generation_prompt=True)
    try:
        return tok.apply_chat_template(messages, enable_thinking=thinking, **kwargs)
    except TypeError:
        return tok.apply_chat_template(messages, **kwargs)


def eos_ids(tok, model=None) -> set[int]:
    """Union tokenizer and generation EOS ids, each of which may be scalar or a list."""
    result = set()
    for source in (tok, getattr(model, "generation_config", None)):
        value = getattr(source, "eos_token_id", None)
        if value is not None:
            result.update([int(value)] if isinstance(value, int) else map(int, value))
    return result


@contextmanager
def fast_generation(llm):
    """Eval mode, KV cache on, gradient checkpointing off -- for one generate call.

    Three things, all scoped as tightly as possible.

    * Checkpointing silently forces ``use_cache=False``, so a decode inside it re-runs the
      whole prefix at every token -- and this arm decodes once per computation, not once
      per row.
    * Dropout must not corrupt the proposal.
    * The scope is the generate call ALONE, not the whole rollout. The reads around it have
      to see the same weights the later replay does, or the trace is scored under one model
      and trained under another.

    Only ever wrapped around a ``no_grad`` generate, so no live graph is invalidated.
    """
    was_cache, was_training = llm.config.use_cache, llm.training
    ckpt = bool(getattr(llm, "is_gradient_checkpointing", False))
    if ckpt:
        llm.gradient_checkpointing_disable()
    llm.config.use_cache = True
    llm.eval()
    try:
        yield
    finally:
        llm.config.use_cache = was_cache
        llm.train(was_training)
        if ckpt:
            llm.gradient_checkpointing_enable(
                gradient_checkpointing_kwargs={"use_reentrant": False})


@dataclass
class ScratchpadGenerationConfig:
    """Runtime knobs for native scratchpad generation."""

    model_name_or_path: str = qwen35_4b_model_path()
    tokenizer_name_or_path: str | None = None
    base_model_name_or_path: str | None = None
    device: str = "cuda:0"
    local_files_only: bool = True
    max_new_tokens: int = 512
    temperature: float = 0.6
    top_p: float = 0.95
    do_sample: bool = True
    enable_thinking: bool | None = None
    repetition_ngram: int = 32
    repetition_threshold: int = 3


def _apply_chat_template(tokenizer: Any, messages: Sequence[dict[str, str]], cfg: ScratchpadGenerationConfig) -> str:
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
    }
    if cfg.enable_thinking is not None:
        kwargs["enable_thinking"] = bool(cfg.enable_thinking)
    try:
        return tokenizer.apply_chat_template(list(messages), **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(list(messages), **kwargs)


def load_generation_model(cfg: ScratchpadGenerationConfig):
    """Load a local LLM (optionally with a PEFT adapter) for native scratchpad generation."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer_path = cfg.tokenizer_name_or_path or cfg.model_name_or_path
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_path,
        trust_remote_code=True,
        local_files_only=cfg.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.bfloat16 if torch.cuda.is_available() and cfg.device.startswith("cuda") else torch.float32
    model_path = cfg.base_model_name_or_path or cfg.model_name_or_path
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        attn_implementation="sdpa",
        torch_dtype=dtype,
        trust_remote_code=True,
        local_files_only=cfg.local_files_only,
        low_cpu_mem_usage=True,
    )
    if cfg.base_model_name_or_path is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model,
            cfg.model_name_or_path,
            is_trainable=False,
            local_files_only=cfg.local_files_only,
        )
    model.to(torch.device(cfg.device if torch.cuda.is_available() else "cpu"))
    model.eval()
    return model, tokenizer

"""Consolidated baseline (pure LLM) model wrappers for benchmarking.

Re-exports the three baseline classes and provides a factory function
so benchmark scripts can load any model by name.
"""
from typing import Any

from transformers import PreTrainedTokenizerBase

from embedded_programs.models.base_models.gpt2 import BaselineGPT2LM
from embedded_programs.models.base_models.llama import BaselineLlamaLM
from embedded_programs.models.reasoning.horn_clause_model_qwen import BaselineQwenNLI as BaselineQwenLM
from embedded_programs.runtime import load_tokenizer, load_llama_tokenizer, load_qwen_tokenizer

__all__ = [
    "BaselineGPT2LM",
    "BaselineLlamaLM",
    "BaselineQwenLM",
    "load_baseline",
]

# Maps model name → (class, tokenizer loader, language chunk tokenizer_name, max_train_chunks)
_MODEL_REGISTRY: dict[str, dict[str, Any]] = {
    "gpt2": {
        "cls": BaselineGPT2LM,
        "tokenizer_loader": load_tokenizer,
        "lang_tokenizer_name": "gpt2",
        "max_train_chunks": 50_000,
    },
    "llama": {
        "cls": BaselineLlamaLM,
        "tokenizer_loader": load_llama_tokenizer,
        "lang_tokenizer_name": "llama32",
        "max_train_chunks": 50_000,
    },
    "qwen": {
        "cls": BaselineQwenLM,
        "tokenizer_loader": load_qwen_tokenizer,
        "lang_tokenizer_name": "qwen",
        "max_train_chunks": None,
    },
}

# Task-specific overrides to match the hybrid training scripts exactly.
# Each entry can override lang_tokenizer_name and/or max_train_chunks.
_TASK_OVERRIDES: dict[str, dict[str, dict[str, Any]]] = {
    "gpt2": {
        "arithmetic": {"lang_tokenizer_name": "gpt2", "max_train_chunks": 50_000},
        "physics": {"lang_tokenizer_name": "gpt2", "max_train_chunks": None},
        "reasoning": {"lang_tokenizer_name": "gpt2", "max_train_chunks": None},
    },
    "llama": {
        "arithmetic": {"lang_tokenizer_name": "llama32", "max_train_chunks": 50_000},
        "physics": {"lang_tokenizer_name": "llama", "max_train_chunks": None},
        "reasoning": {"lang_tokenizer_name": "llama", "max_train_chunks": None},
    },
    "qwen": {
        "arithmetic": {"lang_tokenizer_name": "qwen3", "max_train_chunks": 50_000},
        "physics": {"lang_tokenizer_name": "qwen3", "max_train_chunks": None},
        "reasoning": {"lang_tokenizer_name": "qwen", "max_train_chunks": None},
    },
}


def load_baseline(
    model_name: str,
    task: str | None = None,
) -> tuple["BaselineGPT2LM | BaselineLlamaLM | BaselineQwenLM", PreTrainedTokenizerBase, dict[str, Any]]:
    """Instantiate a baseline model and its tokenizer.

    Args:
        model_name: One of "gpt2", "llama", "qwen".
        task: One of "arithmetic", "physics", "reasoning". If provided, the
            lang_tokenizer_name is overridden to match the hybrid training
            script for that model×task combination.

    Returns (model, tokenizer, info) where info contains:
        - lang_tokenizer_name: str for load_or_prepare_language_chunks
        - max_train_chunks: int | None
    """
    if model_name not in _MODEL_REGISTRY:
        raise ValueError(f"Unknown model: {model_name!r}. Choose from {list(_MODEL_REGISTRY)}")
    entry = _MODEL_REGISTRY[model_name]
    model = entry["cls"]()
    tokenizer = entry["tokenizer_loader"]()
    # Use task-specific overrides if available, else fall back to model defaults
    lang_name = entry["lang_tokenizer_name"]
    max_chunks = entry["max_train_chunks"]
    if task and model_name in _TASK_OVERRIDES and task in _TASK_OVERRIDES[model_name]:
        overrides = _TASK_OVERRIDES[model_name][task]
        lang_name = overrides.get("lang_tokenizer_name", lang_name)
        max_chunks = overrides.get("max_train_chunks", max_chunks)
    info = {
        "lang_tokenizer_name": lang_name,
        "max_train_chunks": max_chunks,
    }
    return model, tokenizer, info

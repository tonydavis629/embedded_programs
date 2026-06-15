import os
import random

import numpy as np
import torch
from transformers import AutoTokenizer, GPT2TokenizerFast, PreTrainedTokenizerBase

from .constants import HF_HOME, LANGUAGE_CHUNK_ROOT, LLAMA_MODEL_NAME, QWEN_MODEL_NAME, MODELS_ROOT, RESULTS_ROOT


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def setup_environment() -> None:
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_HOME / "hub"))
    os.environ.setdefault("HF_DATASETS_CACHE", str(HF_HOME / "datasets"))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    for path in (HF_HOME, MODELS_ROOT, RESULTS_ROOT, LANGUAGE_CHUNK_ROOT):
        path.mkdir(parents=True, exist_ok=True)



def load_tokenizer() -> PreTrainedTokenizerBase:
    tokenizer = GPT2TokenizerFast.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_llama_tokenizer() -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def load_qwen_tokenizer() -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(QWEN_MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer

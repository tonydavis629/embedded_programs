"""The attribute reader: a VLM looks at the bird once, and one cross-attention head turns its image
tokens into a *posterior over each attribute category* — the thing the ``bird_identifier`` tool would
otherwise be handed as committed strings.

One learned query per attribute category (``bill_shape``, ``primary_color``, ...) cross-attends the
VLM's image-token hidden states and emits logits over that category's values. Softmax gives a
distribution, and :class:`...compiled_models.bird.BirdIdentifier` scores species from it in the same
forward pass. Nothing commits until the species argmax at the very end.

Training is **answer-only**: the loss is ``-log P(gold species)``. No attribute is ever supervised —
the reader learns what to look for purely from which species the tool ends up scoring highest, which
is the same seam the arithmetic solver trains through.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from embedded_programs.core.token_select import gather_masked_tokens

VLM_PATH = "models/gemma4_e2b_it"
READ_PROMPT = ("Describe this bird's bill, wings, breast, belly, tail, head, colours, size and shape "
               "in detail.")


# ---------------------------------------------------------------------------------------------
# frozen / LoRA VLM forward -> image-token hidden states
# ---------------------------------------------------------------------------------------------
def load_vlm(path: str = VLM_PATH, device: str = "cuda", dtype=torch.bfloat16):
    from transformers import AutoModelForImageTextToText, AutoProcessor
    proc = AutoProcessor.from_pretrained(path, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        path, dtype=dtype, local_files_only=True).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, proc


IMAGE_TOKEN = {"gemma": "<|image|>", "qwen": "<|image_pad|>"}       # each family names it differently


def image_token_id(proc):
    """The backbone's image soft-token id, taken from the processor that built the inputs."""
    return proc.tokenizer.convert_tokens_to_ids(proc.image_token)


def prepare_vlm_inputs(proc, images, *, device="cuda", prompt=READ_PROMPT):
    """The fixed image/prompt recipe shared by caching and live inference."""
    convs = [[{"role": "user", "content": [{"type": "image", "image": im},
                                           {"type": "text", "text": prompt}]}] for im in images]
    return proc.apply_chat_template(convs, add_generation_prompt=True, tokenize=True,
                                      return_dict=True, return_tensors="pt", padding=True).to(device)


def image_tokens_from_inputs(model, inputs, *, read_layer, n_img, img_token_id):
    """Original full VLM forward and token selection; keeps the gradient graph intact."""
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    h = out.hidden_states[read_layer]                                  # [B, T, H]
    del out
    return gather_masked_tokens(h, inputs["input_ids"] == img_token_id, n_img)


def vlm_image_tokens(model, proc, images, *, read_layer: int, n_img: int = 300,
                     device: str = "cuda", prompt: str = READ_PROMPT):
    """Return image-token states ``[B,n_img,H]`` and mask, preserving order and gradients.

    Selection by token ID handles padding and aspect-ratio-dependent image lengths.
    Frozen feature caching should call this under ``torch.no_grad()``.
    """
    inputs = prepare_vlm_inputs(proc, images, device=device, prompt=prompt)
    return image_tokens_from_inputs(model, inputs, read_layer=read_layer, n_img=n_img,
                                    img_token_id=image_token_id(proc))


# ---------------------------------------------------------------------------------------------
# the read head
# ---------------------------------------------------------------------------------------------
class AttributeReadHead(nn.Module):
    """K learned category queries cross-attend the image tokens -> value logits ``[B, K, V]``.

    Each category gets its own output projection because the categories share no value vocabulary
    (``bill_shape`` has 9 values, ``primary_color`` 15); a single shared projection would force
    unrelated values onto the same output slot. Invalid padded value slots are masked to ``-inf`` so
    the softmax is over exactly that category's real values."""

    def __init__(self, *, n_cats: int, n_values: int, value_mask: torch.Tensor, hidden: int = 1536,
                 dim: int = 512, n_heads: int = 8, n_layers: int = 2):
        super().__init__()
        self.n_cats, self.n_values, self.dim, self.n_heads = n_cats, n_values, dim, n_heads
        self.query = nn.Parameter(torch.randn(n_cats, dim) * 0.02)
        self.kv_norm = nn.LayerNorm(hidden)
        self.k = nn.Linear(hidden, dim)
        self.v = nn.Linear(hidden, dim)
        self.layers = nn.ModuleList([_SelfAttnBlock(dim, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(dim)
        self.out = nn.Parameter(torch.randn(n_cats, dim, n_values) * (dim ** -0.5))
        self.out_bias = nn.Parameter(torch.zeros(n_cats, n_values))
        self.register_buffer("value_mask", value_mask.clone())         # [K, V]

    def _cross_attend(self, hidden: torch.Tensor, mask: torch.Tensor
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(context [B, K, D], attention [B, nh, K, T])`` — the one place the queries read the image."""
        B, T, _ = hidden.shape
        hn = self.kv_norm(hidden.float())
        K = self.k(hn).view(B, T, self.n_heads, -1).transpose(1, 2)     # [B, nh, T, hd]
        V = self.v(hn).view(B, T, self.n_heads, -1).transpose(1, 2)
        Q = self.query.expand(B, -1, -1).view(B, self.n_cats, self.n_heads, -1).transpose(1, 2)
        att = (Q @ K.transpose(-1, -2)) / (Q.shape[-1] ** 0.5)          # [B, nh, K, T]
        att = att.masked_fill(mask.view(B, 1, 1, T) < 0.5, float("-inf"))
        w = torch.softmax(att, -1)
        return (w @ V).transpose(1, 2).reshape(B, self.n_cats, self.dim), w

    def attention(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Where each category query looks, averaged over heads: ``[B, K, T]``, rows sum to 1.

        The image tokens keep the vision tower's row-major grid order, so this is a spatial map over
        the image once it is reshaped to that image's token grid (see ``...cub.grounding``)."""
        return self._cross_attend(hidden, mask)[1].mean(1)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``hidden`` ``[B, T, H]`` image-token states, ``mask`` ``[B, T]`` (1 = real). -> ``[B, K, V]``."""
        B = hidden.shape[0]
        ctx, _ = self._cross_attend(hidden, mask)
        for layer in self.layers:                                       # categories talk to each other
            ctx = layer(ctx)
        ctx = self.out_norm(ctx)
        logits = torch.einsum("bkd,kdv->bkv", ctx, self.out) + self.out_bias
        return logits.masked_fill(self.value_mask.expand_as(logits) == 0, float("-inf"))

    def posterior(self, hidden: torch.Tensor, mask: torch.Tensor, temperature: float = 1.0
                  ) -> torch.Tensor:
        """The per-category attribute distribution ``[B, K, V]`` handed to the compiled tool."""
        return torch.softmax(self(hidden, mask) / temperature, dim=-1)


class _SelfAttnBlock(nn.Module):
    """Self-attention + FFN over the K category slots: a bird's attributes are strongly correlated
    (a hummingbird-shaped body implies a needle bill), so the slots should not be read independently."""

    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, n_heads, batch_first=True)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim))
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.n1(x); x = x + self.attn(h, h, h, need_weights=False)[0]
        h = self.n2(x); return x + self.ffn(h)


__all__ = ["AttributeReadHead", "IMAGE_TOKEN", "image_token_id", "load_vlm", "vlm_image_tokens", "VLM_PATH", "READ_PROMPT"]

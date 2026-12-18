"""Inject a soft result virtual token by hooking the model's input embedding.

The result virtual token (:class:`ResultBridge` output) is a continuous vector
with no vocab id. Splicing it as ``inputs_embeds`` works on plain decoder LMs but
breaks on Gemma-4, whose Per-Layer-Embedding (PLE) path reverses the main
embedding to recover token ids — a non-vocab vector has no exact match and the
forward raises.

This injector sidesteps that uniformly: the sequence is fed as ordinary
``input_ids`` with a **placeholder** token id at the virtual-token position (so
PLE, attention, and KV-cache plumbing all run on real ids), and a forward hook on
the input-embedding module **overwrites only the main embedding value** at that
position with the bridge vector. For non-PLE models (e.g. Qwen) this is exactly
equivalent to an ``inputs_embeds`` splice; for Gemma-4 it additionally lets the
vtok feed the PLE context projection while the token-identity component comes
from the placeholder — a consistent injection.

The hook fires only on the prefill call (full-length sequence). Incremental
decode steps (sequence length 1 under a KV cache) are untouched, so generation
continues normally on the real answer tokens.
"""
from __future__ import annotations

import torch


class EmbedSplicer:
    """Context manager that overwrites embeddings at given positions with a vtok.

    Usage::

        with EmbedSplicer(model) as splicer:
            splicer.arm(vtok, pos, prefill_len)   # vtok [B,H], pos [B] long
            out = model(input_ids=..., attention_mask=...)        # train, or
            gen = model.generate(input_ids=..., attention_mask=...)  # infer

    ``pos`` is the column (in the prefill sequence) to overwrite per row;
    ``prefill_len`` guards the hook to the prefill call only.
    """

    def __init__(self, model) -> None:
        self.embed = model.get_input_embeddings()
        self._handle = None
        self.vtok: torch.Tensor | None = None
        self.pos: torch.Tensor | None = None
        self.prefill_len: int | None = None

    def arm(self, vtok: torch.Tensor, pos: torch.Tensor, prefill_len: int) -> None:
        self.vtok = vtok
        self.pos = pos.long()
        self.prefill_len = int(prefill_len)

    def disarm(self) -> None:
        self.vtok = self.pos = self.prefill_len = None

    def _hook(self, _module, inputs, output):
        if self.vtok is None:
            return output
        ids = inputs[0]
        # Only the prefill embeds the full sequence; skip incremental decode (len 1)
        # and any mismatched call.
        if ids.dim() != 2 or ids.shape[1] != self.prefill_len:
            return output
        out = output.clone()
        pos = self.pos.to(out.device)
        vtok = self.vtok.to(out.dtype)
        if pos.dim() == 1:                          # one vtok per row: pos [B], vtok [B,H]
            out[torch.arange(out.shape[0], device=out.device), pos] = vtok
        else:                                       # many per row: pos [B,P], vtok [B,P,H]
            out.scatter_(1, pos.unsqueeze(-1).expand(-1, -1, out.shape[-1]), vtok)
        return out

    def __enter__(self) -> "EmbedSplicer":
        self._handle = self.embed.register_forward_hook(self._hook)
        return self

    def __exit__(self, *exc) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self.disarm()


__all__ = ["EmbedSplicer"]

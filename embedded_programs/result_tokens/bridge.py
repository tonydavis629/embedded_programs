"""Read a compiled result back into the same LLM/VLM forward pass.

The prompt reserves an ordinary placeholder token after its public inputs. At the
read layer a tensor-only reader/program maps *only the prompt prefix* to result
features. A learned bridge replaces that placeholder's residual state. All later
layers and the native LM head then run normally. Real input IDs remain available
to Gemma's per-layer embeddings and to multimodal position handling.
"""
from __future__ import annotations

import torch
from torch import nn

from embedded_programs.core.lm_family import text_decoder


def left_pad_readback_inputs(inputs):
    """Move padding before a generation prompt and carry public slot indices with it."""
    result = dict(inputs)
    order = inputs['attention_mask'].argsort(dim=1, stable=True)
    inverse = order.argsort(dim=1)
    for key in ('input_ids', 'attention_mask', 'mm_token_type_ids'):
        if key in inputs:
            result[key] = inputs[key].gather(1, order)
    result['result_positions'] = inverse.gather(1, inputs['result_positions'][:, None]).squeeze(1)
    result['public_inputs'] = dict(inputs.get('public_inputs', {}))
    if 'step_positions' in result['public_inputs']:
        result['public_inputs']['step_positions'] = inverse.gather(1, result['public_inputs']['step_positions'])
    return result


class ResultTokenBridge(nn.Module):
    """A learned, vocabulary-independent projection of a compiled result distribution."""

    def __init__(self, result_dim: int, hidden_size: int, *, normalize_result=False):
        super().__init__()
        self.normalize_result = normalize_result
        self.projection = nn.Linear(result_dim, hidden_size)
        self.gain = nn.Parameter(torch.tensor(hidden_size ** .5))
        nn.init.normal_(self.projection.weight, std=.02)
        nn.init.zeros_(self.projection.bias)

    def forward(self, result):
        if self.normalize_result:
            # A beam executor returns subprobability mass. Its total coverage must
            # not drown out the relative answer evidence under the learned bias.
            result = result.float()
            result = result / result.sum(-1, keepdim=True).clamp_min(torch.finfo(result.dtype).tiny)
        value = self.projection(result.to(self.projection.weight.dtype))
        return self.gain * value / value.norm(dim=-1, keepdim=True).clamp_min(1e-6)


class ResultReadback(nn.Module):
    """Full backbone with an optional result token at an intermediate layer.

    ``program(hidden, input_ids, attention_mask, **public_inputs)`` receives no
    targets. Hidden states and token IDs outside each prompt are zeroed before
    that call, including all teacher-forced continuation positions. Dataset
    wrappers must pass only public tensor metadata (e.g. condition spans).
    Omitting ``result_positions`` runs the ordinary full language model.
    """

    def __init__(self, backbone, program, bridge, *, read_layer):
        super().__init__()
        self.backbone, self.program, self.bridge = backbone, program, bridge
        self.read_layer = read_layer
        if not 0 < read_layer < len(text_decoder(backbone).layers):
            raise ValueError('readback requires at least one layer after the read layer')

    def _injector(self, input_ids, attention_mask, positions, public_inputs):
        from embedded_programs.result_tokens.shared_kv import SharedKVReadback
        memory = SharedKVReadback(text_decoder(self.backbone), self.read_layer)

        def inject(_module, _args, kwargs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            # A cached decode processes one new token. Its earlier result already
            # lives in the upper layers' KV/recurrent state; never recompute it.
            if hidden.shape[1] != input_ids.shape[1]:
                memory.write(None, positions, kwargs)
                return output
            prefix = (torch.arange(hidden.shape[1], device=hidden.device)[None]
                      < positions[:, None]) & attention_mask.bool()
            result = self.program(hidden.masked_fill(~prefix[..., None], 0),
                                  input_ids.masked_fill(~prefix, 0), prefix, **public_inputs)
            token = self.bridge(result).to(hidden.dtype)
            memory.write(token, positions, kwargs)
            updated = hidden.scatter(1, positions[:, None, None].expand(-1, 1, hidden.shape[-1]),
                                     token[:, None])
            return (updated, *output[1:]) if isinstance(output, tuple) else updated
        return inject

    def forward(self, *, input_ids, attention_mask=None, result_positions=None,
                public_inputs=None, **kwargs):
        if result_positions is None:
            return self.backbone(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        layer = text_decoder(self.backbone).layers[self.read_layer - 1]
        handle = layer.register_forward_hook(self._injector(
            input_ids, attention_mask, result_positions, public_inputs or {}), with_kwargs=True)
        embed_handle = self._embedding_hook(input_ids, attention_mask, result_positions, public_inputs or {})
        try:
            return self.backbone(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        finally:
            handle.remove()
            if embed_handle is not None:
                embed_handle.remove()

    def _embedding_hook(self, ids, mask, positions, public):
        if not hasattr(self.program, 'embed_prompt'):
            return None

        def inject(_module, _args, output):
            if output.shape[1] != ids.shape[1]:
                return output
            return self.program.embed_prompt(output, mask, positions, **public)
        return self.backbone.get_input_embeddings().register_forward_hook(inject)

    @torch.no_grad()
    def generate(self, *, input_ids, attention_mask=None, result_positions=None,
                 public_inputs=None, **kwargs):
        """Inject once during prefill; native autoregressive generation speaks the result."""
        if result_positions is None:
            return self.backbone.generate(input_ids=input_ids, attention_mask=attention_mask, **kwargs)
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        layer = text_decoder(self.backbone).layers[self.read_layer - 1]
        handle = layer.register_forward_hook(self._injector(
            input_ids, attention_mask, result_positions, public_inputs or {}), with_kwargs=True)
        embed_handle = self._embedding_hook(input_ids, attention_mask, result_positions, public_inputs or {})
        try:
            return self.backbone.generate(input_ids=input_ids, attention_mask=attention_mask,
                                          use_cache=True, **kwargs)
        finally:
            handle.remove()
            if embed_handle is not None:
                embed_handle.remove()

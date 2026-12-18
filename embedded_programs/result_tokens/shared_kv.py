"""Write a result token into Gemma's reused attention memory without changing its reader."""
import torch


class SharedKVReadback:
    """Update only the reserved result position in already-computed shared K/V.

    Gemma can place every layer above the reader in its KV-sharing region. In
    that case overwriting a residual token alone has no path to other positions:
    their keys and values were computed before the injection. Project the same
    learned result vector with each original provider's frozen normalization and
    K/V projections, including its rotary position, then replace that one slot in
    the shared memory. Ordinary causal/sliding masks still control visibility.

    This object is local to one forward/generate invocation. During cached decode
    it reuses the prefill result; it neither reruns the reader nor changes the
    lower layers' original cache. Sliding windows naturally drop the result once
    its position leaves that window; full-attention memory retains it.
    """

    def __init__(self, decoder, read_layer):
        self.decoder = decoder
        # Transformers releases key Gemma's shared-memory dictionary either by
        # provider-layer index or by attention type. Normalize both layouts to
        # (dictionary key, provider layer) pairs.
        keys = []
        for layer in decoder.layers[read_layer:]:
            attention = getattr(layer, 'self_attn', None)
            if attention is None or not getattr(attention, 'is_kv_shared_layer', False):
                continue
            key = getattr(attention, 'kv_shared_layer_index', None)
            if key is None:
                key = attention.layer_type
            if key not in keys:
                keys.append(key)
        providers = []
        for key in keys:
            if isinstance(key, int):
                index = key
            else:
                matches = [index for index, layer in enumerate(decoder.layers[:read_layer])
                    if getattr(getattr(layer, 'self_attn', None), 'layer_type', None) == key
                    and getattr(layer.self_attn, 'store_full_length_kv', False)]
                if not matches:
                    continue
                index = matches[-1]
            if index < read_layer:
                providers.append((key, index))
        self.providers = tuple(providers)
        self.values = {}

    def write(self, token, positions, kwargs):
        if not self.providers:
            return
        from transformers.models.gemma4.modeling_gemma4 import apply_rotary_pos_emb

        shared = kwargs['shared_kv_states']
        if token is not None:
            position_ids = kwargs.get('position_ids')
            logical = (positions[:, None] if position_ids is None else
                       position_ids.expand(len(positions), -1).gather(1, positions[:, None]))
            for memory_key, index in self.providers:
                layer = self.decoder.layers[index]
                attention = layer.self_attn
                source = layer.input_layernorm(token[:, None])
                shape = (token.shape[0], 1, -1, attention.head_dim)
                raw_key = attention.k_proj(source).view(shape)
                raw_value = attention.v_proj(source).view(shape) if attention.v_proj is not None else raw_key
                key = attention.k_norm(raw_key)
                cos, sin = self.decoder.rotary_emb(source, logical, attention.layer_type)
                key = apply_rotary_pos_emb(key, cos, sin, unsqueeze_dim=2).transpose(1, 2)
                value = attention.v_norm(raw_value).transpose(1, 2)
                self.values[memory_key] = index, key, value
        for memory_key, (index, result_key, result_value) in self.values.items():
            key, value = shared[memory_key]
            past = kwargs.get('past_key_values')
            total = past.get_seq_length(index) if past is not None else key.shape[2]
            column = positions - (total - key.shape[2])
            visible = ((column >= 0) & (column < key.shape[2]))[:, None, None, None]
            indices = column.clamp(0, key.shape[2]-1)[:, None, None, None].expand_as(result_key)
            key = key.scatter(2, indices, torch.where(visible, result_key, key.gather(2, indices)))
            value = value.scatter(2, indices, torch.where(visible, result_value, value.gather(2, indices)))
            shared[memory_key] = key, value

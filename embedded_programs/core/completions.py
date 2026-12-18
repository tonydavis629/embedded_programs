"""Append observed continuation tokens while preserving all public model inputs."""
import torch


def append_completions(inputs, completions, *, pad_id):
    """Keep left-padded prompts intact; right-pad only their scored continuations.

    Image tensors and grids are passed through. Newly appended text positions have
    modality type zero, including padding. No answer or reward enters this operation.
    """
    ids, mask = inputs['input_ids'], inputs['attention_mask']
    width = max(map(len, completions))
    extra = ids.new_full((len(completions), width), pad_id)
    extra_mask = mask.new_zeros(len(completions), width)
    for i, tokens in enumerate(completions):
        extra[i, :len(tokens)] = ids.new_tensor(tokens)
        extra_mask[i, :len(tokens)] = 1
    full = dict(inputs)
    full['input_ids'] = torch.cat([ids, extra], 1)
    full['attention_mask'] = torch.cat([mask, extra_mask], 1)
    if 'mm_token_type_ids' in inputs:
        full['mm_token_type_ids'] = torch.cat([inputs['mm_token_type_ids'], torch.zeros_like(extra)], 1)
    return full

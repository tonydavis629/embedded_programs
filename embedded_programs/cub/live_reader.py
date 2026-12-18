"""Differentiable CUB image reader using the shared SPACE reader LoRA recipe."""
from PIL import Image
import torch
from torch import nn

from embedded_programs.core.token_select import gather_masked_tokens
from embedded_programs.cub.reader import prepare_vlm_inputs
from embedded_programs.core.lm_family import checkpoint_text_mlps, text_decoder, truncate_layers
from embedded_programs.superclevr.reader.vlm import attach_lora


def prepare_reader_backbone(model, *, read_layer, rank=16, alpha=32,
                            linear_attention=True, checkpointing=False):
    """Keep the raw read-layer residual and train only text LoRAs below it.

    Gemma's per-layer embeddings retain their original depth. Its shared-KV
    attention writes cannot be replayed safely, so checkpoint MLPs as CUB SFT does.
    """
    truncate_layers(model, read_layer)
    text_decoder(model).norm = nn.Identity()
    model = attach_lora(model, rank=rank, alpha=alpha, dropout=0.,
                        read_layer=read_layer, linear_attention=linear_attention)
    if checkpointing:
        if model.config.model_type.startswith('gemma'):
            checkpoint_text_mlps(model)
        else:
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    return model


def live_image_tokens(model, inputs, *, n_img, img_token_id):
    """Image residuals with the historical fp16 cache quantization, retaining gradients."""
    base = model.get_base_model() if hasattr(model, 'get_base_model') else model
    output = base.model(**inputs, use_cache=False)
    hidden, mask = gather_masked_tokens(output.last_hidden_state,
                                        inputs['input_ids'] == img_token_id, n_img)
    return hidden.to(torch.float16), mask.bool()


def image_inputs(processor, rows, *, device):
    """Decode public image paths with the exact frozen-cache prompt and processor."""
    images = []
    for row in rows:
        with Image.open(row['input']['image_path']) as source:
            images.append(source.convert('RGB'))
    inputs = prepare_vlm_inputs(processor, images, device=device)
    for image in images:
        image.close()
    return inputs

"""Fixed CUB attribute distributions, with both tool calls inside one forward pass."""
import time

import torch
from PIL import Image

from embedded_programs.cub.program import BirdIdentifier, load_bird_db
from embedded_programs.cub.reader import (IMAGE_TOKEN, AttributeReadHead, image_token_id,
    image_tokens_from_inputs, prepare_vlm_inputs)
from embedded_programs.superclevr.reader.vlm import limit_pixels
from embedded_programs.evaluation.inference import InferenceTimer


class CubReadout(torch.nn.Module):
    def __init__(self, head, tool, scale, *, temperature):
        super().__init__()
        self.head, self.tool, self.temperature = head, tool, temperature
        self.register_buffer('scale', scale.detach())

    def answer_law(self, posterior, *, mode):
        """Execute the selected readout; Soft retains gradients for in-pass adapters."""
        law = self.tool.commit(posterior) if mode == 'commit' else posterior
        return (self.tool(law) * self.scale).softmax(-1)

    @torch.no_grad()
    def forward(self, hidden, mask, *, profile=False, modes=('soft', 'commit')):
        def clock():
            if not profile:
                return 0.
            if hidden.is_cuda:
                torch.cuda.synchronize(hidden.device)
            return time.monotonic()
        began = clock()
        posterior = self.head.posterior(hidden.float(), mask.float(), self.temperature)
        timing = {'reader_seconds': clock() - began, 'execution_seconds': {}}
        result = {}
        for mode in modes:
            began = clock()
            probabilities = self.answer_law(posterior, mode=mode)
            confidence, prediction = probabilities.max(-1)
            result[mode] = {'pred': prediction, 'conf': confidence, 'probs': probabilities}
            timing['execution_seconds'][mode] = clock() - began
        return result | {'timing': timing}


def load_reader(checkpoint, *, database_root, hidden_size, device):
    from pathlib import Path
    saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
    args = saved['args']
    tool = BirdIdentifier(load_bird_db(Path(database_root)), rule=args['rule'])
    head = AttributeReadHead(n_cats=tool.n_cats, n_values=tool.n_values, value_mask=tool.value_mask,
        hidden=hidden_size, dim=args.get('dim', 512), n_layers=args.get('layers', 2))
    head.load_state_dict(saved['head'])
    return CubReadout(head, tool, saved['scale'], temperature=args.get('temperature', 1.)).to(device).eval()


class CubImageBackend:
    """Raw RGB images -> frozen VLM -> learned attributes -> one compiled readout.

    File paths only locate images: their class-bearing names never enter the prompt.
    Feature quantization reproduces the historical float16-cache/float32-head path.
    """
    def __init__(self, model, processor, reader, *, device, read_layer, n_img, max_image_pixels=None):
        self.model, self.processor, self.reader = model, processor, reader
        self.device, self.read_layer, self.n_img = device, read_layer, n_img
        self.img_token_id = image_token_id(processor)
        self.max_image_pixels = max_image_pixels
        if processor.image_token == IMAGE_TOKEN['qwen']:
            # Qwen smart-resizes by a pixel budget and CUB images are not one size, so every Qwen
            # CUB run declares it. Gemma has a fixed image grid and needs none.
            if max_image_pixels is None:
                raise KeyError('max_image_pixels')
            limit_pixels(processor, max_image_pixels)

    @torch.no_grad()
    def features(self, rows, timer):
        with timer.phase('image_loading'):
            images = []
            for row in rows:
                with Image.open(row['input']['image_path']) as source:
                    images.append(source.convert('RGB'))
        with timer.phase('preprocessing_and_transfer'):
            inputs = prepare_vlm_inputs(self.processor, images, device=self.device)
            for im in images:
                im.close()
        with timer.phase('vlm_features'):
            hidden, mask = image_tokens_from_inputs(self.model, inputs,
                read_layer=self.read_layer, n_img=self.n_img, img_token_id=self.img_token_id)
            hidden, mask = hidden.to(torch.float16), mask.bool()
            lengths = (inputs['input_ids'] == self.img_token_id).sum(-1)
            truncated = (lengths > self.n_img).tolist()
            counts = {'images': len(rows), 'prompt_tokens': int(inputs['attention_mask'].sum()),
                'image_tokens_available': int(lengths.sum()), 'image_tokens_read': int(mask.sum()),
                'image_tokens_dropped': int((lengths - self.n_img).clamp(min=0).sum()),
                'images_with_dropped_tokens': sum(truncated)}
        return hidden, mask, truncated, counts

    @torch.no_grad()
    def read(self, rows, hidden, mask, truncated, *, readout, timer):
        modes = ('soft', 'commit') if readout == 'paired' else (readout,)
        if any(m not in ('soft', 'commit') for m in modes):
            raise ValueError(f'unknown CUB readout: {readout}')
        output = self.reader(hidden, mask, modes=modes, profile=timer.enabled)
        if timer.enabled:
            timer.phases['attribute_reader'] = output['timing']['reader_seconds']
            timer.phases['compiled_executor'] = sum(output['timing']['execution_seconds'].values())
        with timer.phase('serialization'):
            result = []
            for mode in modes:
                for row, answer, confidence, capped in zip(rows, output[mode]['pred'].tolist(),
                        output[mode]['conf'].tolist(), truncated, strict=True):
                    result.append({'id': row['id'], 'group': row['metadata']['group'], 'readout': mode,
                        'pred': answer, 'conf': confidence, 'truncated': capped,
                        'confidence_kind': 'softmax_of_scaled_class_score'})
        return result

    @torch.no_grad()
    def predict(self, rows, *, readout, profile=False):
        timer = InferenceTimer(self.device, profile)
        hidden, mask, truncated, counts = self.features(rows, timer)
        result = self.read(rows, hidden, mask, truncated, readout=readout, timer=timer)
        return timer.finish(result, counts)

"""The shared frozen listing/vision pipeline, with no task labels or learned adapters."""
import torch

from embedded_programs.core.lm_family import eos_ids
from embedded_programs.superclevr.reader.listing_serializer import PROMPT, attribute_beliefs, first_tokens, serialize_listing
from embedded_programs.superclevr.reader.vlm import chat, inner_model, load_image, load_vlm, set_resolution


class FrozenScenePreprocessor:
    def __init__(self, *, model_path, device, scale, max_new):
        self.device, self.scale, self.max_new = device, scale, max_new
        self.model, self.processor = load_vlm(model_path, read_layer=None, device=device)
        self.model.eval()
        set_resolution(self.processor, scale)
        self.attribute_tokens = first_tokens(self.processor.tokenizer)

    @torch.no_grad()
    def listings(self, image_ids):
        images = [load_image(i, self.scale) for i in image_ids]
        inputs = chat(self.processor, images, [PROMPT] * len(images), generation=True, device=self.device)
        generated = self.model.generate(**inputs, max_new_tokens=self.max_new, do_sample=False, use_cache=True)
        tails = generated[:, inputs['input_ids'].shape[1]:].tolist()
        tokenizer = self.processor.tokenizer
        texts = [tokenizer.decode(tokens, skip_special_tokens=True).strip() for tokens in tails]
        beliefs = attribute_beliefs(self.model, self.processor, images, [PROMPT] * len(images), texts,
                                   self.device, self.attribute_tokens)
        listings = [serialize_listing(text, belief) for text, belief in zip(texts, beliefs)]
        stops = eos_ids(tokenizer, self.model)
        lengths = [min([len(tokens)] + [tokens.index(stop) + 1 for stop in stops if stop in tokens]) for tokens in tails]
        return listings, {'prompt_tokens': int(inputs['attention_mask'].sum()), 'generated_tokens': sum(lengths),
            'truncated': [len(tokens) == self.max_new and not any(stop in tokens for stop in stops) for tokens in tails]}

    @torch.no_grad()
    def features(self, image_ids):
        images = [load_image(i, self.scale) for i in image_ids]
        pixels = self.processor.image_processor(images=images, return_tensors='pt')
        features = inner_model(self.model).get_image_features(
            pixels['pixel_values'].to(self.device, torch.bfloat16), pixels['image_grid_thw'].to(self.device),
            return_dict=True).pooler_output
        return features

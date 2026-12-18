"""Native tool calls for the image datasets (CUB, Super-CLEVR) on either backbone.

The user turn is the image followed by the public text body; the tool schema goes
through the processor's chat template. Both Qwen3.5 and Gemma 4 take images natively.
"""
from pathlib import Path

import torch
from PIL import Image

from embedded_programs.core.completions import append_completions
from embedded_programs.core.lm_family import MODEL_PATHS, apply_lora
from embedded_programs.evaluation.paper_study.multimodal_text import MultimodalTextTool
from embedded_programs.evaluation.paper_study.native_tool import NativeCalls

CUB_BODY = ('Report the attributes of the bird in this image using bird_attributes. '
    'Include every named attribute. For each attribute, choose exactly one of its listed enum strings, '
    'spelled exactly as listed. Do not add color modifiers or use a value from another attribute. '
    'Use unknown when the attribute is not visible or you cannot choose a listed value.')


def continue_left_padded(inputs, prefixes, *, pad_id):
    """Append each row's reply prefix and left-pad again, so continued prompts of different
    lengths still batch. Image tensors are unchanged; appended tokens are text (type 0)."""
    keep = inputs['attention_mask'].bool()
    typed = 'mm_token_type_ids' in inputs
    rows = [(inputs['input_ids'][i][keep[i]].tolist() + p,
             (inputs['mm_token_type_ids'][i][keep[i]].tolist() + [0] * len(p)) if typed else None)
            for i, p in enumerate(prefixes)]
    width = max(len(ids) for ids, _ in rows)
    ids = inputs['input_ids'].new_full((len(rows), width), pad_id)
    mask = inputs['attention_mask'].new_zeros(len(rows), width)
    types = inputs['input_ids'].new_zeros(len(rows), width)
    for i, (tokens, kinds) in enumerate(rows):
        ids[i, width - len(tokens):] = ids.new_tensor(tokens)
        mask[i, width - len(tokens):] = 1
        if typed:
            types[i, width - len(tokens):] = ids.new_tensor(kinds)
    return dict(inputs) | {'input_ids': ids, 'attention_mask': mask} | ({'mm_token_type_ids': types} if typed else {})


class NativeImageTool(NativeCalls, MultimodalTextTool):
    def __init__(self, cfg):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.cfg, self.device = cfg, cfg['device']
        path = MODEL_PATHS[cfg['backbone']]
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = 'left'
        model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, local_files_only=True).to(self.device)
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.config.use_cache = False
        self.model = apply_lora(model, rank=cfg['lora_rank'], alpha=cfg['lora_alpha'], dropout=0.)
        if cfg.get('gradient_checkpointing'):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
            lr=cfg['learning_rate'], weight_decay=0., betas=(.9, .99))
        if cfg['task'] == 'cub':
            from embedded_programs.cub.program import load_bird_db
            from embedded_programs.cub.tool import CubTool
            self.db = load_bird_db(Path(cfg['database_root']))
            self.tool = CubTool(self.tokenizer, self.db, device=self.device)
            rules = dict(zip(self.db.categories, self.db.values))
        elif cfg['task'] == 'superclevr':
            from embedded_programs.superclevr.data.grammar import load_public_inventory
            from embedded_programs.superclevr.data.inputs import SuperClevrInputs
            from embedded_programs.superclevr.tool import SuperClevrTool
            self.inputs = SuperClevrInputs(cfg['input_audit'])
            self.tool = SuperClevrTool(load_public_inventory(cfg['public_grammar']), self.inputs, self.device)
            rules = self.tool.rules
        else:
            raise ValueError(f"no image input for {cfg['task']}")
        if cfg['backbone'] == 'qwen':
            # Qwen smart-resizes every image to its own default budget, so the image-token count
            # would vary per image and go unrecorded. Each Qwen image run states its budget:
            # Super-CLEVR derives it from its one fixed canvas and scale, CUB declares it outright
            # because CUB images are not all the same size. Gemma has a fixed grid and needs none.
            from embedded_programs.superclevr.reader.vlm import limit_pixels, set_resolution
            if cfg['task'] == 'superclevr':
                set_resolution(self.processor, cfg['image_scale'])
            else:
                limit_pixels(self.processor, cfg['max_image_pixels'])
        self.setup_native(cfg, rules=rules)
        self.prompt_tokens = 0

    @property
    def batcher(self):
        return self.prepare_batch

    def restore(self, directory):
        """Load trained adapters; a step-0 checkpoint of another backbone must be all-zero LoRA B."""
        weights = torch.load(Path(directory) / 'trainable.pt', map_location='cpu', weights_only=True)
        names = {n for n, p in self.model.named_parameters() if p.requires_grad}
        if set(weights) == names:
            return super().restore(directory)
        if any(float(v.abs().max()) for k, v in weights.items() if 'lora_B' in k):
            raise ValueError('checkpoint adapter differs from this backbone and is not the untrained identity')
        self.restored_identity = str(directory)

    def image_and_body(self, row):
        if self.cfg['task'] == 'cub':
            # Only decoded pixels enter the processor, never the class-bearing filename.
            with Image.open(row['input']['image_path']) as source:
                return source.convert('RGB'), CUB_BODY
        from embedded_programs.superclevr.reader.vlm import load_image
        return load_image(row['input']['image_index'], self.cfg['image_scale']), self.tool.body(row)

    def extend(self, item, tokens):
        row, prefix = item if isinstance(item, tuple) else (item, [])
        return row, prefix + tokens

    def prepare_batch(self, items, completions=None):
        """Items are public rows, or (row, reply prefix) pairs when a thought is continued."""
        pairs = [item if isinstance(item, tuple) else (item, []) for item in items]
        convs = []
        for row, _ in pairs:
            image, body = self.image_and_body(row)
            convs.append([{'role': 'user', 'content': [{'type': 'image', 'image': image}, {'type': 'text', 'text': body}]}])
        inputs = self.processor.apply_chat_template(convs, tools=[self.schema], add_generation_prompt=True,
            tokenize=True, return_dict=True, return_tensors='pt', processor_kwargs={'padding': True},
            enable_thinking=self.thinking).to(self.device)
        if any(prefix for _, prefix in pairs):
            inputs = continue_left_padded(inputs, [prefix for _, prefix in pairs], pad_id=self.tokenizer.pad_token_id)
        self.prompt_tokens += int(inputs['attention_mask'].sum())
        if completions is None:
            return inputs
        width = inputs['input_ids'].shape[1]
        return append_completions(inputs, completions, pad_id=self.tokenizer.pad_token_id), [width] * len(pairs)

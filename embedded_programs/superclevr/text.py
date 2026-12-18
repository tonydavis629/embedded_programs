"""Multimodal GRPO and argument SFT with the same public Super-CLEVR tool."""
import torch

from embedded_programs.core.completions import append_completions
from embedded_programs.core.lm_family import MODEL_PATHS
from embedded_programs.superclevr.reader.text_baseline import with_prefixes
from embedded_programs.superclevr.reader.vlm import (
    attach_lora, chat, load_image, load_vlm, lora_kwargs, set_resolution, vision_tokens,
)
from embedded_programs.evaluation.paper_study.multimodal_text import MultimodalTextTool
from embedded_programs.superclevr.data.grammar import load_public_inventory
from embedded_programs.superclevr.data.inputs import SuperClevrInputs
from embedded_programs.superclevr.tool import SuperClevrTool


def validate_text_control(cfg):
    """These controls are GRPO or argument SFT, on any backbone the study loads."""
    if cfg['method'] not in ('GRPO', 'SFT'):
        raise ValueError('Super-CLEVR text controls are GRPO or argument SFT')
    if cfg['backbone'] not in MODEL_PATHS:
        raise ValueError(f"unknown Super-CLEVR backbone {cfg['backbone']}")


class SuperClevrTextTool(MultimodalTextTool):
    def __init__(self, cfg):
        validate_text_control(cfg)
        self.cfg, self.device = cfg, cfg['device']
        self.inputs = SuperClevrInputs(cfg['input_audit'])
        self.tool = SuperClevrTool(load_public_inventory(cfg['public_grammar']), self.inputs, self.device)
        backbone = cfg['backbone']
        model, self.processor = load_vlm(MODEL_PATHS[backbone], read_layer=None, device=self.device)
        set_resolution(self.processor, cfg['image_scale'], backbone=backbone)
        self.tokenizer = self.processor.tokenizer
        self.model = attach_lora(model, rank=cfg['lora_rank'], alpha=cfg['lora_alpha'], dropout=0.,
                                 read_layer=None, **lora_kwargs(backbone))
        if cfg.get('gradient_checkpointing'):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
            lr=cfg['learning_rate'], weight_decay=0., betas=(.9, .99))
        self.instruction = self.tool.instruction
        self.end_id = vision_tokens(self.processor, backbone).turn_end
        self.prompt_tokens = 0

    def runtime_metadata(self):
        return super().runtime_metadata() | {
            'objective': 'argument_token_nll_per_example' if self.cfg['method'] == 'SFT' else 'binary_answer_reward',
            'instruction': self.instruction, 'public_grammar': self.cfg['public_grammar'],
            'input_audit': self.cfg['input_audit'], 'image_scale': self.cfg['image_scale'],
            'modality': 'image pixels, grids and modality types used by generation, policy and reference',
            'response_prefix': self.cfg.get('response_prefix', ''), 'stop_strings': self.cfg.get('stop_strings'),
            'confidence_kind': 'sequence geometric mean probability; requires development calibration',
            'readiness': 'pilot only; GPU format, gradient, memory and preprocessing-cost gates outstanding'}

    def prompts(self, rows):
        # Public rows remain opaque until the processor builds an image/text batch.
        return rows

    def prepare_batch(self, rows, completions=None):
        images = [load_image(r['input']['image_index'], self.cfg['image_scale']) for r in rows]
        texts = [self.instruction + '\n' + self.tool.body(r) for r in rows]
        inputs = chat(self.processor, images, texts, generation=True, device=self.device)
        prefix = self.cfg.get('response_prefix', '')
        if prefix:
            ids = self.tokenizer.encode(prefix, add_special_tokens=False)
            inputs = with_prefixes(inputs, [ids] * len(rows), self.tokenizer.pad_token_id)
        self.prompt_tokens += int(inputs['attention_mask'].sum())
        if completions is None:
            return inputs
        width = inputs['input_ids'].shape[1]
        return append_completions(inputs, completions, pad_id=self.tokenizer.pad_token_id), [width] * len(rows)

    def execute_many(self, rows, completions):
        texts = [self.cfg.get('response_prefix', '') + self.tokenizer.decode(c, skip_special_tokens=True)
                 for c in completions]
        return self.tool.execute_many(rows, texts)


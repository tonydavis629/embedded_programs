"""Gemma E4B image-conditioned argument SFT and answer-reward text GRPO for CUB."""
from pathlib import Path

import torch
from PIL import Image

from embedded_programs.cub.program import load_bird_db
from embedded_programs.core.completions import append_completions
from embedded_programs.cub.reader import load_vlm, prepare_vlm_inputs
from embedded_programs.core.lm_family import MODEL_PATHS, apply_lora, checkpoint_text_mlps
from embedded_programs.cub.tool import CubTool, instruction
from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.evaluation.paper_study.multimodal_text import MultimodalTextTool


class CubTextTool(MultimodalTextTool):
    def __init__(self, cfg):
        if cfg['backbone'] != 'gemma' or cfg['vlm'] != MODEL_PATHS['gemma']:
            raise ValueError('the CUB comparison requires Gemma E4B throughout')
        if cfg['response_prefix'] != 'B ' or cfg['micro_batch'] != 1 or cfg['inference_gen_batch'] != 1:
            raise ValueError('CUB uses B arguments and unpadded single-image gradient/inference calls')
        if cfg['method'] == 'GRPO' and cfg['G'] % cfg['gen_batch']:
            raise ValueError('rollout batches must stay within one image group')
        self.cfg, self.device = cfg, cfg['device']
        for entry in cfg['database_identity']:
            if file_digest(entry['path']) != entry['sha256']:
                raise ValueError('CUB species database or attribute vocabulary changed')
        model, self.processor = load_vlm(cfg['vlm'], device=self.device)
        self.tokenizer = self.processor.tokenizer
        self.tokenizer.padding_side = 'left'
        self.model = apply_lora(model, rank=cfg['lora_rank'], alpha=cfg['lora_alpha'], dropout=0.)
        if cfg.get('mlp_checkpointing'):
            checkpoint_text_mlps(self.model)
        self.model.config.use_cache = False
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
            lr=cfg['learning_rate'], weight_decay=0., betas=(.9, .99))
        db = load_bird_db(Path(cfg['database_root']))
        self.instruction = instruction(db)
        self.tool = CubTool(self.tokenizer, db, device=self.device)
        self.constraint = None
        if cfg.get('constrain_arguments'):
            from embedded_programs.training.argument_constraints import NumericCallConstraint
            self.constraint = NumericCallConstraint(self.tokenizer, [len(v) for v in db.values]).to(self.device)
        self.end_id = self.tokenizer.convert_tokens_to_ids('<turn|>')
        self.prefix = self.tokenizer.encode(cfg['response_prefix'], add_special_tokens=False)
        self.prompt_tokens = 0

    def runtime_metadata(self):
        return super().runtime_metadata() | {
            'objective': 'human_attribute_token_nll' if self.cfg['method'] == 'SFT' else 'binary_species_answer_reward',
            'vlm': self.cfg['vlm'], 'instruction': self.instruction,
            'modality': 'raw RGB image through E4B vision tower in generation, policy and reference',
            'vision_training': 'frozen; LoRA on text attention/MLP only',
            'argument_constraints': 'public numeric grammar in generation, policy/reference likelihood and confidence'
                if self.constraint is not None else 'none',
            'rule': 'loglik, same 200-species database as SPACE',
            'unknown_policy': '0 masks a category; all-unknown call has no answer',
            'difference_from_space': 'text can omit unknown categories; SPACE reports all 28',
            'padding': 'none; generation groups repeat one image, inference/gradient microbatch one',
            'confidence_kind': 'sequence geometric mean probability; development calibration reported separately'}

    def prepare_batch(self, rows, completions=None):
        images = []
        for row in rows:
            # Only decoded pixels enter the processor, never the class-bearing filename.
            with Image.open(row['input']['image_path']) as source:
                images.append(source.convert('RGB'))
        try:
            inputs = prepare_vlm_inputs(self.processor, images, device=self.device, prompt=self.instruction)
        finally:
            for image in images:
                image.close()
        if not bool(inputs['attention_mask'].all()):
            raise ValueError('CUB image batches must be unpadded to preserve Gemma predictions')
        inputs = append_completions(inputs, [self.prefix] * len(rows), pad_id=self.tokenizer.pad_token_id)
        self.prompt_tokens += int(inputs['attention_mask'].sum())
        if completions is None:
            return inputs
        width = inputs['input_ids'].shape[1]
        return append_completions(inputs, completions, pad_id=self.tokenizer.pad_token_id), [width] * len(rows)

    def execute_many(self, rows, completions):
        return self.tool.execute_many(rows, completions)

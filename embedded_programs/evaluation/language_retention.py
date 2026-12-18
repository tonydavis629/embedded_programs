"""Token-weighted causal language loss; reference tokens never enter a result reader.

Also the corpus readers and checkpoint loaders the language-retention measurement shares with
the result-readback trainer.
"""
from dataclasses import dataclass
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.core.lm_family import load_causal_lm


@dataclass
class TokenNLL:
    """Accumulate summed negative log likelihood before exponentiating once."""

    nll: float = 0.
    tokens: int = 0

    def update(self, logits, token_ids, attention_mask, *, score_mask=None):
        active = attention_mask[:, 1:].bool() & attention_mask[:, :-1].bool()
        if score_mask is not None:
            active &= score_mask[:, 1:].bool()
        loss = F.cross_entropy(logits[:, :-1][active].float(), token_ids[:, 1:][active],
                               reduction='sum')
        self.nll += float(loss.detach())
        self.tokens += int(active.sum())

    def result(self):
        if not self.tokens:
            raise ValueError('perplexity requires scored tokens')
        return {'perplexity': math.exp(self.nll / self.tokens), 'mean_nll': self.nll / self.tokens,
                'total_nll': self.nll, 'scored_tokens': self.tokens}


def corpus_texts(cfg, split):
    """Fixed raw paragraphs from separate pretraining train/development/test files."""
    from datasets import Dataset

    root = Path(cfg['arrow_root'])
    files = sorted(root.glob(f'wikitext-{split}*.arrow'))
    texts = []
    for path in files:
        data = Dataset.from_file(str(path))
        for row in data:
            text = row['text']
            if len(text.strip()) >= cfg['min_characters']:
                texts.append(text)
                if len(texts) == cfg[f'{split}_paragraphs']:
                    return texts
    raise ValueError(f'insufficient {split} paragraphs')


def encode_corpus(tokenizer, texts, max_length):
    """Use native BOS handling; each paragraph starts a fresh causal context."""
    examples = tokenizer(texts, add_special_tokens=True, truncation=True,
                         max_length=max_length)['input_ids']
    bos = tokenizer.bos_token_id
    return [([bos] + ids if bos is not None and ids[0] != bos else ids)[:max_length]
            for ids in examples]


def restore_cub_reader_lora(model, checkpoint):
    """Restore a live CUB reader on the full stack, retaining upper speaker layers."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from embedded_programs.superclevr.reader.vlm import attach_lora

    saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
    if 'lora' not in saved:
        return model, None
    cfg = saved['args']
    model = attach_lora(model, rank=cfg['lora_rank'], alpha=cfg['lora_alpha'],
        dropout=0., read_layer=cfg['read_layer'], linear_attention=cfg.get('linear_attention', True))
    if set(get_peft_model_state_dict(model)) != set(saved['lora']):
        raise ValueError('CUB reader LoRA projections differ from the saved checkpoint')
    set_peft_model_state_dict(model, saved['lora'])
    return model.eval(), {'path':str(checkpoint), 'sha256':file_digest(checkpoint),
        'read_layer':cfg['read_layer'], 'full_text_depth_preserved':True}


def load_checkpoint(entry, device):
    """Restore adapters onto the complete pretrained stack, including unused upper layers."""
    from peft import LoraConfig, PeftModel, get_peft_model

    if entry.get('task') in ('cub', 'superclevr'):
        from embedded_programs.superclevr.reader.vlm import load_vlm
        model, processor = load_vlm(entry['base'], read_layer=None, device=device)
        tokenizer = processor.tokenizer
        tokenizer.padding_side = 'right'
    else:
        model, tokenizer = load_causal_lm(entry['base'], device=device, padding_side='right')
    checkpoint = entry.get('checkpoint')
    evidence = {'base': entry['base'], 'checkpoint': checkpoint}
    if entry.get('task') == 'cub' and entry.get('feature_checkpoint'):
        model, reader_lora = restore_cub_reader_lora(model, entry['feature_checkpoint'])
        if reader_lora:
            evidence['reader_lora'] = reader_lora
    if not checkpoint:
        return model.eval(), tokenizer, evidence
    path = Path(checkpoint)
    if path.is_dir():
        model = PeftModel.from_pretrained(model, path, local_files_only=True)
        evidence['sha256'] = {name: file_digest(path / name) for name in
                              ('adapter_model.safetensors', 'adapter_config.json')}
    else:
        weights = torch.load(path, map_location='cpu', weights_only=True)
        trunk = {name.removeprefix('trunk.'): value for name, value in weights.items()
                 if name.startswith('trunk.')}
        if not trunk:
            raise ValueError(f'checkpoint has no trunk weights: {path}')
        # Historical readers targeted different subsets of Qwen's linear-attention
        # projections. Restore exactly the projections present in the saved adapter.
        targets = sorted({name.removeprefix('base_model.model.').split('.lora_')[0]
                          for name in trunk if '.lora_' in name})
        model = get_peft_model(model, LoraConfig(r=entry['lora_rank'],
            lora_alpha=entry['lora_alpha'], lora_dropout=0., bias='none',
            task_type='CAUSAL_LM', target_modules=targets))
        parameters = dict(model.named_parameters())
        expected = {n for n, p in parameters.items() if p.requires_grad}
        if set(trunk) != expected:
            raise ValueError(f'adapter parameter mismatch: missing={expected-set(trunk)}, extra={set(trunk)-expected}')
        with torch.no_grad():
            for name, value in trunk.items():
                parameters[name].copy_(value)
        evidence['sha256'] = file_digest(path)
    return model.eval(), tokenizer, evidence


def batches(examples, pad_id, batch_size, device):
    for start in range(0, len(examples), batch_size):
        chunk = examples[start:start + batch_size]
        width = max(map(len, chunk))
        ids = torch.full((len(chunk), width), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for row, tokens in enumerate(chunk):
            ids[row, :len(tokens)] = torch.tensor(tokens, device=device)
            mask[row, :len(tokens)] = 1
        yield ids, mask


@torch.no_grad()
def evaluate(model, tokenizer, examples, *, batch_size, device):
    meter = TokenNLL()
    for ids, mask in batches(examples, tokenizer.pad_token_id, batch_size, device):
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        meter.update(logits, ids, mask)
    return meter.result()


@torch.no_grad()
def paragraph_losses(model, examples, *, pad_id, batch_size, device):
    """Retain each fresh paragraph's summed loss for paragraph-level uncertainty."""
    rows = []
    for ids, mask in batches(examples, pad_id, batch_size, device):
        logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
        for i in range(len(ids)):
            meter = TokenNLL()
            meter.update(logits[i:i+1], ids[i:i+1], mask[i:i+1])
            rows.append(meter.result())
        del logits
    return rows


def paragraph_perplexity(rows, *, n_boot, seed):
    """Resample whole paragraphs; exponentiate their pooled token-weighted loss."""
    import numpy as np
    nll = np.array([r['total_nll'] for r in rows])
    tokens = np.array([r['scored_tokens'] for r in rows])
    draws = np.random.default_rng(seed).integers(len(rows), size=(n_boot, len(rows)))
    boot = np.exp(nll[draws].sum(1) / tokens[draws].sum(1))
    return {'perplexity': float(np.exp(nll.sum()/tokens.sum())),
            'ci95': np.quantile(boot, [.025, .975]).tolist(),
            'total_nll': float(nll.sum()), 'scored_tokens': int(tokens.sum()),
            'n_paragraphs': len(rows)}

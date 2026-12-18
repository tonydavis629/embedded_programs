"""SAT SPACE with exact shared-pool exposure and public-only verdicts.

Two declared training objectives share one reader, one beam and one compiled solver:
the coordinate-argument cross entropy on reference clauses (``program: direct``), and
the answer-only negative log-likelihood of the verdict bit (``program: none``).
"""
import json
from pathlib import Path

import torch

from embedded_programs.evaluation.paper_study.backends import Backend
from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs, read_jsonl


class SatSpace(Backend):
    def __init__(self, cfg):
        from embedded_programs.core.lm_family import load_causal_lm, apply_lora
        from embedded_programs.sat.reader.extractor import SpanPoolHead
        from embedded_programs.sat.reader.condition_spans import SatConditionSpans
        from embedded_programs.sat.reader.verdict_marginal import PairedSatReader
        from embedded_programs.sat.program import DPLL

        self.cfg, self.device = cfg, cfg['device']
        trunk, self.tokenizer = load_causal_lm(cfg['base_model_name_or_path'],
            device=self.device, padding_side='right', local_files_only=True)
        trunk.config.use_cache = False
        trunk = apply_lora(trunk, rank=cfg['lora_rank'], alpha=cfg['lora_alpha'],
            dropout=cfg['lora_dropout'], layers=range(cfg['read_layer']))
        head = SpanPoolHead(trunk.get_input_embeddings().weight.shape[-1],
            tuple(cfg['head_class_counts']), hidden=cfg['head_hidden']).to(self.device).float()
        self.model = torch.nn.ModuleDict({'trunk': trunk, 'head': head})
        self.optimizer = torch.optim.AdamW([
            {'params': [p for p in trunk.parameters() if p.requires_grad], 'lr': cfg['learning_rate']},
            {'params': head.parameters(), 'lr': cfg['head_learning_rate'], 'weight_decay': cfg['weight_decay']}])
        solver = DPLL(n_max=cfg['n_max'], m_max=cfg['m_max'],
            k_max=cfg['k_max'], d_max=cfg['d_max'], max_steps=cfg['solver_max_steps'])
        self.reader = PairedSatReader(trunk, head, SatConditionSpans(self.tokenizer, m_max=cfg['m_max']),
            solver, read_layer=cfg['read_layer'], k=32).to(self.device)
        self._items = None

    @property
    def answer_only(self):
        return self.cfg['supervision']['program'] == 'none'

    def runtime_metadata(self):
        recipe = ('Same reader, beam and compiled solver as the program-supervised run; the only '
                  'training signal is the SAT/UNSAT bit scored through the deployed top-K marginal.'
                  if self.answer_only else
                  'Existing factorized coordinate head and training losses; fixed one-pass final weights; compiled public-input SAT inference.')
        return super().runtime_metadata() | {
            'objective': 'verdict_marginal_nll' if self.answer_only else 'coordinate_argument_cross_entropy',
            'program_supervision': self.cfg['supervision']['program'],
            'head_class_counts': self.cfg['head_class_counts'],
            'training_beam_k': self.reader.k, 'recipe': recipe}

    def training_items(self):
        """Read the audited training annotations lazily; evaluation never calls this."""
        if self._items is None:
            from embedded_programs.sat.reader.training import ExtractorConfig, _gen_cfg, prepare
            from embedded_programs.sat.reader.extractor import coord_class_counts

            source = self.cfg['training_source']
            if file_digest(source['path']) != source['sha256']:
                raise ValueError('SAT training annotations changed')
            original = ExtractorConfig(**self.cfg['original_training_config'])
            items = prepare(read_jsonl(source['path']), self.tokenizer, _gen_cfg(original), original.max_seq_len)
            public = load_inputs(json.loads(Path(self.cfg['manifest']).read_text()), 'train')
            if [r['id'] for r in items] != [r['id'] for r in public]:
                raise ValueError('SPACE and text methods must use exactly the same eligible SAT pool')
            if tuple(coord_class_counts([r['tgt'] for r in items])) != tuple(self.cfg['head_class_counts']):
                raise ValueError('SAT head dimensions differ from training-only class counts')
            self._items = {r['id']: r for r in items}
        return self._items

    def answer_step(self, rows, labels):
        """One update from verdict bits alone.

        Prompts come from the same public builder inference uses, so no reference formula
        reaches the loss, the reader's inputs or the beam. One question per micro-batch and
        eight per update, matching the program-supervised run's shape.
        """
        from embedded_programs.gsm8k.data.answer_only import pad_ids
        from embedded_programs.sat import readout as sat_readout

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total, tokens, records = 0., 0, []
        for row in rows:
            prompt = sat_readout.prompt_ids(self.tokenizer, row)
            tokens += len(prompt)
            if len(prompt) > self.cfg['max_seq_len']:
                records.append({'hypotheses': 0, 'retained_mass': 0., 'degenerate': True,
                                'unresolved': True, 'no_conditions': True, 'over_length': True})
                continue
            ids, mask = pad_ids([prompt], int(self.tokenizer.pad_token_id))
            losses, stats = self.reader.answer_nll(ids.to(self.device), mask.to(self.device),
                                                   [labels[row['id']]['answer']])
            records.extend(stats)
            if losses:
                loss = torch.stack(losses).sum()
                (loss / len(rows)).backward()
                total += float(loss.detach()) / len(rows)
        scored = [r for r in records if not r['unresolved']]
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg['max_grad_norm'])
        self.optimizer.step()
        return {'loss': total, 'grad_norm': float(norm), 'tokens': tokens,
                'prompt_tokens': tokens, 'generated_tokens': 0, 'backward_tokens': tokens,
                'lora_grad_norm': self._grad_norm('trunk.'), 'head_grad_norm': self._grad_norm('head.'),
                'examples_with_gradient': sum(not r['degenerate'] for r in scored),
                'retained_mass': sum(r['retained_mass'] for r in scored) / max(1, len(scored)),
                'degenerate_rate': sum(r['degenerate'] for r in scored) / max(1, len(scored)),
                'unresolved_rate': sum(r['unresolved'] for r in records) / len(records),
                'mean_hypotheses': sum(r['hypotheses'] for r in scored) / max(1, len(scored)),
                'p_verdict': sum(r.get('p_verdict', 0.) for r in scored) / max(1, len(scored))}

    def _grad_norm(self, prefix):
        """Gradient norm over one module's trainable parameters, before clipping."""
        parts = [p.grad.detach().float().square().sum() for name, p in self.model.named_parameters()
                 if name.startswith(prefix) and p.requires_grad and p.grad is not None]
        return float(torch.stack(parts).sum().sqrt()) if parts else 0.

    def step(self, rows, labels):
        if self.answer_only:
            return self.answer_step(rows, labels)
        from embedded_programs.sat.reader.training import _forward_spans, _coref_loss
        from embedded_programs.sat.reader.extractor import head_loss

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        items, total_loss, tokens = self.training_items(), 0., 0
        # Original extractor uses one question per microbatch and eight per update.
        for row in rows:
            item = items[row['id']]
            logits, targets = _forward_spans(self.model['trunk'], self.model['head'], [item],
                self.cfg['read_layer'], self.device, self.tokenizer.pad_token_id)
            loss = head_loss(logits, targets)
            if self.cfg['w_coref']:
                loss = loss + self.cfg['w_coref'] * _coref_loss(logits, [item], self.device)
            (loss / len(rows)).backward()
            total_loss += float(loss.detach()) / len(rows)
            tokens += len(item['ids'])
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg['max_grad_norm'])
        self.optimizer.step()
        return {'loss': total_loss, 'grad_norm': float(norm), 'tokens': tokens,
                'prompt_tokens': tokens, 'generated_tokens': 0, 'backward_tokens': tokens}

    @torch.no_grad()
    def predict(self, rows, *, readout=None, profile=False):
        from embedded_programs.sat.readout import predict_batch

        self.model.eval()
        self.reader.eval()
        outputs, _ = predict_batch(self.reader, self.tokenizer, rows,
            self.cfg | {'readout': readout or 'paired'})
        return outputs['32']

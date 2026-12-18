"""Shared image-conditioned argument SFT, text GRPO and frozen prediction export."""
import math
import torch

from embedded_programs.superclevr.reader.text_baseline import target_text_nll
from embedded_programs.training.grpo_text import advantages, expand_advantages, generate, seq_logprobs, train_step
from embedded_programs.evaluation.paper_study.backends import Backend, completion_truncated
from embedded_programs.evaluation.inference import InferenceTimer


class MultimodalTextTool(Backend):
    """Subclasses supply image preparation and the task's compiled argument executor."""
    def step(self, rows, labels):
        self.prompt_tokens = 0
        if self.cfg['method'] == 'SFT':
            targets = self.sft_targets(rows, labels)
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            total = 0.
            for start in range(0, len(rows), self.cfg['micro_batch']):
                chunk = targets[start:start + self.cfg['micro_batch']]
                inputs = self.prepare_batch(rows[start:start + self.cfg['micro_batch']])
                loss = target_text_nll(self.model, self.tokenizer, inputs, chunk, end_id=self.end_id, per_example=True)
                weight = len(chunk) / len(rows)
                (loss * weight).backward()
                total += float(loss.detach()) * weight
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
            self.optimizer.step()
            n_target = sum(len(self.tokenizer.encode(t, add_special_tokens=False)) + 1 for t in targets)
            tokens = self.prompt_tokens + n_target
            return {'loss': total, 'grad_norm': float(norm), 'tokens': tokens, 'prompt_tokens': self.prompt_tokens,
                    'target_tokens': n_target, 'generated_tokens': 0, 'backward_tokens': tokens}
        self.model.eval()
        group = self.cfg['G']
        expanded_rows = [r for r in rows for _ in range(group)]
        completions = generate(self.model, self.tokenizer, expanded_rows, max_new=self.cfg['max_new'],
            batch=self.cfg['gen_batch'], device=self.device, sample=True, temperature=self.cfg['temperature'],
            include_eos=True, stop_strings=self.cfg.get('stop_strings'), prepare_batch=self.prepare_batch,
            constraint=getattr(self, 'constraint', None))
        generated_prompts = self.prompt_tokens
        predictions = self.execute_many(expanded_rows, completions)
        # Only the isolated training reward boundary reads final-answer labels.
        from embedded_programs.evaluation.paper_study.supervision import answer_correct
        rewards = [float(answer_correct(self.cfg['task'], p, labels[r['id']]['answer']))
                   for r, p in zip(expanded_rows, predictions)]
        credit = advantages(rewards, G=group, baseline='mean_center')
        token_credit = expand_advantages(credit, completions)
        self.model.train()
        stats = train_step(self.model, self.tokenizer, self.optimizer,
            list(zip(expanded_rows, completions, token_credit)), micro=self.cfg['micro_batch'],
            w_kl=self.cfg['w_kl'], device=self.device, prepare_batch=self.prepare_batch,
            constraint=getattr(self, 'constraint', None))
        generated = sum(map(len, completions))
        policy_tokens = self.prompt_tokens - generated_prompts + generated
        tokens = generated_prompts + generated + policy_tokens * (1 + int(self.cfg['w_kl'] > 0))
        return {**stats, 'reward': sum(rewards) / len(rewards), 'tokens': tokens,
            'prompt_tokens': generated_prompts, 'generated_tokens': generated, 'backward_tokens': policy_tokens,
            'nonzero_advantage_rate': sum(a != 0 for a in credit) / len(credit),
            'valid_call_rate': sum(p is not None for p in predictions) / len(predictions),
            'sample_text': self.tokenizer.decode(completions[0], skip_special_tokens=True)}

    def complete(self, items, rows):
        return generate(self.model, self.tokenizer, items, max_new=self.cfg['max_new'],
            batch=self.cfg.get('inference_gen_batch', self.cfg['gen_batch']), device=self.device, sample=False,
            include_eos=True, stop_strings=self.cfg.get('stop_strings'), prepare_batch=self.prepare_batch,
            constraint=getattr(self, 'constraint', None))

    def truncated(self, completion):
        return completion_truncated(completion, self.tokenizer, max_new=self.cfg['max_new'], eos=self.stops,
                                    stop_strings=self.cfg.get('stop_strings'))

    def decode(self, tokens):
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    @torch.no_grad()
    def predict(self, rows, *, readout=None, profile=False):
        if readout not in (None, 'text'):
            raise ValueError(f'unknown multimodal text readout: {readout}')
        self.model.eval()
        timer = InferenceTimer(self.device, profile)
        self.prompt_tokens = 0
        with timer.phase('generation_and_image_preparation'):
            completions = self.complete(rows, rows)
        counts = {'prompt_tokens': self.prompt_tokens, 'generated_tokens': sum(map(len, completions)),
                  'confidence_input_tokens': 0, 'confidence_scored_tokens': 0, 'confidence_reencoded_images': 0}
        with timer.phase('execution'):
            values = self.execute_many(rows, completions)
        predictions = []
        for row, completion, value in zip(rows, completions, values):
            confidence = 0.
            with timer.phase('confidence'):
                if completion:
                    inputs, lengths = self.prepare_batch([row], [completion])
                    ids, mask = inputs.pop('input_ids'), inputs.pop('attention_mask')
                    lp, comp = seq_logprobs(self.model, ids, mask, lengths,
                        **({'constraint': self.constraint} if getattr(self, 'constraint', None) is not None else {}), **inputs)
                    confidence = math.exp(float(lp.sum()) / int(comp.sum()))
                    counts['confidence_input_tokens'] += int(mask.sum())
                    counts['confidence_scored_tokens'] += int(comp.sum())
                    counts['confidence_reencoded_images'] += 1
            with timer.phase('serialization'):
                predictions.append({'id': row['id'], 'readout': 'text', 'pred': value, 'conf': confidence,
                    'confidence_kind': 'sequence_geometric_mean_probability', 'missing_conf': False,
                    'tokens': len(completion), 'truncated': self.truncated(completion),
                    'text': self.decode(completion), **row['metadata']})
        return timer.finish(predictions, counts)

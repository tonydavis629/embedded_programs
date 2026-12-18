"""Prepare public task prompts and separate response supervision for result readback."""
import json
from decimal import Decimal
from pathlib import Path

import torch


def read_jsonl(path):
    with Path(path).open() as source:
        return [json.loads(line) for line in source if line.strip()]


def number_text(value):
    number = Decimal(str(value))
    return str(int(number)) if number == number.to_integral_value() else format(number.normalize(), 'f')


def result_vocabulary(task, task_cfg):
    """Public answer names in compiled-result order, independent of example labels."""
    if task == 'sat':
        return ['UNSAT', 'SAT', 'UNRESOLVED']
    if task == 'clutrr':
        from embedded_programs.clutrr.algebra import KinshipAlgebra
        return list(KinshipAlgebra().relations)
    if task == 'cub':
        from embedded_programs.cub.program import load_bird_db
        return [name.split('.', 1)[1] for name in load_bird_db(Path(task_cfg['database_root'])).class_names]
    if task == 'superclevr':
        from embedded_programs.superclevr.data.dataset import ANSWER_VOCAB
        return list(ANSWER_VOCAB)
    raise ValueError(f'no answer vocabulary for task: {task}')


class ReadbackCorpus:
    """One saved reader's original prompt format, plus answer-text supervision.

    ``inputs`` returned by ``batch`` contain only token IDs, public tensor metadata
    and image tensors. ``score_mask`` stays outside the model call. Continuation
    tokens are masked out of the program by ResultReadback before any task head.
    """

    def __init__(self, entry, task_cfg, model, tokenizer, *, limit=2048, dev_limit=128,
                 supervision=True, evaluation_split='validation'):
        self.entry, self.cfg, self.model, self.tokenizer = entry, task_cfg, model, tokenizer
        # Adherence evaluation needs public prompts only; validation rows never
        # contain response targets, even when this corpus also supplies training.
        self.supervision = supervision
        self.task = entry['task']
        self.splits = {}
        self.evaluation_split = evaluation_split
        split_names = self.split_names = ('train', evaluation_split)
        if self.task == 'clutrr':
            from embedded_programs.clutrr.data import load_task

            if task_cfg.get('manifest'):
                from dataclasses import replace
                from embedded_programs.evaluation.paper_study.backends import kinship_row
                manifest = json.loads(Path(task_cfg['manifest']).read_text())
                rows = {}
                for split in self.split_names:
                    spec = manifest['splits'][split]
                    labeled = supervision and split == 'train'
                    labels = {r['id']: r['answer'] for r in read_jsonl(spec['answers']['path'])} if labeled else {}
                    rows[split] = [replace(kinship_row(r), target=labels.get(r['id'], ''))
                                   for r in read_jsonl(spec['inputs']['path'])]
            else:
                rows = load_task(task_cfg['task'])
            for split in self.split_names:
                self.splits[split] = []
                for row in rows[split][:limit if split == 'train' else dev_limit]:
                    pairs = row.edge_inputs(task_cfg['markers'])
                    prompts = [f'{sentence}\nQuestion: {query}' for query, sentence in pairs]
                    ids = tokenizer(prompts, truncation=True, max_length=task_cfg['max_edge_length'])['input_ids']
                    self.splits[split].append({
                        'id': row.id, 'prompts': ids, 'query': row.query,
                        'metadata': {'length': len(pairs)},
                        **({'answer': row.target} if supervision and split == 'train' else {}),
                    })
        elif self.task == 'sat':
            from embedded_programs.sat.readout import prompt_ids

            manifest = json.loads(Path(task_cfg['manifest']).read_text())
            for split in self.split_names:
                spec = manifest['splits'][split]
                labeled = supervision and split == 'train'
                labels = {r['id']: r['answer'] for r in read_jsonl(spec['answers']['path'])} if labeled else {}
                rows = read_jsonl(spec['inputs']['path'])[:limit if split == 'train' else dev_limit]
                prepared = []
                for row in rows:
                    ids = prompt_ids(tokenizer, row)
                    count = len(row['input']['conditions'])
                    valid = len(ids) <= task_cfg['max_seq_len'] and count <= task_cfg['m_max']
                    # Invalid public inputs stay in the evaluation denominator.
                    prepared.append({'id': row['id'], 'prompts': [ids[:task_cfg['max_seq_len']]],
                        'condition_count': count, 'preparation_valid': valid,
                        'metadata': row.get('metadata', {}),
                        **({'answer': 'SAT' if labels[row['id']] else 'UNSAT'} if labeled else {})})
                self.splits[split] = prepared
        elif self.task == 'gsm8k':
            from embedded_programs.gsm8k.program.number_extractor import tokenize_prompt

            manifest = json.loads(Path(task_cfg['manifest']).read_text())
            for split in self.split_names:
                spec = manifest['splits'][split]
                labeled = supervision and split == 'train'
                labels = {r['id']: r['answer'] for r in read_jsonl(spec['answers']['path'])} if labeled else {}
                rows = read_jsonl(spec['inputs']['path'])[:limit if split == 'train' else dev_limit]
                self.splits[split] = [{'id': r['id'],
                    'prompts': [tokenize_prompt(tokenizer, r['input']['question'])],
                    **({'answer': number_text(labels[r['id']])} if labeled else {})} for r in rows]
        elif self.task in ('cub', 'superclevr'):
            self._vision_splits(limit, dev_limit)
        else:
            raise ValueError(f'unknown task: {self.task}')

    def _vision_splits(self, limit, dev_limit):
        if self.task == 'superclevr':
            from embedded_programs.superclevr.data.inputs import SuperClevrInputs
            self.vision_inputs = SuperClevrInputs(self.cfg['input_audit'],
                splits=None if self.supervision else [self.evaluation_split])
            manifest = json.loads(Path(self.cfg['manifest']).read_text())
            for split in self.split_names:
                spec = manifest['splits'][split]
                labeled = self.supervision and split == 'train'
                labels = {r['id']: r['answer'] for r in read_jsonl(spec['answers']['path'])} if labeled else {}
                rows = read_jsonl(spec['inputs']['path'])[:limit if split == 'train' else dev_limit]
                self.splits[split] = [dict(r, **({'answer': str(labels[r['id']])} if labeled else {})) for r in rows]
            return
        from transformers import AutoProcessor
        self.processor = AutoProcessor.from_pretrained(self.entry['base'], local_files_only=True)
        if self.entry['family'] == 'qwen':
            from embedded_programs.superclevr.reader.vlm import limit_pixels
            limit_pixels(self.processor, self.cfg['max_image_pixels'])
        if self.evaluation_split != 'validation':
            manifest = json.loads(Path(self.cfg['manifest']).read_text())
            rows = read_jsonl(manifest['splits'][self.evaluation_split]['inputs']['path'])[:dev_limit]
            self.splits[self.evaluation_split] = [
                {'id': r['id'], 'image_path': r['input']['image_path'], 'metadata': r['metadata']} for r in rows]
            return
        root = Path(self.cfg['database_root'])
        paths = {int(line.split()[0]): line.split(maxsplit=1)[1].strip()
                 for line in (root / 'images.txt').read_text().splitlines()}
        classes = ({int(line.split()[0]): int(line.split()[1])
                    for line in (root / 'image_class_labels.txt').read_text().splitlines()}
                   if self.supervision else {})
        names = {int(line.split()[0]): line.split(maxsplit=1)[1].split('.', 1)[1].strip().replace('_', ' ')
                 for line in (root / 'classes.txt').read_text().splitlines()}
        train_ids = [int(line.split()[0]) for line in (root / 'train_test_split.txt').read_text().splitlines()
                     if int(line.split()[1]) == 1]
        order = torch.randperm(len(train_ids), generator=torch.Generator().manual_seed(0)).tolist()
        n_dev = int(len(train_ids) * .1)
        for split, subset, count in (('train', order[n_dev:], limit), ('validation', order[:n_dev], dev_limit)):
            self.splits[split] = [{'id': str(train_ids[i]), 'image_path': str(root / 'images' / paths[train_ids[i]]),
                **({'answer': names[classes[train_ids[i]]]}
                   if self.supervision and split == 'train' else {})} for i in subset[:count]]

    def batch(self, rows, *, device, answers=True):
        """Build model inputs and a separate continuation scoring mask."""
        if self.task in ('cub', 'superclevr'):
            return self._vision_batch(rows, device=device, answers=answers)
        prompts, targets, groups, indices, lengths = [], [], [], [], []
        pad = self.tokenizer.pad_token_id
        suffix = self.tokenizer.encode('\nThe answer is', add_special_tokens=False)
        n_latent = self.model.program.head.n_latent if self.task == 'gsm8k' else 0
        starts, step_positions, scored_rows = [], [], []
        for group, row in enumerate(rows):
            lengths.append(len(row['prompts']))
            for edge, prompt in enumerate(row['prompts']):
                starts.append(len(prompt) + n_latent)
                if n_latent:
                    head = self.model.program.head
                    step_positions.append([len(prompt) + (i+1)*head.latent_per_step - 1
                                           for i in range(head.max_ops)])
                prompts.append(prompt + [pad]*(n_latent+1) + suffix)
                target = (self.tokenizer.encode(' ' + row['answer'] + '.', add_special_tokens=False)
                          + [self.tokenizer.eos_token_id]) if answers else []
                targets.append(target)
                groups.append(group); indices.append(edge)
                scored_rows.append(edge == len(row['prompts'])-1)
        inputs, score = self._pack(prompts, targets, device)
        inputs['result_positions'] = torch.tensor(starts, device=device)
        score &= torch.tensor(scored_rows, device=device)[:, None]
        public = {}
        if self.task == 'clutrr':
            public = {k: torch.tensor(v, device=device) for k, v in
                      (('edge_groups', groups), ('edge_indices', indices), ('lengths', lengths))}
        if self.task == 'sat':
            public = {key: torch.tensor([row[key] for row in rows], device=device)
                      for key in ('condition_count', 'preparation_valid')}
        if step_positions:
            public['step_positions'] = torch.tensor(step_positions, device=device)
        inputs['public_inputs'] = public
        return inputs, score

    def _pack(self, prompts, targets, device):
        width = max(len(p)+len(t) for p,t in zip(prompts, targets))
        ids = torch.full((len(prompts), width), self.tokenizer.pad_token_id, dtype=torch.long, device=device)
        mask, score = torch.zeros_like(ids), torch.zeros_like(ids, dtype=torch.bool)
        for i,(prompt,target) in enumerate(zip(prompts,targets)):
            n = len(prompt)+len(target)
            ids[i,:n] = torch.tensor(prompt+target, device=device)
            mask[i,:n] = 1
            score[i,len(prompt):n] = True
        return {'input_ids':ids,'attention_mask':mask}, score

    def _vision_batch(self, rows, *, device, answers):
        if self.task == 'cub':
            from PIL import Image
            from embedded_programs.cub.reader import prepare_vlm_inputs
            images = []
            for r in rows:
                with Image.open(r['image_path']) as source:
                    images.append(source.convert('RGB'))
            original = dict(prepare_vlm_inputs(self.processor, images, device=device))
            for image in images:
                image.close()
            public = {}
        else:
            original = self.vision_inputs.batch(rows, self.tokenizer, device)
            public = {k: original.pop(k) for k in list(original) if k not in ('input_ids', 'attention_mask')}
        from embedded_programs.core.completions import append_completions
        suffix = self.tokenizer.encode('\nThe answer is', add_special_tokens=False)
        prefixes = [[self.tokenizer.pad_token_id] + suffix for _ in rows]
        targets = [(self.tokenizer.encode(' '+r['answer']+'.', add_special_tokens=False)
                    + [self.tokenizer.eos_token_id]) if answers else [] for r in rows]
        start = original['input_ids'].shape[1]
        combined = append_completions(original, [p+t for p,t in zip(prefixes,targets)], pad_id=self.tokenizer.pad_token_id)
        score = torch.zeros_like(combined['input_ids'], dtype=torch.bool)
        for i, target in enumerate(targets):
            score[i, start+len(prefixes[i]):start+len(prefixes[i])+len(target)] = True
        combined['result_positions'] = torch.full((len(rows),), start, device=device)
        combined['public_inputs'] = public
        return combined, score

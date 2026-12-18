"""Sampled terminal calls, and teacher-forced probabilities of a public, prefix-free pool of them."""
from __future__ import annotations

import time

import torch

from embedded_programs.gsm8k.data.answer_only import pad_ids
from embedded_programs.training.grpo_text import generate
from embedded_programs.evaluation.paper_study.data import write_jsonl


def sample_to_count(backend, rows, prompts, calls, *, count, batch, output, method,
                    record_logprobs=True, prepare_batch=None, checkpoint=None, deadline=None,
                    question_indices=None):
    """Extend saved independent draws to a fixed total, preserving repeats/failures."""
    began = time.monotonic()
    indices = range(len(calls)) if question_indices is None else question_indices
    jobs = [(i, prompts[i]) for i in indices for _ in range(count - len(calls[i]))]
    for offset in range(0, len(jobs), batch):
        if deadline is not None and time.time() >= deadline:
            raise TimeoutError('declared evaluation deadline reached')
        part = jobs[offset:offset + batch]
        thinking = getattr(backend, 'thinking', False)
        if thinking:
            if record_logprobs:
                raise ValueError('forced thinking closure has no sequence-probability export')
            completions = backend.complete([p for _, p in part], [rows[i] for i, _ in part],
                                           sample=True, temperature=1., batch=batch)
            logps = [None] * len(completions)
        else:
            generated = generate(backend.model, backend.tokenizer, [p for _, p in part],
                max_new=backend.cfg['max_new'], batch=batch, device=backend.device,
                sample=True, temperature=1., include_eos=True, stop_strings=backend.cfg.get('stop_strings'),
                return_logprobs=record_logprobs, prepare_batch=prepare_batch,
                constraint=getattr(backend, 'constraint', None))
            completions, logps = generated if record_logprobs else (generated, [None] * len(generated))
        predictions = backend.execute_many([rows[i] for i, _ in part], completions)
        for (i, _), tokens, lp, pred in zip(part, completions, logps, predictions, strict=True):
            if not thinking and backend.truncated(tokens) and len(tokens) != backend.cfg['max_new']:
                raise ValueError('a sampled trace ended before any declared stopping event')
            calls[i].append({'tokens': tokens, 'pred': pred} |
                            ({'log_probability': lp} if record_logprobs else {}))
        if checkpoint is not None:
            checkpoint(calls)
        if offset % (4 * batch) == 0:
            print(f"{method} K={count}: {offset + len(part)}/{len(jobs)} new calls "
                  f"in {time.monotonic() - began:.1f}s", flush=True)
        write_jsonl(output, [{'id': row['id'], 'calls': c} for row, c in zip(rows, calls, strict=True)])


@torch.no_grad()
def score_call_tree(model, prompts, candidates, *, pad_id, device, batch, progress=None):
    """Use one full-vocabulary softmax per shared prefix for all of its branches.

    Causal teacher forcing scores many prefixes in one forward. A deterministic
    first candidate owns each shared prefix: every outgoing branch uses that
    same logit vector, avoiding inconsistent sibling probabilities from numerical
    batch variation. No probabilities are renormalized over candidate tokens.
    """
    trees, jobs = [], []
    for i, calls in enumerate(candidates):
        sequences = sorted(tuple(c['tokens']) for c in calls)
        if len(set(sequences)) != len(sequences) or any(b[:len(a)] == a for a, b in zip(sequences, sequences[1:])):
            raise ValueError('candidate calls must be distinct and prefix-free')
        nodes = {}
        for j, call in enumerate(calls):
            tokens = tuple(call['tokens'])
            for depth, token in enumerate(tokens):
                node = nodes.setdefault(tokens[:depth], {'owner': j, 'children': set(), 'logps': {}})
                node['children'].add(token)
            jobs.append((i, j, prompts[i] + list(tokens)))
        trees.append(nodes)
    jobs.sort(key=lambda job: (len(prompts[job[0]]), len(job[2]), job[0], job[1]))
    direct = {}
    began = time.monotonic()
    for offset in range(0, len(jobs), batch):
        part = jobs[offset:offset + batch]
        first = min(len(prompts[i]) for i, _, _ in part)
        ids, mask = pad_ids([seq for _, _, seq in part], pad_id, side='right')
        ids, mask = ids.to(device), mask.to(device)
        logits = model(input_ids=ids, attention_mask=mask,
                       logits_to_keep=ids.shape[1] - first + 1).logits[:, :-1]
        normalizers = logits.float().logsumexp(-1)
        positions, destinations, direct_positions = [], [], []
        for b, (i, j, _) in enumerate(part):
            tokens = tuple(candidates[i][j]['tokens'])
            for depth, token in enumerate(tokens):
                t = len(prompts[i]) + depth - first
                direct_positions.append((b, t, token))
                node = trees[i][tokens[:depth]]
                if node['owner'] == j:
                    for child in sorted(node['children']):
                        positions.append((b, t, child))
                        destinations.append((node, child))
        def gather(coords):
            b, t, token = torch.tensor(coords, device=device).unbind(1)
            return (logits[b, t, token].float() - normalizers[b, t]).double().cpu().tolist()
        if positions:
            for (node, token), lp in zip(destinations, gather(positions), strict=True):
                node['logps'][token] = lp
        lp = gather(direct_positions)
        start = 0
        for i, j, _ in part:
            n = len(candidates[i][j]['tokens'])
            direct[i, j] = sum(lp[start:start + n])
            start += n
        del logits, normalizers
        if progress and offset % (8 * batch) == 0:
            progress(f'{min(offset + batch, len(jobs))}/{len(jobs)} sequences in {time.monotonic() - began:.1f}s')
    scored, differences = [], []
    for i, calls in enumerate(candidates):
        result = []
        for j, call in enumerate(calls):
            tokens = tuple(call['tokens'])
            lp = sum(trees[i][tokens[:depth]]['logps'][token] for depth, token in enumerate(tokens))
            result.append(dict(call, log_probability=lp))
            differences.append(abs(lp - direct[i, j]))
        scored.append(result)
    return scored, {'unique_prefixes': sum(map(len, trees)), 'unique_sequences': len(jobs),
                    'max_log_probability_change_from_shared_prefix_consistency': max(differences, default=0.),
                    'mean_log_probability_change_from_shared_prefix_consistency': sum(differences) / max(1, len(differences)),
                    'seconds': time.monotonic() - began}

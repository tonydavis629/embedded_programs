"""Shared generation and trace-level policy gradients for text baselines.

The tool's execution is external only in these comparison arms. Learned symbolic
readers retain their existing in-forward-pass compiled executors.
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from embedded_programs.gsm8k.data.answer_only import pad_ids
from embedded_programs.core.lm_family import eos_ids, fast_generation
from embedded_programs.core.policy_gradient import predictable_advantages


def advantages(rewards, *, G: int, baseline: str):
    """One group-centered (or leave-one-out) trace credit per completion."""
    reward = torch.tensor(rewards, dtype=torch.float32).reshape(-1, G)
    return predictable_advantages(reward, baseline=baseline).flatten().tolist()


def expand_advantages(trace, completions):
    """Apply a trace's credit to each of its completion tokens."""
    return [[value] * len(completion) for value, completion in zip(trace, completions)]


def completion_end(tokens, tokenizer, stops, stop_strings):
    """First actual terminal action; sampled pad tokens are not padding."""
    end = next((j + 1 for j, token in enumerate(tokens) if token in stops), len(tokens))
    if stop_strings:
        end = next((j for j in range(1, end + 1)
                    if any(s in tokenizer.decode(tokens[:j]) for s in stop_strings)), end)
    return end


@torch.no_grad()
def generate(llm, tok, prompts, *, max_new, batch, device, sample, temperature=1.0,
             adapter_off=False, include_eos=False, stop_strings=None, prepare_batch=None, constraint=None,
             return_logprobs=False):
    """Cut at the first stop, retaining its action for policy-gradient training."""
    if return_logprobs and not include_eos:
        raise ValueError('sequence probability requires retaining the stopping action')
    pad, stops = int(tok.pad_token_id), eos_ids(tok, llm)
    out, logprobs = [], []
    ctx = llm.disable_adapter() if adapter_off and hasattr(llm, "disable_adapter") else contextlib.nullcontext()
    with ctx, fast_generation(llm):
        for i in range(0, len(prompts), batch):
            if prepare_batch is None:
                ids, mask = pad_ids(prompts[i:i + batch], pad, side="left")
                inputs = {'input_ids': ids.to(device), 'attention_mask': mask.to(device)}
            else:
                inputs = prepare_batch(prompts[i:i + batch])
            gen = llm.generate(**inputs,
                               max_new_tokens=max_new, do_sample=sample,
                               temperature=temperature if sample else None,
                               top_p=1.0 if sample else None, top_k=0 if sample else None,
                               pad_token_id=pad, eos_token_id=sorted(stops),
                               **({'return_dict_in_generate': True, 'output_scores': True} if return_logprobs else {}),
                               **({'logits_processor': [constraint.processor(inputs['input_ids'].shape[1], i)]} if constraint is not None else {}),
                               **({"stop_strings": list(stop_strings), "tokenizer": tok} if stop_strings else {}))
            if return_logprobs:
                # Score the actual cached generation policy, avoiding a second
                # prefill whose floating-point logits can differ from decoding.
                tokens = gen.sequences[:, inputs['input_ids'].shape[1]:]
                steps = torch.stack([score.float().gather(1, tokens[:, j:j + 1]).squeeze(1)
                                     - score.float().logsumexp(-1)
                                     for j, score in enumerate(gen.scores)], dim=1).double().cpu().tolist()
                for row, lp in zip(tokens.tolist(), steps, strict=True):
                    end = completion_end(row, tok, stops, stop_strings)
                    out.append(row[:end])
                    logprobs.append(sum(lp[:end]))
                del gen
                continue
            for row in gen[:, inputs['input_ids'].shape[1]:].tolist():
                end = completion_end(row, tok, stops, stop_strings)
                if not include_eos and end and row[end - 1] in stops:
                    end -= 1
                out.append(row[:end])
    return (out, logprobs) if return_logprobs else out


def seq_logprobs(llm, ids, mask, n_prompt: list[int], *, constraint=None, **model_inputs):
    """Log-prob of every completion token, ``[B, L-1]`` with zeros outside completions."""
    # Prompt states still propagate through every layer, but their vocabulary
    # projections are unused. Gemma's large vocabulary makes those very costly.
    first = min(n_prompt)
    logits = llm(input_ids=ids, attention_mask=mask,
                 logits_to_keep=ids.shape[1] - first + 1, **model_inputs).logits[:, :-1].float()
    comp = torch.zeros((ids.shape[0], ids.shape[1] - 1), device=ids.device, dtype=torch.bool)
    for b, n in enumerate(n_prompt):
        comp[b, n - 1:] = mask[b, 1:].bool()[n - 1:]
    tail = (constraint.logprobs(logits, ids, n_prompt, first=first, completion_mask=comp[:, first - 1:])
            if constraint is not None else
            torch.gather(F.log_softmax(logits, -1), 2, ids[:, first:, None]).squeeze(-1))
    lp = torch.cat((tail.new_zeros(ids.shape[0], first - 1), tail), dim=1)
    return lp * comp, comp


def gradient_batches(samples, micro, max_gradient_tokens=None):
    """Group text traces by length without dropping long traces or changing credit."""
    if max_gradient_tokens is None or micro == 1:
        for i in range(0, len(samples), micro):
            yield samples[i:i + micro]
        return
    ordered = sorted(samples, key=lambda s: len(s[0]) + len(s[1]))
    chunk = []
    for sample in ordered:
        width = len(sample[0]) + len(sample[1])
        if chunk and (len(chunk) == micro or (len(chunk) + 1) * width > max_gradient_tokens):
            yield chunk
            chunk = []
        chunk.append(sample)
    if chunk:
        yield chunk


def train_step(llm, tok, opt, samples, *, micro: int, w_kl: float, device, prepare_batch=None,
               max_gradient_tokens=None, constraint=None) -> dict:
    """``samples``: (public prompt, completion IDs, token credit).

    A multimodal batch builder preserves the same image inputs for reference and policy.
    Without one, prompts are token lists. The reward/gradient objective is shared.
    """
    samples = [(p, c, a) for p, c, a in samples if c]
    if not samples:
        return {"kl": 0.0, "adv_lp": 0.0}
    pad = int(tok.pad_token_id)
    n_tok = sum(len(c) for _, c, _ in samples)
    tot_pg = tot_kl = 0.0
    opt.zero_grad(set_to_none=True)
    batch_sizes = []
    for part in gradient_batches(samples, micro, max_gradient_tokens):
        batch_sizes.append(len(part))
        if prepare_batch is None:
            ids, mask = pad_ids([p + c for p, c, _ in part], pad)
            ids, mask = ids.to(device), mask.to(device)
            n_prompt, model_inputs = [len(p) for p, _, _ in part], {}
        else:
            inputs, n_prompt = prepare_batch([p for p, _, _ in part], [c for _, c, _ in part])
            ids, mask = inputs['input_ids'], inputs['attention_mask']
            model_inputs = {k: v for k, v in inputs.items() if k not in ('input_ids', 'attention_mask')}
        if constraint is not None:
            model_inputs['constraint'] = constraint
        adv = torch.zeros(ids.shape[0], ids.shape[1] - 1, device=device)
        for b, (p, c, a) in enumerate(part):
            adv[b, n_prompt[b] - 1:n_prompt[b] - 1 + len(c)] = torch.tensor(a, device=device)
        # Finish the reference before retaining policy activations for backward.
        # Only its small completion log-probability tensor needs to survive.
        if w_kl > 0:
            with torch.no_grad(), llm.disable_adapter():
                ref, _ = seq_logprobs(llm, ids, mask, n_prompt, **model_inputs)
        lp, comp = seq_logprobs(llm, ids, mask, n_prompt, **model_inputs)
        loss = -(adv * lp).sum() / n_tok
        if w_kl > 0:
            d = (ref - lp) * comp
            kl = (torch.exp(d) - d - 1) * comp
            loss = loss + w_kl * kl.sum() / n_tok
            tot_kl += float(kl.sum().detach())
        loss.backward()
        tot_pg += float((adv * lp.detach()).sum())
        del lp, comp, loss
    grad_norm = torch.nn.utils.clip_grad_norm_([p for p in llm.parameters() if p.requires_grad], 1.0)
    opt.step()
    return {"kl": tot_kl / max(n_tok, 1), "adv_lp": tot_pg / max(n_tok, 1),
            "grad_norm": float(grad_norm), "gradient_micro_batch_min": min(batch_sizes),
            "gradient_micro_batch_max": max(batch_sizes)}


def dump(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=str))

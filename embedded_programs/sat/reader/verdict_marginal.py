"""Top-K discrete reader assignments executed by the compiled DPLL network.

Presence is a Bernoulli decision; sign and coordinates matter only for active
literals. The beam approximates the product over these per-literal categoricals,
including distinct literal assignments that produce the same CNF. Their answer masses add. Report retained mass alongside this conditional
top-K marginal; it is not the exact marginal over all possible reader assignments.
"""
from __future__ import annotations

import time
import torch
import torch.nn.functional as F
from torch import nn

from embedded_programs.sat.reader.extractor import (
    clauses_to_cnf, forward_read_layer, head_logits,
)


def committed_cnf(margins):
    """Independent literal commitment and its mass, without constructing a beam."""
    active = margins['active'].double()
    categoricals = [margins[key].double() for key in ('sign', 'c0', 'c1', 'c2')]
    arguments = [(active > .5).long()] + [p.argmax(-1) for p in categoricals]
    cnf = clauses_to_cnf(*(a[None] for a in arguments),
                         m_max=active.shape[0], k_max=active.shape[1])
    joint_mode = categoricals[0].amax(-1)
    for probability in categoricals[1:]:
        joint_mode = joint_mode * probability.amax(-1)
    logp = torch.where(active > .5, active * joint_mode, 1 - active).log().sum()
    return cnf, logp


def top_k_cnfs(margins: dict[str, torch.Tensor], k: int, *, include_commit=True):
    """Return the K highest-probability literal assignments and committed readout.

    ``active`` has shape [conditions, slots]; sign and coordinates add a category
    axis. Each slot is one categorical over absent or (sign, c0, c1, c2). Irrelevant
    coordinates of absent literals are summed out exactly BEFORE beam pruning.
    The separately stored committed readout preserves the deployed independent
    presence/sign/coordinate argmax rule, which can differ from joint-slot MAP.
    """
    active = margins["active"].double()
    sign, c0, c1, c2 = [margins[key].double() for key in ("sign", "c0", "c1", "c2")]
    joint = (sign[..., :, None, None, None] * c0[..., None, :, None, None]
             * c1[..., None, None, :, None] * c2[..., None, None, None, :]).flatten(-4)
    slots = torch.cat(((1 - active)[..., None], active[..., None] * joint), -1)
    classes = slots.shape[-1]
    # An impossible slot still scores -inf so the beam drops it, but log() is evaluated on a
    # floored copy: log(0) backpropagates 0/0 = NaN into the head under the answer-only loss.
    safe = slots.clamp_min(torch.finfo(slots.dtype).tiny)
    logs = torch.where(slots > 0, safe.log(), -torch.inf).reshape(-1, classes)
    scores, choices = logs.sort(dim=-1, descending=True, stable=True)
    width = min(k, classes)
    scores, choices = scores[:, :width], choices[:, :width, None]
    n_factors = len(scores)
    # A reduction tree has logarithmic depth instead of thousands of sequential
    # GPU launches for the categorical decisions in a long conditions list.
    while len(scores) > 1:
        if len(scores) % 2:
            neutral = scores.new_full((1, scores.shape[1]), -torch.inf)
            neutral[:, 0] = 0
            scores = torch.cat((scores, neutral))
            choices = torch.cat((choices, torch.zeros_like(choices[:1])))
        left, right = scores[::2], scores[1::2]
        width = scores.shape[1]
        products = (left[:, :, None] + right[:, None, :]).flatten(1)
        scores, indices = products.sort(dim=-1, descending=True, stable=True)
        keep = min(k, width * width)
        scores, indices = scores[:, :keep], indices[:, :keep]
        left_ids, right_ids = indices // width, indices % width
        n = choices.shape[-1]
        choices = torch.cat((choices[::2].gather(1, left_ids[..., None].expand(-1, -1, n)),
                             choices[1::2].gather(1, right_ids[..., None].expand(-1, -1, n))), -1)
    finite = scores[0].isfinite()
    logps = scores[0, finite]
    literal = choices[0, finite, :n_factors].reshape(-1, *active.shape)
    code = (literal - 1).clamp_min(0)
    n0, n1, n2 = c0.shape[-1], c1.shape[-1], c2.shape[-1]
    args = (literal.ne(0).long(), code // (n0 * n1 * n2),
            (code // (n1 * n2)) % n0, (code // n2) % n1, code % n2)
    cnfs = clauses_to_cnf(*args, m_max=active.shape[0], k_max=active.shape[1])
    if include_commit:
        cnfs['committed'], cnfs['committed_logp'] = committed_cnf(margins)
    return cnfs, logps


def verdict_marginal(cnfs, logps, dpll):
    """Return conditional P(SAT), modal verdict, its mass, and each hypothesis' verdict.

    NaN denotes an unresolved verdict, never a proved UNSAT result. If any retained
    hypothesis exceeds the DPLL budget the marginal abstains. The evaluator counts
    abstentions as wrong and reports their rate on the full requested pool.

    The solver runs outside the autograd graph on purpose: each hypothesis' verdict is a
    constant 0/1 of its integer formula. Under the answer-only loss the gradient reaches
    the reader through the beam's log-masses alone.
    """
    committed_cnf = cnfs.get("committed")
    all_cnfs = ({key: torch.cat((cnfs[key], committed_cnf[key]))
                 for key in ("clauses", "n_vars", "n_clauses")} if committed_cnf is not None else cnfs)
    clauses = all_cnfs["clauses"]
    if clauses.shape[1] > dpll.m_max or clauses.shape[2] > dpll.k_max:
        raise ValueError("CNF exceeds the compiled solver's clause/slot capacity")
    registers = {key: all_cnfs[key] for key in ("n_vars", "n_clauses")}
    registers["clauses"] = F.pad(clauses, (0, dpll.k_max - clauses.shape[2],
                                          0, dpll.m_max - clauses.shape[1]))
    with torch.no_grad():
        out = dpll(registers)
    sat = out["sat_flag"].to(logps.dtype)
    overflow = out["overflow_flag"] | (all_cnfs["n_vars"] > dpll.n_max)
    n = len(logps)
    p_sat = (sat[:n] * logps.softmax(0)).sum().masked_fill(overflow[:n].any(), torch.nan)
    committed_index = n if committed_cnf is not None else 0
    committed = sat[committed_index].masked_fill(overflow[committed_index], torch.nan)
    confidence = cnfs.get("committed_logp", logps[0]).exp()
    return p_sat, committed, confidence, sat[:n]


def verdict_nll(margins, verdict, dpll, k, *, eps=1e-6):
    """Answer-only loss for one question: -log P(declared verdict) under the top-K marginal.

    The single SAT/UNSAT bit is the whole training signal. The beam is built and scored
    exactly as at inference, so the loss is the log-likelihood of the answer the deployed
    Soft readout would report. Returns ``(loss, stats)``; ``loss`` is None when the
    marginal is unresolved (a retained hypothesis exhausted the solver's budget), which
    carries no gradient and is counted instead of being clamped into a fake target.

    ``degenerate`` marks a belief whose whole beam agrees on the verdict. Its softmax
    weights then sum to a constant, so such a question contributes exactly zero gradient.
    """
    cnfs, logps = top_k_cnfs(margins, k, include_commit=False)
    p_sat, _, _, verdicts = verdict_marginal(cnfs, logps, dpll)
    stats = {'hypotheses': int(len(logps)), 'retained_mass': float(logps.detach().logsumexp(0).exp()),
             'degenerate': bool(verdicts.amin() == verdicts.amax()), 'unresolved': bool(p_sat.isnan())}
    if stats['unresolved']:
        return None, stats
    probability = (p_sat if verdict else 1 - p_sat).clamp(eps, 1 - eps)
    stats['p_verdict'] = float(probability.detach())
    return -probability.log(), stats


class PairedSatReader(nn.Module):
    """One text forward, in-graph condition spans, and two compiled verdict readouts."""

    def __init__(self, model, head, spans, dpll, *, read_layer, k):
        super().__init__()
        self.model, self.head, self.spans, self.dpll = model, head, spans, dpll
        self.read_layer, self.k = read_layer, k

    def forward(self, input_ids, attention_mask, *, ks=None, profile=False, readout='paired'):
        """Read once, then execute one or several declared beams at identical weights.

        Sweep timing separates the shared text read from each beam's execution. A
        default paired K cost includes both executions. Select a single readout to
        measure its standalone cost. No reference formula or answer is an input.
        """
        def now():
            if profile and input_ids.is_cuda:
                torch.cuda.synchronize(input_ids.device)
            return time.perf_counter()

        started = now()
        hidden = forward_read_layer(self.model, input_ids, attention_mask, self.read_layer)
        starts, ends = self.spans(input_ids)
        logits, valid, _, _, _ = head_logits(hidden, self.head, starts, ends)
        read_seconds = now() - started
        if ks is None:
            return self.execute_beliefs(logits, valid, self.k, readout=readout)
        outputs, elapsed = {}, {}
        for k in ks:
            started = now()
            outputs[str(k)] = self.execute_beliefs(logits, valid, k, readout=readout)
            elapsed[str(k)] = now() - started
        return {'by_k': outputs, 'timing': {'reader_seconds': read_seconds, 'execution_seconds': elapsed}}

    def answer_nll(self, input_ids, attention_mask, verdicts):
        """Read the batch once, then score each question's beam against its verdict bit.

        No reference formula is tokenized, compared or executed here: the inputs are the
        public prompt ids and one boolean per question. Questions with no detected
        condition, or with an unresolved marginal, return no loss term.
        """
        hidden = forward_read_layer(self.model, input_ids, attention_mask, self.read_layer)
        starts, ends = self.spans(input_ids)
        logits, valid, _, _, _ = head_logits(hidden, self.head, starts, ends)
        losses, records = [], []
        for b, verdict in enumerate(verdicts):
            if not valid[b].any():
                records.append({'hypotheses': 0, 'retained_mass': 0., 'degenerate': True,
                                'unresolved': True, 'no_conditions': True})
                continue
            margins = {key: (value[b, valid[b]].sigmoid() if key == 'active'
                             else value[b, valid[b]].softmax(-1)) for key, value in logits.items()}
            loss, stats = verdict_nll(margins, verdict, self.dpll, self.k)
            records.append(stats | {'no_conditions': False})
            if loss is not None:
                losses.append(loss)
        return losses, records

    def execute_beliefs(self, logits, valid, k, *, readout='paired'):
        """Execute predicted literal distributions through the canonical compiled DPLL."""
        if readout not in ('paired', 'soft', 'commit'):
            raise ValueError(f'unknown SAT readout: {readout}')
        results = []
        for b in range(len(valid)):
            count = valid[b].sum()
            if not valid[b].any():
                nan = logits['active'].new_tensor(torch.nan, dtype=torch.float64)
                zero = nan.new_zeros(())
                results.append(torch.stack((nan, nan, zero, zero, zero, count)))
                continue
            margins = {key: (value[b, valid[b]].sigmoid() if key == "active"
                             else value[b, valid[b]].softmax(-1)) for key, value in logits.items()}
            if readout == 'commit':
                cnfs, logp = committed_cnf(margins)
                logps = logp[None]
            else:
                cnfs, logps = top_k_cnfs(margins, k, include_commit=readout == 'paired')
            p_sat, committed, confidence, _ = verdict_marginal(cnfs, logps, self.dpll)
            results.append(torch.stack((p_sat, committed, confidence, logps.logsumexp(0).exp(),
                                        logps.new_tensor(len(logps)), count)))
        values = torch.stack(results)
        return dict(zip(("p_sat", "argmax_verdict", "committed_conf", "retained_mass",
                         "hypotheses", "detected_conditions"), values.unbind(1)))

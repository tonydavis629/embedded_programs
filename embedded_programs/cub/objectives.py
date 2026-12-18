"""The two answer seams, matched on everything except how the answer's gradient reaches the reader.

* :func:`exact_loss` — **our system.** The attribute posterior stays soft, so the tool's expected
  species score is available in *closed form* (the score is a sum over attributes, so its expectation
  is one contraction — no enumeration, no sampling). The gradient is pathwise and touches every
  category on every step.
* :func:`grpo_loss` — **the tool as it is actually deployed.** The reader *commits* one value per
  category, the tool is called as a black box, the reward is ``1[top-1 species == gold]``, and the
  read is learned from a group-relative REINFORCE estimator. Nothing differentiable crosses the tool.

The GRPO recipe is matched to ``scripts.train.qwen_arith_parallel.grpo_parallel.sample_and_reward``:
``G`` samples per item, advantage ``(r - mean) / (std + eps)``, log-prob of the sampled decisions,
entropy bonus. Groups where every sample earns the same reward have zero advantage and contribute
nothing -- which is exactly the cold-start failure this comparison is designed to expose.

Neither seam sees any attribute label. Both see only the gold species.
"""
from __future__ import annotations

import torch

_EPS = 1e-12


def exact_loss(posterior: torch.Tensor, tool, gold: torch.Tensor, *, scale: torch.Tensor,
               commit: bool = False, class_mask: torch.Tensor | None = None) -> dict:
    """Exact expected-score seam. ``posterior`` ``[B, K, V]``, ``gold`` ``[B]``.

    ``tool(posterior)`` is the exact expectation of the species score under the attribute posterior
    (exact because the score is additive in the attributes). A learned ``scale`` turns that score into
    species logits and the loss is ``-log P(gold)``.

    Note this is the exact marginal of the *score*, not of the answer: marginalizing the arg-max over
    all ``V^K`` attribute assignments is intractable and is precisely what GRPO estimates by sampling.

    ``commit=True`` is the straight-through ablation: the forward pass sees the committed profile the
    deployed tool would receive, while the backward pass still flows through the soft posterior.
    ``class_mask`` ``[C]`` bool keeps the softmax to the species the reader may train on (held-out
    species experiments): unseen rows are removed from the normalizer, never rewarded or punished."""
    fed = posterior
    if commit:
        hard = tool.commit(posterior)
        fed = hard + posterior - posterior.detach()
    scores = tool(fed) * scale
    if class_mask is not None:
        scores = scores.masked_fill(~class_mask.to(scores.device), float("-inf"))
    loss = torch.nn.functional.cross_entropy(scores, gold)
    with torch.no_grad():
        acc = (scores.argmax(-1) == gold).float().mean()
    return {"loss": loss, "reward": acc.item(), "n_calls": posterior.shape[0]}


def attribute_loss(logits: torch.Tensor, tool, gold: torch.Tensor) -> torch.Tensor:
    """Labelled reference (Direct Attribute Prediction): cross-entropy of every category's law against
    the gold species' row of the table, so the reader is told which attributes to emit. Uses the
    class-level table, never per-image attribute labels. Not answer-only; reported as analysis."""
    target = tool.class_profiles()[gold]                                        # [B, K, V]
    logp = torch.log_softmax(logits.masked_fill(tool.value_mask.expand_as(logits) == 0, -1e9), -1)
    return -(target * logp).sum(-1).mean()


def grpo_loss(posterior: torch.Tensor, tool, gold: torch.Tensor, *, g: int,
              generator: torch.Generator | None = None, ent_coef: float = 0.01,
              adv_normalize: bool = True, shaped: bool = False) -> dict:
    """Commit-and-call seam. Draw ``g`` committed attribute profiles per image from ``posterior``,
    call the tool on each, reward ``1[argmax species == gold]``, and return the group-relative
    REINFORCE loss (minus an entropy bonus that keeps the read from collapsing early).

    ``shaped=True`` swaps the 0/1 reward for partial credit decaying with the gold species' rank. It
    is a control for the cold-start null: if GRPO only fails because a binary reward is never hit, a
    dense reward should rescue it."""
    B, K, V = posterior.shape
    device = posterior.device
    flat = posterior.reshape(B * K, V).clamp_min(0)
    z = torch.multinomial(flat, g, replacement=True, generator=generator)      # [B*K, G]
    z = z.view(B, K, g).permute(0, 2, 1).reshape(B * g, K)                     # [B*G, K]

    committed = torch.zeros(B * g, K, V, device=device, dtype=posterior.dtype)
    committed.scatter_(-1, z.unsqueeze(-1), 1.0)
    with torch.no_grad():                                                      # the tool is a black box
        scores = tool(committed)                                               # [B*G, C]
        y = gold.repeat_interleave(g, 0)
        if shaped:
            rank = (scores > scores.gather(1, y.clamp_min(0).unsqueeze(1))).sum(-1)
            reward = torch.where(y < 0, torch.zeros_like(rank, dtype=scores.dtype),
                                 (1.0 - rank.to(scores.dtype) / scores.shape[1]))
        else:
            reward = (scores.argmax(-1) == y).to(posterior.dtype)
        reward = reward.view(B, g)
        adv = reward - reward.mean(1, keepdim=True)
        if adv_normalize:
            adv = adv / (reward.std(1, keepdim=True) + 1e-6)

    logp = torch.log(posterior.gather(-1, z.view(B, g, K).permute(0, 2, 1)) + _EPS)  # [B, K, G]
    logp = logp.sum(1)                                                              # [B, G]
    pg = -(adv * logp).mean(1).mean()

    ent = -(posterior * (posterior + _EPS).log()).sum(-1).mean()
    # A group whose samples all earn the same reward has zero advantage and contributes nothing. The
    # fraction of such groups is the estimator's dead weight -- the cold-start diagnostic to watch.
    degenerate = (reward.std(1) < 1e-8).float().mean().item()
    return {"loss": pg - ent_coef * ent, "pg": pg.item(), "entropy": ent.item(),
            "reward": reward.mean().item(), "degenerate_frac": degenerate, "n_calls": B * g}


__all__ = ["exact_loss", "grpo_loss"]

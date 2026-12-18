"""Super-CLEVR evaluation: predictions from answer laws, and the metrics every report uses.

A readout is a ``[N, 46]`` answer law (not necessarily normalized: the belief executor leaves
illegal mass out). The prediction is its argmax; the confidence is its mass on that answer over
its total legal mass. A row with no legal mass predicts nothing and counts as wrong.
"""
from __future__ import annotations

from collections import defaultdict

import torch

from embedded_programs.evaluation.calibration import confidence_metrics
from embedded_programs.evaluation.stats import binomial_ci, mcnemar
from embedded_programs.superclevr.data.dataset import question_type

TYPES = ("count", "exist", "query", "compare")


def predictions(law: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(pred [N] (-1 = no legal mass), confidence [N])``."""
    total = law.sum(-1)
    conf, pred = law.max(-1)
    legal = total > 0
    return torch.where(legal, pred, -1), torch.where(legal, conf / total.clamp_min(1e-30), 0.0)


def accuracy_block(correct: list[bool], confidence: list[float]) -> dict:
    n, k = len(correct), sum(correct)
    out = confidence_metrics([float(c) for c in confidence], [float(c) for c in correct]) if n else {"n": 0}
    out["ci"] = binomial_ci(k, n)
    return out


def summarize(rows: list[dict], pred: torch.Tensor, conf: torch.Tensor, *,
              slices: dict[str, torch.Tensor] | None = None) -> dict:
    """Accuracy with Clopper-Pearson CI, calibration, and breakdowns by template and question
    type; ``slices`` maps a name to a per-row score to split into quartiles (e.g. entropies)."""
    gold = torch.tensor([r["answer_index"] for r in rows])
    correct = (pred.cpu() == gold).tolist()
    confidence = conf.cpu().tolist()
    out = {"overall": accuracy_block(correct, confidence)}
    for key, keyof in (("template", lambda r: r["template"]), ("type", lambda r: question_type(r["question"]))):
        groups = defaultdict(list)
        for i, r in enumerate(rows):
            groups[keyof(r)].append(i)
        out[f"by_{key}"] = {g: accuracy_block([correct[i] for i in idx], [confidence[i] for i in idx])
                            for g, idx in sorted(groups.items())}
    for name, score in (slices or {}).items():
        order = torch.argsort(score.cpu())
        out[f"by_{name}"] = [{"mean": float(score.cpu()[q].mean()),
                              **accuracy_block([correct[i] for i in q.tolist()], [confidence[i] for i in q.tolist()])}
                             for q in torch.chunk(order, 4)]
    return out


def paired(rows: list[dict], pred_a: torch.Tensor, pred_b: torch.Tensor) -> dict:
    """Disagreement set between two readouts on the same rows and who wins inside it."""
    gold = torch.tensor([r["answer_index"] for r in rows])
    a, b = pred_a.cpu() == gold, pred_b.cpu() == gold
    differ = pred_a.cpu() != pred_b.cpu()
    return {"n": len(rows), "disagree_n": int(differ.sum()), "disagree_frac": float(differ.float().mean()),
            "a_wins": int((differ & a).sum()), "b_wins": int((differ & b).sum()),
            "mcnemar": mcnemar(a.tolist(), b.tolist())}


def short(summary: dict) -> str:
    o = summary["overall"]
    return f"acc {o['acc']:.4f} [{o['ci'][0]:.3f},{o['ci'][1]:.3f}] ECE {o['ece']:.3f} Brier {o['brier']:.3f} (n={o['n']})"


__all__ = ["TYPES", "paired", "predictions", "short", "summarize"]

"""Reader-calibration toolkit for the soft-vs-commit law.

The deferred-commitment gap (soft marginalization ≻ MAP-commit) only *shows up* on a trained reader
whose per-variable posterior is **calibrated**: an over-collapsed posterior (entropy ≈ 0) makes the
engine's soft aggregate equal to committing, hiding the gap that additive ⊕ earns. The arith/CLUTRR
readers collapse to entropy ~0.07 for two reasons: (a) when the *gold* posterior is itself near-vertex
the soft-target CE has almost no gradient asking the reader to stay soft, and (b) nothing post-hoc
corrects a head that saturates sharper than its supervision. This module measures the collapse
(predicted-vs-gold entropy, ECE, reliability bins) and corrects it (post-hoc temperature scaling; an
optional KL/entropy-match training term).

Everything operates on a **ragged** list of per-variable ``(logits, gold_post)`` pairs (candidate sets
differ in size across variables), so it composes with any pointer reader without reshaping. Entropy
is :func:`categorical_entropy` (one source of truth for "ambiguity").
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import torch


# ---------------------------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------------------------
def categorical_entropy(p: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Shannon entropy (nats) of each categorical row of a probability tensor ``p`` (``0 log 0 := 0``)."""
    p = p.clamp_min(0.0)
    logp = torch.where(p > 0, p.log(), torch.zeros_like(p))
    return -(p * logp).sum(dim=dim)


def _entropy(post: torch.Tensor) -> float:
    return float(categorical_entropy(post.clamp_min(0.0), dim=-1))


def mean_entropies(var_post: list[torch.Tensor]) -> tuple[float, float]:
    """``(mean entropy, mean max-prob confidence)`` over a list of per-variable posteriors."""
    if not var_post:
        return float("nan"), float("nan")
    ent = sum(_entropy(p) for p in var_post) / len(var_post)
    conf = sum(float(p.max()) for p in var_post) / len(var_post)
    return ent, conf


def entropy_gap(pred_post: list[torch.Tensor], gold_post: list[torch.Tensor]) -> dict:
    """Predicted vs gold mean entropy (nats). ``gap = pred − gold``: ``<0`` ⇒ the reader is *sharper*
    than its supervision (the over-collapse we correct); ``≈0`` ⇒ entropy-matched."""
    pe, pc = mean_entropies(pred_post)
    ge, gc = mean_entropies(gold_post)
    return {"pred_entropy": pe, "gold_entropy": ge, "entropy_gap": pe - ge,
            "pred_confidence": pc, "gold_confidence": gc}


def reliability_bins(confidences: list[float], realized: list[float], n_bins: int = 10) -> list[dict]:
    """Bin predictions by confidence (the reader's max prob); per bin report mean confidence, mean
    *realized* probability, and count. ``realized`` is the gold probability mass on the reader's chosen
    candidate — the soft-gold generalization of "was it correct" (it equals 0/1 for a hard label, and
    equals the confidence itself when the reader matches the gold posterior). A calibrated reader has
    ``mean_conf ≈ mean_realized`` in every bin."""
    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for c, r in zip(confidences, realized):
        b = min(n_bins - 1, max(0, int(c * n_bins)))
        bins[b].append((c, float(r)))
    out = []
    for b, group in enumerate(bins):
        if not group:
            continue
        conf = sum(c for c, _ in group) / len(group)
        acc = sum(r for _, r in group) / len(group)
        out.append({"bin": b, "lo": b / n_bins, "hi": (b + 1) / n_bins, "n": len(group),
                    "mean_conf": conf, "accuracy": acc, "gap": conf - acc})
    return out


def expected_calibration_error(confidences: list[float], realized: list[float],
                               n_bins: int = 10) -> float:
    """ECE = Σ_bin (n_bin/N)·|realized_bin − confidence_bin|, the top-label calibration error generalized
    to soft gold: ``realized`` is the gold probability mass on the reader's chosen candidate, so ECE asks
    whether the reader's confidence in a candidate matches the gold mass on that candidate. (With a hard
    label this is the standard ECE; with a soft gold a reader that *matches* the gold posterior is
    perfectly calibrated, ECE→0, instead of looking spuriously under-confident.)"""
    n = len(confidences)
    if n == 0:
        return float("nan")
    return sum((b["n"] / n) * abs(b["gap"]) for b in reliability_bins(confidences, realized, n_bins))


def selective_accuracy(confidences: list[float], correct: list[float],
                       coverages: tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 1.0)) -> list[dict]:
    """Accuracy on the most-confident ``c`` fraction of predictions, for each ``c``.

    The practical payoff of calibration: if the confidence ordering is informative, accuracy
    rises as coverage falls. A model whose confidence carries no signal shows a flat curve
    regardless of its ECE, so this separates "well-ranked" from merely "well-scaled"."""
    order = sorted(range(len(confidences)), key=lambda i: -confidences[i])
    out = []
    for c in coverages:
        k = max(1, int(round(c * len(order))))
        kept = order[:k]
        out.append({"coverage": c, "n": k,
                    "acc": sum(correct[i] for i in kept) / k,
                    "min_conf": min(confidences[i] for i in kept)})
    return out


def jensen_shannon(p, q, *, dim: int = -1, eps: float = 1e-12) -> torch.Tensor:
    """Jensen-Shannon divergence (nats) between two categorical distributions.

    ``JSD(p, q) = H(m) − ½(H(p) + H(q))``, ``m = ½(p + q)`` — the symmetric, bounded (``≤ ln 2``)
    distributional distance ChaosNLI scores models on (predict the human label distribution, not just
    its mode). Reuses :func:`categorical_entropy` (one source of truth for "ambiguity"),
    so it is natural-log throughout and equals ``scipy.spatial.distance.jensenshannon(p, q) ** 2``. Inputs
    are normalized defensively; returns a scalar (1-D inputs) or per-row tensor."""
    p = (torch.as_tensor(p, dtype=torch.float64)).clamp_min(0.0)
    q = (torch.as_tensor(q, dtype=torch.float64)).clamp_min(0.0)
    p = p / p.sum(dim=dim, keepdim=True).clamp_min(eps)
    q = q / q.sum(dim=dim, keepdim=True).clamp_min(eps)
    m = 0.5 * (p + q)
    jsd = categorical_entropy(m, dim=dim) - 0.5 * (
        categorical_entropy(p, dim=dim) + categorical_entropy(q, dim=dim))
    return jsd.clamp_min(0.0)


def brier_score(var_pred: list[torch.Tensor], var_gold: list[torch.Tensor]) -> float:
    """Mean multiclass Brier ``Σ_c (pred_c − gold_c)²`` against the *soft* gold posterior — a proper
    score sensitive to the whole distribution (not just the top label), so over-sharp predictions are
    penalized even when their argmax is right."""
    if not var_pred:
        return float("nan")
    return float(sum(float(((p - g) ** 2).sum()) for p, g in zip(var_pred, var_gold)) / len(var_pred))


def log_loss(observed_probabilities: list[float], *, clip: float = 0.) -> float:
    """Mean negative log probability of observed outcomes, exported by the sealed scorer.

    Zero mass has infinite loss by default. An explicit floor produces a clipped
    diagnostic, which is not the strictly proper, unmodified logarithmic score.
    """
    if not observed_probabilities:
        return float("nan")
    return sum(-math.log(max(clip, p)) if max(clip, p) > 0 else math.inf
               for p in observed_probabilities) / len(observed_probabilities)


def binary_log_loss(confidences: list[float], correct: list[float], *, clip: float = 0.) -> float:
    """Binary cross-entropy for correctness of a fixed prediction, not multiclass NLL."""
    return log_loss([c if y else 1. - c for c, y in zip(confidences, correct, strict=True)], clip=clip)


def confidence_metrics(confidences, correct) -> dict:
    """Metrics for P(the returned answer is correct), using the scalar binary Brier.

    The Brier here is (c-y)^2, matching the written-confidence reward, rather than
    the two-class summed score 2(c-y)^2. Predictions must already be finalized.
    """
    return {"n": len(correct), "acc": sum(correct) / len(correct) if correct else float("nan"),
            "ece": expected_calibration_error(confidences, correct),
            "binary_log_loss": binary_log_loss(confidences, correct),
            "brier": brier_score([torch.tensor([c], dtype=torch.float64) for c in confidences],
                                 [torch.tensor([float(y)], dtype=torch.float64) for y in correct]),
            "selective_accuracy": selective_accuracy(confidences, correct) if correct else []}


@dataclass
class CalibrationReport:
    n: int
    ece: float
    brier: float
    pred_entropy: float
    gold_entropy: float
    entropy_gap: float
    temperature: float
    bins: list[dict]

    def summary(self) -> str:
        return (f"n={self.n}  ECE={self.ece:.4f}  Brier={self.brier:.4f}  "
                f"H_pred={self.pred_entropy:.3f}  H_gold={self.gold_entropy:.3f}  "
                f"ΔH={self.entropy_gap:+.3f}  T*={self.temperature:.3f}")


def calibration_report(var_logits: list[torch.Tensor], var_gold: list[torch.Tensor],
                       *, temperature: float = 1.0, n_bins: int = 10) -> CalibrationReport:
    """Full calibration report for a reader, given raw per-variable ``logits`` and gold posteriors.

    ``logits`` are scaled by ``1/temperature`` before softmax (pass the fitted ``T*`` to evaluate the
    *calibrated* reader). The hard reference label per variable is the gold posterior's argmax."""
    pred_post, conf, realized = [], [], []
    for z, g in zip(var_logits, var_gold):
        p = torch.softmax(z / temperature, dim=-1)
        pred_post.append(p)
        k = int(p.argmax())
        conf.append(float(p[k]))
        realized.append(float(g[k]))                  # gold mass on the reader's chosen candidate
    eg = entropy_gap(pred_post, var_gold)
    return CalibrationReport(
        n=len(var_logits),
        ece=expected_calibration_error(conf, realized, n_bins),
        brier=brier_score(pred_post, var_gold),
        pred_entropy=eg["pred_entropy"], gold_entropy=eg["gold_entropy"],
        entropy_gap=eg["entropy_gap"], temperature=temperature,
        bins=reliability_bins(conf, realized, n_bins),
    )


# ---------------------------------------------------------------------------------------------
# Post-hoc temperature scaling (the cheap, no-retrain calibrator)
# ---------------------------------------------------------------------------------------------
def fit_temperature(var_logits: list[torch.Tensor], var_gold: list[torch.Tensor],
                    *, iters: int = 200, init: float = 1.0) -> float:
    """Fit a single scalar temperature ``T`` minimizing soft-target cross-entropy
    ``−Σ gold·log softmax(logits/T)`` on a held-out split (standard Platt/temperature scaling, soft
    targets). Because the reader was trained to match the gold via CE, ``T>1`` precisely when the head
    saturated sharper than its supervision — so the fit both calibrates the top label *and* matches
    predicted entropy to gold entropy. Returns ``T*`` (clamped positive)."""
    if not var_logits:
        return 1.0
    logT = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    logT.data.fill_(float(torch.log(torch.tensor(init, dtype=torch.float64))))
    zs = [z.double() for z in var_logits]
    gs = [g.double() for g in var_gold]
    opt = torch.optim.LBFGS([logT], lr=0.2, max_iter=iters, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        T = logT.exp()
        loss = zs[0].new_zeros(())
        for z, g in zip(zs, gs):
            loss = loss - (g * torch.log_softmax(z / T, dim=-1)).sum()
        loss = loss / len(zs)
        loss.backward()
        return loss

    opt.step(closure)
    return float(logT.detach().exp().clamp(0.05, 20.0))


# ---------------------------------------------------------------------------------------------
# Optional training-time entropy regularizers (beyond plain soft-target CE)
# ---------------------------------------------------------------------------------------------
def kl_to_gold(reader_logp: torch.Tensor, gold_post: torch.Tensor, *, eps: float = 1e-9) -> torch.Tensor:
    """``KL(gold ‖ reader) = Σ gold·(log gold − log reader)`` for one variable. Up to the constant
    ``H(gold)`` this equals the soft-target CE the readers already minimize, so as a *training* term it
    mainly reweights toward exact gold-shape matching; the load-bearing calibrators are interior data +
    temperature scaling. Provided for the ablation the plan calls for."""
    g = gold_post.clamp_min(eps)
    return (g * (g.log() - reader_logp)).sum()


def entropy_match_penalty(reader_logp: torch.Tensor, gold_post: torch.Tensor) -> torch.Tensor:
    """``(H(reader) − H(gold))²`` for one variable — an explicit, *beyond-CE* penalty on the reader
    being sharper (or flatter) than its supervision. Unlike KL it directly targets the entropy mismatch
    that hides the soft-vs-commit gap, and gives signal even where the gold is near-vertex."""
    h_reader = categorical_entropy(reader_logp.exp(), dim=-1)
    h_gold = categorical_entropy(gold_post.clamp_min(1e-9), dim=-1)
    return (h_reader - h_gold) ** 2


def score_answer_laws(predictions, gold):
    """Score completed CPU predictions against final answers; never execute a model."""
    conf = [p["confidence"] for p in predictions]
    correct = [float(p["prediction"] == int(y)) for p, y in zip(predictions, gold)]
    target_mass = torch.stack([p["mass"][p["values"] == y].double().sum()
                               for p, y in zip(predictions, gold)])
    concentration = torch.stack([p["mass"].double().square().sum() for p in predictions])
    return {"n": len(correct), "acc": sum(correct) / len(correct),
            "multiclass_brier": float((1 + concentration - 2 * target_mass).mean()),
            "nll_floor_1e-12": float(-target_mass.clamp_min(1e-12).log().mean()),
            "ece": expected_calibration_error(conf, correct),
            "mean_confidence": sum(conf) / len(conf),
            "selective": selective_accuracy(conf, correct)}


__all__ = [
    "mean_entropies", "entropy_gap", "reliability_bins", "expected_calibration_error",
    "log_loss", "binary_log_loss", "confidence_metrics",
    "brier_score", "selective_accuracy", "jensen_shannon", "CalibrationReport", "calibration_report", "fit_temperature",
    "kl_to_gold", "entropy_match_penalty", "score_answer_laws",
]

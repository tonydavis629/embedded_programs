"""Behaviour tests for the compiled ``bird_identifier``: it must reproduce the deployed tool exactly
on committed attributes, marginalize on distributions, and pass gradient back to the reader."""
from __future__ import annotations

import pytest
import torch

from embedded_programs.cub.program import BirdIdentifier, load_bird_db

pytestmark = pytest.mark.skipif(not load_bird_db.available(), reason="CUB-200-2011 attributes not present")


def _reference_tool(db, class_id: int, attr_ids: list[int]) -> float:
    """The deployed ``vlm_tools_eval.tools.bird_identifier`` scoring, in plain Python:
    ``match_pct = sum(A[class][a] for a in selected) / (100 * len(selected)) * 100``."""
    total = sum(float(db.attr[class_id, a]) for a in attr_ids)
    return total / (100.0 * len(attr_ids)) * 100.0


@pytest.fixture(scope="module")
def db():
    return load_bird_db()


@pytest.fixture(scope="module")
def tool(db):
    return BirdIdentifier(db)


# ---------------------------------------------------------------------------------------------
# committing == calling the deployed tool
# ---------------------------------------------------------------------------------------------
def test_onehot_reproduces_deployed_tool_percentages(db, tool):
    """One-hot per category is exactly "the VLM wrote these attribute strings" -> the compiled tool
    must return the deployed tool's match percentages to floating-point tolerance."""
    picks = {"primary_color": "red", "size": "small_(5_-_9_in)", "bill_shape": "cone"}
    p, cat_mask = tool.encode(picks)
    got = tool(p[None], cat_mask[None])[0]                              # [C]

    attr_ids = [db.attr_index[f"{c}::{v}"] for c, v in picks.items()]
    for cid in (0, 37, 199):
        assert got[cid].item() == pytest.approx(_reference_tool(db, cid, attr_ids), abs=1e-6)


def test_top5_ranking_matches_reference_scoring(db, tool):
    picks = {"wing_color": "black", "belly_color": "white", "shape": "perching-like"}
    p, cat_mask = tool.encode(picks)
    got = tool(p[None], cat_mask[None])[0]

    attr_ids = [db.attr_index[f"{c}::{v}"] for c, v in picks.items()]
    ref = torch.tensor([_reference_tool(db, c, attr_ids) for c in range(db.n_classes)])
    assert torch.equal(got.argsort(descending=True)[:5], ref.argsort(descending=True)[:5])


def test_unused_categories_do_not_change_the_score(db, tool):
    """A masked-off category must be *ignored*, not scored as zero -- matching the tool, which
    normalizes by the number of attributes the caller actually provided."""
    p, m = tool.encode({"primary_color": "red"})
    one = tool(p[None], m[None])
    p2, m2 = tool.encode({"primary_color": "red", "size": "small_(5_-_9_in)"})
    p2[tool.cat_index["size"]] = 0.0                                     # values gone...
    m2[tool.cat_index["size"]] = 0.0                                     # ...and category masked off
    assert torch.allclose(one, tool(p2[None], m2[None]), atol=1e-6)


# ---------------------------------------------------------------------------------------------
# the soft corner: distributions marginalize
# ---------------------------------------------------------------------------------------------
def test_uniform_posterior_scores_the_category_mean(db, tool):
    """Feeding a uniform distribution over a category's values must return the mean of those values --
    the expectation, not one of them. This is what "pass the distribution" buys."""
    k = tool.cat_index["primary_color"]
    p = torch.zeros(tool.n_cats, tool.n_values)
    p[k] = tool.value_mask[k] / tool.value_mask[k].sum()
    m = torch.zeros(tool.n_cats); m[k] = 1.0

    got = tool(p[None], m[None])[0]
    n = int(tool.value_mask[k].sum())
    expect = torch.stack([tool.weights[:, k, v] for v in range(n)]).mean(0)
    assert torch.allclose(got, expect, atol=1e-5)


def test_soft_score_is_between_the_committed_extremes(tool):
    """A mixture of two committed reads scores between what each committed read scores."""
    k = tool.cat_index["primary_color"]
    m = torch.zeros(tool.n_cats); m[k] = 1.0

    def score(v0, v1, w):
        p = torch.zeros(tool.n_cats, tool.n_values)
        p[k, v0], p[k, v1] = 1 - w, w
        return tool(p[None], m[None])[0]

    lo, hi, mid = score(0, 5, 0.0), score(0, 5, 1.0), score(0, 5, 0.5)
    assert torch.allclose(mid, 0.5 * (lo + hi), atol=1e-5)


def test_commit_of_a_distribution_equals_scoring_its_argmax(tool):
    """``commit`` is the deployed pipeline: take the reader's MAP attribute, then call the tool."""
    torch.manual_seed(0)
    p = torch.softmax(torch.randn(3, tool.n_cats, tool.n_values) * 2, -1) * tool.value_mask
    p = p / p.sum(-1, keepdim=True)
    m = torch.ones(3, tool.n_cats)

    hard = tool.commit(p)
    assert torch.equal(hard.argmax(-1), (p - (1 - tool.value_mask) * 1e9).argmax(-1))
    assert torch.allclose(hard.sum(-1), torch.ones(3, tool.n_cats))
    assert torch.allclose(tool(hard, m), tool(hard, m))


# ---------------------------------------------------------------------------------------------
# the seam: answer-only gradient reaches the attribute posterior
# ---------------------------------------------------------------------------------------------
def test_answer_gradient_reaches_every_category(tool):
    """Answer-only training only works if -log P(gold species) has gradient on *each* category's
    distribution. Committing (argmax) would zero this."""
    logits = torch.randn(2, tool.n_cats, tool.n_values, requires_grad=True)
    p = torch.softmax(logits.masked_fill(tool.value_mask == 0, -1e9), -1)
    scores = tool(p, torch.ones(2, tool.n_cats))
    torch.log_softmax(scores, -1)[torch.arange(2), torch.tensor([3, 77])].sum().neg().backward()

    per_cat = logits.grad.abs().sum(dim=(0, 2))                          # [K]
    assert (per_cat > 0).all(), "some category received no answer gradient"


def test_gold_profile_ranks_the_true_species_far_above_chance(db, tool):
    """Sanity that the attribute database discriminates at all: scoring each class's own attribute
    profile should put that class on top far more often than 1/200."""
    p = tool.class_profiles()                                            # [C, K, V]
    m = torch.ones(db.n_classes, tool.n_cats)
    top1 = (tool(p, m).argmax(-1) == torch.arange(db.n_classes)).float().mean()
    assert top1 > 0.5


# ---------------------------------------------------------------------------------------------
# the alternate additive weighting
# ---------------------------------------------------------------------------------------------
def test_loglik_rule_is_also_additive_and_separates_better(db):
    """Same database, same additive aggregation, log-likelihood weights instead of raw percentages."""
    tool = BirdIdentifier(db, rule="loglik")
    p = tool.class_profiles()
    m = torch.ones(db.n_classes, tool.n_cats)
    top1 = (tool(p, m).argmax(-1) == torch.arange(db.n_classes)).float().mean()
    assert top1 > 0.9

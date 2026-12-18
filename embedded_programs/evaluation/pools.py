"""Canonical evaluation pools — one source of truth for the pool-label -> jsonl-path mapping that
every system (our solvers, the PAL/PoT baseline, frontier/OpenRouter) scores on.
"""
from __future__ import annotations

_ARITH_SNAP = "data/qwen_arith_wp_benchmark_v11_1_llm_generated_eval_snapshot_20260502_050757"
_ARITH_V112 = "data/qwen_arith_wp_benchmark_v11_2_llm_generated"

CANONICAL_POOLS: dict[str, dict[str, str]] = {
    "arith": {s: f"{_ARITH_SNAP}/eval_{s}.jsonl"
              for s in ("iid", "ast_ops", "lexical", "numeric_range", "length", "distractor")}
    | {"eval_deep_gen": f"{_ARITH_V112}/eval_deep_gen.jsonl",
       "eval_n7n8": f"{_ARITH_V112}/eval_n7n8.jsonl"},
    "sat": {
        "satbench": "data/satbench/normalized.jsonl",
        "eval_strategy": "data/20260501_190307_sat_source_anchored_50k/eval_strategy.jsonl",
        "long": "data/length_gen/20260601_long_sat_full.jsonl",
    },
    # Relational pools are procedural (built by scripts/data/relational_build_pot_eval.py); the
    # canonical eval slice is control on the adversarial latent dial (the frontier/PAL stress-test).
    "relational": {
        "control_latent": "data/relational/control_latent_eval.jsonl",
        "control_verbalizable": "data/relational/control_verbalizable_eval.jsonl",
        "reach_latent": "data/relational/reach_latent_eval.jsonl",
        "eligibility_latent": "data/relational/eligibility_latent_eval.jsonl",
    },
}


def resolve_pool(task: str, pool: str) -> str:
    """A known pool label -> its canonical path, or pass an absolute path through unchanged."""
    return CANONICAL_POOLS[task].get(pool, pool)

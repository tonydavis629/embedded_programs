from dataclasses import dataclass, field

from .constants import (
    DEFAULT_ARITHMETIC_EVAL_EXAMPLES,
    DEFAULT_LAYER_INDEX,
    DEFAULT_LAMBADA_EVAL_EXAMPLES,
    DEFAULT_PHASE1_STEPS,
    DEFAULT_PHASE2_STEPS,
    DEFAULT_CONTROL_STEPS,
    DEFAULT_PPL_EVAL_CHUNKS,
    SEQ_LEN,
)


@dataclass
class PhaseConfig:
    name: str
    total_steps: int
    batch_size: int
    warmup_steps: int
    arith_token_fraction: float
    lm_lr: float
    interface_lr: float | None = None
    eval_every: int = 1_000
    checkpoint_every: int = 1_000
    patience_steps: int | None = None


@dataclass
class ExperimentConfig:
    run_name: str
    seed: int = 2026
    seq_len: int = SEQ_LEN
    layer_index: int = DEFAULT_LAYER_INDEX
    phase1: PhaseConfig = field(
        default_factory=lambda: PhaseConfig(
            name="phase1",
            total_steps=DEFAULT_PHASE1_STEPS,
            batch_size=32,
            warmup_steps=max(50, DEFAULT_PHASE1_STEPS // 10),
            arith_token_fraction=0.20,
            lm_lr=5e-5,
        )
    )
    phase2: PhaseConfig = field(
        default_factory=lambda: PhaseConfig(
            name="phase2",
            total_steps=DEFAULT_PHASE2_STEPS,
            batch_size=32,
            warmup_steps=max(50, DEFAULT_PHASE2_STEPS // 10),
            arith_token_fraction=0.50,
            lm_lr=1e-5,
            interface_lr=1e-3,
        )
    )
    random_control: PhaseConfig = field(
        default_factory=lambda: PhaseConfig(
            name="random_control",
            total_steps=DEFAULT_CONTROL_STEPS,
            batch_size=32,
            warmup_steps=max(50, DEFAULT_CONTROL_STEPS // 10),
            arith_token_fraction=0.30,
            lm_lr=1e-5,
            interface_lr=1e-3,
        )
    )
    ppl_eval_chunks: int = DEFAULT_PPL_EVAL_CHUNKS
    lambada_eval_examples: int = DEFAULT_LAMBADA_EVAL_EXAMPLES
    arithmetic_eval_examples: int = DEFAULT_ARITHMETIC_EVAL_EXAMPLES

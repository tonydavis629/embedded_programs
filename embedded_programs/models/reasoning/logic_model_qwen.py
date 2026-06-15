"""
Logic reasoning model wrappers for Qwen3-0.6B.

Thin wrappers around the existing HornClauseHybridQwen and BaselineQwenNLI
models. The model architecture is identical — the horn_clause models are
already vocabulary-agnostic at the model level (they use SoftBCPInputs
tensors, not predicate names). These aliases exist for clarity in the
logic training pipeline.
"""

from embedded_programs.models.reasoning.horn_clause_model_qwen import (
    BaselineQwenNLI,
    HornClauseHybridQwen,
)


class LogicHybridQwen(HornClauseHybridQwen):
    """Hybrid Qwen3-0.6B with logic reasoning program.

    Identical architecture to HornClauseHybridQwen. The per-problem
    vocabulary mapping is handled by LogicEngine and CurriculumLogicBatchGenerator,
    not by the model itself.
    """
    pass


class BaselineQwenLogic(BaselineQwenNLI):
    """Plain Qwen3-0.6B for logic NLI baseline (Phase 1).

    Identical to BaselineQwenNLI.
    """
    pass

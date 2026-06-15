from embedded_programs.compiled_models.addition.addition_program import Spirit20EmbeddedProgram, GPT2BlockWithEmbeddedProgram
from .base_models.gpt2 import BaselineGPT2LM, GPT2BlockWithProgram
from .base_models.llama import LlamaBlockWithProgram
from .addition.gpt2_models import HybridGPT2LM
from .physics.physics_model import PhysicsHybridGPT2LM

# Backward compat aliases
LlamaBlockWithEmbeddedProgram = LlamaBlockWithProgram

__all__ = [
    "BaselineGPT2LM",
    "GPT2BlockWithProgram",
    "Spirit20EmbeddedProgram",
    "GPT2BlockWithEmbeddedProgram",
    "HybridGPT2LM",
    "PhysicsHybridGPT2LM",
    "FOLHybridGPT2",
    "HornClauseHybridGPT2",
    "BCPHybridGPT2",
    "SoftBCPHybridGPT2",
    "BaselineLlamaLM",
    "HybridLlamaLM",
    "LlamaBlockWithEmbeddedProgram",
    "LlamaBlockWithProgram",
]


def __getattr__(name):
    if name == "FOLHybridGPT2":
        from .reasoning.fol_model import FOLHybridGPT2
        return FOLHybridGPT2
    if name == "HornClauseHybridGPT2":
        from .reasoning.horn_clause_model import HornClauseHybridGPT2
        return HornClauseHybridGPT2
    if name == "BCPHybridGPT2":
        from .reasoning.bcp_model import BCPHybridGPT2
        return BCPHybridGPT2
    if name == "SoftBCPHybridGPT2":
        from .reasoning.soft_bcp_model import SoftBCPHybridGPT2
        return SoftBCPHybridGPT2
    if name in ("BaselineLlamaLM", "HybridLlamaLM"):
        from .llama_models import BaselineLlamaLM, HybridLlamaLM
        return {"BaselineLlamaLM": BaselineLlamaLM, "HybridLlamaLM": HybridLlamaLM}[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

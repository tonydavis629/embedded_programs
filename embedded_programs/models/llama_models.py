from embedded_programs.constants import DEFAULT_LLAMA_LAYER_INDEX, LLAMA_DIM
from embedded_programs.compiled_models.addition.addition_program import Spirit20EmbeddedProgram
from embedded_programs.models.base_models.llama import (
    BaselineLlamaLM,
    HybridLlamaLM as _BaseHybridLlamaLM,
    LlamaBlockWithProgram as LlamaBlockWithEmbeddedProgram,
)

__all__ = ["BaselineLlamaLM", "HybridLlamaLM", "LlamaBlockWithEmbeddedProgram"]


class HybridLlamaLM(_BaseHybridLlamaLM):
    """Llama + Spirit20 addition solver (broadcast path)."""

    def __init__(self, layer_index: int = DEFAULT_LLAMA_LAYER_INDEX, random_program: bool = False, seed: int = 0):
        program = Spirit20EmbeddedProgram(
            randomize_program=random_program, random_seed=seed, hidden_dim=LLAMA_DIM,
        )
        super().__init__(program=program, layer_index=layer_index, broadcast=True)

    def build_context(self, batch):
        return {
            "program_mask": batch["program_mask"],
            "operand_a_positions": batch["operand_a_positions"],
            "operand_b_positions": batch["operand_b_positions"],
            "operand_a_abacus": batch["operand_a_abacus"],
            "operand_b_abacus": batch["operand_b_abacus"],
        }

from embedded_programs.constants import DEFAULT_LAYER_INDEX
from embedded_programs.compiled_models.addition.addition_program import Spirit20EmbeddedProgram
from embedded_programs.models.base_models.gpt2 import HybridGPT2LM as _BaseHybridGPT2LM

__all__ = ["HybridGPT2LM"]


class HybridGPT2LM(_BaseHybridGPT2LM):
    """GPT-2 + Spirit20 addition solver."""

    def __init__(self, layer_index: int = DEFAULT_LAYER_INDEX, random_program: bool = False, seed: int = 0):
        program = Spirit20EmbeddedProgram(
            randomize_program=random_program, random_seed=seed,
        )
        super().__init__(program=program, layer_index=layer_index)

    def build_context(self, batch):
        return {
            "program_mask": batch["program_mask"],
            "operand_a_positions": batch["operand_a_positions"],
            "operand_b_positions": batch["operand_b_positions"],
            "operand_a_abacus": batch["operand_a_abacus"],
            "operand_b_abacus": batch["operand_b_abacus"],
        }

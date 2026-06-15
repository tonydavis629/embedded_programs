"""
Abacus embeddings encode digit significance for multi-digit arithmetic.

Each digit token receives a position embedding determined by its place value
(units, tens, hundreds, ...) rather than its sequential position in the string.
During training, the base offset beta is randomized uniformly over [1, k] to
prevent the model from relying on absolute position values, improving robustness
to operands of varying widths at inference time.
"""
import torch
import torch.nn as nn


ABACUS_DIM = 32
MAX_ABACUS_POSITIONS = 128
ABACUS_K = 100


class AbacusEmbedding(nn.Module):
    """
    Learned embedding table indexed by abacus position (digit significance).

    Maps significance indices returned by compute_abacus_positions to dense
    vectors that are added to token embeddings before the transformer layers.
    """

    def __init__(self, max_positions: int = MAX_ABACUS_POSITIONS, embed_dim: int = ABACUS_DIM):
        super().__init__()
        self.embedding = nn.Embedding(max_positions, embed_dim)
        self.max_positions = max_positions
        nn.init.normal_(self.embedding.weight, std=0.02)

    def forward(self, positions: torch.Tensor) -> torch.Tensor:
        return self.embedding(positions.clamp(0, self.max_positions - 1))


def compute_abacus_positions(
    digit_index_in_number: list[int],
    number_width: int,
    training: bool = True,
    rng=None,
    k: int = ABACUS_K,
) -> list[int]:
    """
    Compute abacus position indices for a sequence of digit tokens.

    Significance is defined as (number_width - 1 - idx), so the least
    significant digit (rightmost) maps to 0 and significance increases toward
    the most significant digit. A random offset beta, sampled uniformly from
    [1, k] during training, is added to every position in the number so that
    the model cannot rely on absolute index values. At inference beta is fixed
    to 1.
    """
    if training and rng is not None:
        beta = rng.randint(1, k)
    else:
        beta = 1
    positions = []
    for idx in digit_index_in_number:
        significance = number_width - 1 - idx
        positions.append(significance + beta)
    return positions

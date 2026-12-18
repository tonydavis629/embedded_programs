import torch

from embedded_programs.core.token_select import gather_masked_tokens


def test_gather_masked_tokens_packs_selected_tokens_in_order():
    ids = torch.tensor([[5, 9, 9, 1, 9], [9, 2, 2, 2, 9]])
    hidden = torch.arange(10.0).view(2, 5, 1)
    tokens, mask = gather_masked_tokens(hidden, ids == 9, 3)
    assert tokens.squeeze(-1).tolist() == [[1, 2, 4], [5, 9, 0]]
    assert mask.tolist() == [[1, 1, 1], [1, 1, 0]]

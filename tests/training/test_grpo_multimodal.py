"""Image-conditioned rewards must update an image-conditioned policy and reference."""
import contextlib
from types import SimpleNamespace

import torch
from torch import nn

from embedded_programs.training.grpo_text import generate, train_step


class ImagePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(0.))
        self.reference = False
        self.calls = []
        self.generation_config = SimpleNamespace(eos_token_id=1)

    @contextlib.contextmanager
    def disable_adapter(self):
        self.reference = True
        try:
            yield
        finally:
            self.reference = False

    def generate(self, input_ids, pixel_values, image_grid_thw, mm_token_type_ids, **kwargs):
        assert image_grid_thw.shape[0] == len(input_ids)
        assert mm_token_type_ids.eq(1).any()
        decisions = torch.where(pixel_values[:, 0] > 0, 3, 4)
        return torch.cat([input_ids, decisions[:, None], torch.ones_like(decisions[:, None])], 1)

    def forward(self, input_ids, attention_mask, pixel_values, image_grid_thw,
                mm_token_type_ids, logits_to_keep=0):
        assert mm_token_type_ids.shape == input_ids.shape
        assert mm_token_type_ids[:, -1].eq(0).all()
        self.calls.append((self.reference, torch.is_grad_enabled(), pixel_values.clone()))
        basis = torch.tensor([0., 0., 0., 1., -1., 0.])
        weight = self.weight * 0 if self.reference else self.weight
        logits = weight * pixel_values[:, :1] * basis
        return SimpleNamespace(logits=logits[:, None].expand(-1, logits_to_keep, -1))


def prepare(rows, completions=None):
    from embedded_programs.core.completions import append_completions
    inputs = {'input_ids': torch.tensor([[0, 2, 5], [2, 5, 2]])[:len(rows)],
        'attention_mask': torch.tensor([[0, 1, 1], [1, 1, 1]])[:len(rows)],
        'mm_token_type_ids': torch.tensor([[0, 1, 0], [1, 0, 0]])[:len(rows)],
        'pixel_values': torch.tensor(rows, dtype=torch.float32)[:, None],
        'image_grid_thw': torch.ones(len(rows), 3, dtype=torch.long)}
    if completions is None:
        return inputs
    full = append_completions(inputs, completions, pad_id=0)
    return full, [3] * len(rows)


def test_generation_and_reward_gradients_use_the_same_images(monkeypatch):
    import embedded_programs.training.grpo_text as module
    monkeypatch.setattr(module, 'fast_generation', lambda _: contextlib.nullcontext())
    model = ImagePolicy()
    tok = SimpleNamespace(pad_token_id=0, eos_token_id=1)
    completions = generate(model, tok, [1., -1.], max_new=2, batch=2, device='cpu',
                           sample=False, include_eos=True, prepare_batch=prepare)
    assert completions == [[3, 1], [4, 1]]
    stats = train_step(model, tok, torch.optim.SGD(model.parameters(), lr=.1),
        [(1., [3], [1.]), (-1., [4], [1.])], micro=2, w_kl=.1, device='cpu', prepare_batch=prepare)
    assert stats['grad_norm'] > 0 and model.weight > 0
    assert len(model.calls) == 2
    assert model.calls[0][:2] == (True, False)
    assert model.calls[1][:2] == (False, True)
    assert torch.equal(model.calls[0][2], model.calls[1][2])

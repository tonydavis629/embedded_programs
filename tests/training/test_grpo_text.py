"""Completion boundaries and group credit determine which tokens learn."""
from types import SimpleNamespace

import torch
from torch import nn

from embedded_programs.training.grpo_text import advantages, expand_advantages, generate, seq_logprobs


def test_homogeneous_groups_have_zero_centered_credit():
    assert advantages([1., 1., -.25, -.25], G=2, baseline="mean_center") == [0.] * 4
    assert advantages([1., -1.], G=2, baseline="mean_center") == [1., -1.]


def test_expansion_has_one_credit_per_completion_token():
    assert expand_advantages([.5, -.5], [[1, 2], [3]]) == [[.5, .5], [-.5]]


def test_logprobs_mask_prompt_and_padding_but_score_first_completion():
    class LM(nn.Module):
        def forward(self, input_ids, attention_mask, logits_to_keep=0):
            return SimpleNamespace(logits=torch.zeros(*input_ids[:, -logits_to_keep:].shape, 7))

    ids = torch.tensor([[1, 2, 3, 4, 0], [1, 2, 3, 4, 5]])
    lp, mask = seq_logprobs(LM(), ids, ids.ne(0), [2, 3])
    assert mask.tolist() == [[False, True, True, False], [False, False, True, True]]
    assert torch.allclose(lp[mask], torch.full((4,), -torch.log(torch.tensor(7.))))
    assert lp[~mask].eq(0).all()


def test_completion_logprobs_and_gradients_match_full_vocabulary_projection():
    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = nn.Embedding(7, 4)
            self.output = nn.Linear(4, 7)

        def forward(self, input_ids, attention_mask, logits_to_keep=0):
            hidden = self.embedding(input_ids).cumsum(1)
            return SimpleNamespace(logits=self.output(hidden[:, -logits_to_keep:]))

    model = LM()
    ids = torch.tensor([[1, 2, 3, 4, 0], [1, 2, 3, 4, 5]])
    attention = ids.ne(0)
    lp, mask = seq_logprobs(model, ids, attention, [2, 3])
    full = model(ids, attention).logits[:, :-1].log_softmax(-1)
    expected = full.gather(-1, ids[:, 1:, None]).squeeze(-1) * mask
    assert torch.allclose(lp, expected)
    actual_grad = torch.autograd.grad(lp.sum(), list(model.parameters()), retain_graph=True)
    expected_grad = torch.autograd.grad(expected.sum(), list(model.parameters()))
    for actual, expected in zip(actual_grad, expected_grad):
        assert torch.allclose(actual, expected, atol=1e-6)


def test_generation_stops_at_either_family_eos(monkeypatch):
    import contextlib
    import embedded_programs.training.grpo_text as module

    class LM:
        generation_config = SimpleNamespace(eos_token_id=[1, 106])

        def generate(self, input_ids, **kwargs):
            assert set(kwargs["eos_token_id"]) == {1, 106}
            return torch.cat((input_ids, torch.tensor([[3, 106, 0], [4, 1, 0]])), 1)

    monkeypatch.setattr(module, "fast_generation", lambda model: contextlib.nullcontext())
    tok = SimpleNamespace(pad_token_id=0, eos_token_id=[1, 106])
    result = generate(LM(), tok, [[2], [2]], max_new=3, batch=2, device="cpu", sample=False)
    assert result == [[3], [4]]
    training = generate(LM(), tok, [[2], [2]], max_new=3, batch=2, device="cpu", sample=False,
                        include_eos=True)
    assert training == [[3, 106], [4, 1]]


def test_reward_can_train_the_decision_to_stop():
    """The terminal action belongs to the rewarded trajectory, including empty text."""
    from embedded_programs.training.grpo_text import train_step

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = nn.Parameter(torch.zeros(7))

        def forward(self, input_ids, attention_mask, logits_to_keep=0):
            return SimpleNamespace(logits=self.logits.expand(input_ids.shape[0], logits_to_keep, -1))

    model = LM()
    opt = torch.optim.SGD(model.parameters(), lr=.1)
    before = model.logits.softmax(0)[1].item()
    stats = train_step(model, SimpleNamespace(pad_token_id=0), opt,
                       [([2, 3], [1], [1.])], micro=1, w_kl=0., device="cpu")
    assert stats["grad_norm"] > 0
    assert model.logits.softmax(0)[1].item() > before


def test_tool_terminator_does_not_credit_eos_padding_as_a_policy_action(monkeypatch):
    import contextlib
    import embedded_programs.training.grpo_text as module

    class LM:
        generation_config = SimpleNamespace(eos_token_id=1)

        def generate(self, input_ids, **kwargs):
            assert kwargs["stop_strings"] == ["]"]
            return torch.cat((input_ids, torch.tensor([[3, 4, 1, 1]])), 1)

    monkeypatch.setattr(module, "fast_generation", lambda model: contextlib.nullcontext())
    tok = SimpleNamespace(pad_token_id=1, eos_token_id=1,
                          decode=lambda ids: '"son"]' if len(ids) >= 2 else '"son')
    assert generate(LM(), tok, [[2]], max_new=4, batch=1, device="cpu", sample=False,
                    include_eos=True, stop_strings=["]"]) == [[3, 4]]


def test_kl_update_matches_objective_without_overlapping_reference_activations():
    """A reference forward must fit without the policy's saved activations."""
    import contextlib
    import weakref
    from embedded_programs.training.grpo_text import train_step

    class LM(nn.Module):
        def __init__(self):
            super().__init__()
            self.adapter = nn.Parameter(torch.linspace(-.3, .3, 7))
            self.reference = False
            self.saved = lambda: None

        @contextlib.contextmanager
        def disable_adapter(self):
            self.reference = True
            try:
                yield
            finally:
                self.reference = False

        def forward(self, input_ids, attention_mask, logits_to_keep=0):
            if self.reference:
                if self.saved() is not None:
                    raise RuntimeError("reference overlaps policy activation memory")
                logits = torch.zeros(7)
            else:
                activation = self.adapter * 1.
                self.saved = weakref.ref(activation)
                logits = activation.sin()
            return SimpleNamespace(logits=logits.expand(input_ids.shape[0], logits_to_keep, -1))

    model = LM()
    expected = model.adapter.detach().clone().requires_grad_()
    lp = expected.sin().log_softmax(0)[torch.tensor([3, 4, 1])]
    credit = torch.tensor([.5, .5, -.25])
    difference = -torch.log(torch.tensor(7.)) - lp
    kl = (difference.exp() - difference - 1).mean()
    objective = -(credit * lp).mean() + .1 * kl
    gradient, = torch.autograd.grad(objective, expected)
    assert gradient.norm() < 1.  # The independent expected update needs no clipping.
    stats = train_step(model, SimpleNamespace(pad_token_id=0),
                       torch.optim.SGD(model.parameters(), lr=.1),
                       [([1, 2], [3, 4], [.5, .5]), ([2], [1], [-.25])],
                       micro=1, w_kl=.1, device="cpu")
    assert torch.allclose(model.adapter, expected - .1 * gradient, atol=1e-6)
    assert abs(stats["kl"] - kl.item()) < 1e-6

"""Public argument grammars constrain both sampling and its policy likelihood."""
import torch


class Tokenizer:
    eos_token_id = 1

    def encode(self, text, **kwargs):
        return list(map(ord, text))


def test_numeric_call_cannot_end_early_or_emit_out_of_range_arguments():
    from embedded_programs.training.argument_constraints import NumericCallConstraint
    grammar = NumericCallConstraint(Tokenizer(), [2, 12])
    processor = grammar.processor(2)
    ids = torch.tensor([[66, 32]])
    text = ''
    for _ in range(20):
        scores = torch.zeros(1, 128)
        scores[:, 1] = 100.  # Malicious preference for immediate EOS.
        scores[:, ord('9')] = 90.
        token = processor(ids, scores).argmax(-1)
        ids = torch.cat([ids, token[:, None]], 1)
        if int(token) == 1:
            break
        text += chr(int(token))
    assert text.endswith(' ;')
    values = list(map(int, text[:-2].split()))
    assert len(values) == 2 and 0 <= values[0] <= 2 and 0 <= values[1] <= 12


def test_teacher_likelihood_is_normalized_over_exactly_the_generation_choices():
    from embedded_programs.training.argument_constraints import NumericCallConstraint
    grammar = NumericCallConstraint(Tokenizer(), [2])
    ids = torch.tensor([[66, 32, ord('1'), 32, 59]])
    logits = torch.zeros(1, 3, 128, requires_grad=True)
    mask = torch.ones(1, 3, dtype=torch.bool)
    lp = grammar.logprobs(logits, ids, [2], first=2, completion_mask=mask)
    assert torch.allclose(lp, torch.tensor([[-torch.log(torch.tensor(3.)), 0., 0.]]))
    (-lp.sum()).backward()
    assert logits.grad[0, 0, ord('9')] == 0
    assert logits.grad[0, 0, ord('1')] < 0
    assert logits.grad[0, 0, ord('0')] > 0


def test_teacher_constraint_handles_prompt_padding_and_variable_completion_lengths():
    from embedded_programs.training.argument_constraints import NumericCallConstraint
    grammar = NumericCallConstraint(Tokenizer(), [12])
    ids = torch.tensor([[66, 32, 49, 50, 32, 59], [66, 32, 66, 50, 32, 59]])
    mask = torch.tensor([[1, 1, 1, 1], [0, 1, 1, 1]], dtype=torch.bool)
    logits = torch.zeros(2, 4, 128)
    lp = grammar.logprobs(logits, ids, [2, 3], first=2, completion_mask=mask)
    assert torch.isfinite(lp).all() and lp[1, 0] == 0
    assert torch.allclose(lp[0, :2], torch.tensor([-torch.log(torch.tensor(10.)), -torch.log(torch.tensor(4.))]))


def test_invalid_teacher_trace_is_rejected_instead_of_getting_a_finite_policy_score():
    import pytest
    from embedded_programs.training.argument_constraints import NumericCallConstraint
    grammar = NumericCallConstraint(Tokenizer(), [2])
    with pytest.raises(ValueError, match='outside the public argument grammar'):
        grammar.logprobs(torch.zeros(1, 1, 128), torch.tensor([[66, 32, 57]]), [2],
                         first=2, completion_mask=torch.ones(1, 1, dtype=torch.bool))


def test_grpo_update_uses_the_constrained_reference_and_policy_objective():
    import contextlib
    from types import SimpleNamespace
    from embedded_programs.training.argument_constraints import NumericCallConstraint
    from embedded_programs.training.grpo_text import train_step

    class LM(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.logits = torch.nn.Parameter(torch.linspace(-.3, .3, 128))
            self.reference = False

        @contextlib.contextmanager
        def disable_adapter(self):
            self.reference = True
            try:
                yield
            finally:
                self.reference = False

        def forward(self, input_ids, attention_mask, logits_to_keep=0):
            values = torch.zeros_like(self.logits) if self.reference else self.logits
            return SimpleNamespace(logits=values.expand(len(input_ids), logits_to_keep, -1))

    model = LM()
    expected = model.logits.detach().clone().requires_grad_()
    lp = expected[48:51].log_softmax(-1)[[0, 1]]
    difference = -torch.log(torch.tensor(3.)) - lp
    objective = (lp[0] - lp[1] + .1 * (difference.exp() - difference - 1).sum()) / 6
    gradient, = torch.autograd.grad(objective, expected)
    grammar = NumericCallConstraint(Tokenizer(), [2])
    samples = [([66, 32], [48, 32, 59], [-1.] * 3),
               ([66, 32], [49, 32, 59], [1.] * 3)]
    train_step(model, SimpleNamespace(pad_token_id=0), torch.optim.SGD(model.parameters(), lr=.1),
               samples, micro=2, w_kl=.1, device='cpu', constraint=grammar)
    assert torch.allclose(model.logits, expected - .1 * gradient, atol=1e-7)

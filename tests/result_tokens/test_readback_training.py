"""Speaker training covers rare answer names and keeps result replay local."""
from collections import Counter
import random
from decimal import Decimal

import pytest
import torch
from embedded_programs.result_tokens.tasks import NumericFeatures

from scripts.train import result_tokens as training
from tests.result_tokens.test_result_readback import fixture


def test_balanced_training_sampler_covers_rare_answers():
    rows = [{'id': i, 'answer': 'common'} for i in range(99)]
    rows.append({'id': 99, 'answer': 'rare'})
    sampler = training.TaskSampler(rows, balanced=True)
    selected = sampler.sample(random.Random(4), 1000)
    counts = Counter(r['answer'] for r in selected)
    assert 450 < counts['rare'] < 550
    assert all(row in rows for row in selected)


def test_training_result_replay_changes_future_tokens_and_does_not_persist():
    _, program, model = fixture()
    inputs = {'input_ids': torch.tensor([[1, 2, 3, 0, 4, 5]]),
              'result_positions': torch.tensor([3])}
    original = model(**inputs).logits.detach()
    with training.result_replay(model, torch.tensor([[0., 1., 0.]])):
        replayed = model(**inputs).logits
    assert torch.equal(original[:, :3], replayed[:, :3])
    assert not torch.allclose(original[:, 4:], replayed[:, 4:])
    assert torch.equal(original, model(**inputs).logits)
    assert not program._forward_hooks
    replayed[:, 4:].square().mean().backward()
    assert model.bridge.projection.weight.grad.abs().sum() > 0


def test_chosen_result_training_does_not_need_to_recompute_the_frozen_solver():
    _, program, model = fixture()
    original = program.forward
    calls = []

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    program.forward = counted
    inputs = {'input_ids': torch.tensor([[1, 2, 3, 0, 4, 5]]),
              'result_positions': torch.tensor([3])}
    with training.result_replay(model, torch.tensor([[0., 1., 0.]])):
        model(**inputs).logits.square().mean().backward()
    assert not calls
    model(**inputs)
    assert len(calls) == 1


def test_ambiguous_replay_laws_keep_the_supervised_winner_even_below_half_mass():
    torch.manual_seed(7)
    classes = torch.arange(12).repeat(8)
    laws = training.synthetic_results(classes, 12, random.Random(0), ambiguous=True)
    assert torch.equal(laws.argmax(-1), classes)
    assert torch.allclose(laws.sum(-1), torch.ones(len(classes)))
    assert (laws.max(-1).values < .5).any()
    assert torch.isfinite(laws).all()


def test_grouped_replay_practices_competing_public_answer_names():
    vocabulary = ['no', 'yes', '0', '1', '2', 'red', 'blue']
    alternatives = training.replay_alternatives(vocabulary, [['no', 'yes'], ['0', '1', '2'], ['red', 'blue']])
    classes = torch.arange(len(vocabulary)).repeat(64)
    laws = training.synthetic_results(classes, len(vocabulary), random.Random(3),
        ambiguous=True, alternative_mask=alternatives)
    allowed = alternatives[classes] | torch.nn.functional.one_hot(classes, len(vocabulary)).bool()
    assert (laws[~allowed] == 0).all()
    assert torch.equal(laws.argmax(-1), classes)
    assert torch.allclose(laws.sum(-1), torch.ones(len(classes)))
    assert (laws.gt(0).sum(-1) >= 2).all()


def test_numeric_replay_pairs_exact_result_features_with_varied_text_targets():
    features = NumericFeatures()
    results, answers = training.synthetic_numbers(features, 2048, random.Random(3), device='cpu')
    values = [Decimal(answer) for answer in answers]
    # Re-encode the independently decoded text: every supervised answer must
    # describe the exact value carried by its result token.
    normalized = [value.normalize().as_tuple() for value in values]
    mantissa = torch.tensor([(-1)**v.sign * int(''.join(map(str, v.digits))) for v in normalized])
    exponent = torch.tensor([v.exponent if value else 0 for v, value in zip(normalized, values)])
    assert torch.equal(results[:, :-1], features(mantissa, exponent))
    assert (results[:, -1] == 1).all()
    assert any(v < 0 for v in values) and any(v == 0 for v in values)
    assert any(v != v.to_integral_value() for v in values)
    assert len(set(values)) > 700
    assert max(values) > 100000


def test_split_task_batch_backpropagates_the_whole_batch_gradient():
    from contextlib import nullcontext
    ids = torch.tensor([[1, 2, 3, 0, 4, 5], [6, 7, 0, 8, 9, 10], [1, 3, 5, 0, 7, 9], [2, 4, 0, 6, 8, 10]])
    mask = torch.ones_like(ids)
    mask[3, 4:] = 0                                   # unequal supervised token counts per row
    score = torch.zeros_like(ids, dtype=torch.bool)
    score[:, 1:] = True
    positions = torch.tensor([3, 2, 3, 2])

    def pieces(size):
        return [({'input_ids': ids[i:i + size], 'attention_mask': mask[i:i + size],
                  'result_positions': positions[i:i + size]}, score[i:i + size], nullcontext())
                for i in range(0, len(ids), size)]

    results = []
    for size in (4, 2, 1):
        _, _, model = fixture()
        loss = training.task_backward(model, pieces(size))
        results.append((loss, model.bridge.projection.weight.grad.clone(),
                        next(model.backbone.parameters()).grad.clone()))
    for loss, bridge, backbone in results[1:]:
        assert loss == pytest.approx(results[0][0], rel=1e-6)
        assert torch.allclose(bridge, results[0][1], atol=1e-6)
        assert torch.allclose(backbone, results[0][2], atol=1e-6)


def test_numeric_replay_can_cover_declared_large_exponents():
    features = NumericFeatures()
    results, answers = training.synthetic_numbers(features, 256, random.Random(2), device='cpu',
        exponent_values=[6], exponent_weights=[1])
    values = [Decimal(a) for a in answers]
    assert any(abs(v) >= 10**10 for v in values)
    normalized = [v.normalize().as_tuple() for v in values]
    mantissa = torch.tensor([(-1)**v.sign * int(''.join(map(str, v.digits))) for v in normalized])
    exponent = torch.tensor([v.exponent if value else 0 for v, value in zip(normalized, values)])
    assert torch.equal(results[:, :-1], features(mantissa, exponent))


def test_speaker_warm_start_changes_readback_without_overwriting_frozen_reader(tmp_path):
    from embedded_programs.result_tokens.checkpoints import restore_speaker
    from embedded_programs.evaluation.paper_study.data import file_digest
    _, program, model = fixture()
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.bridge.parameters():
        p.requires_grad_(True)
    ids = torch.tensor([[1, 2, 3, 0, 4, 5]])
    inputs = {'input_ids': ids, 'result_positions': torch.tensor([3])}
    before = model(**inputs).logits.detach()
    reader = {k: v.clone() for k, v in program.state_dict().items()}
    path = tmp_path/'speaker.pt'
    torch.save({n: p.detach() + .3 for n, p in model.named_parameters() if p.requires_grad}, path)
    restore_speaker(model, {'path': str(path), 'sha256': file_digest(path)})
    assert not torch.equal(before[:, 4:], model(**inputs).logits[:, 4:])
    assert all(torch.equal(v, program.state_dict()[k]) for k, v in reader.items())
    with pytest.raises(ValueError, match='checksum'):
        restore_speaker(model, {'path': str(path), 'sha256': 'changed'})

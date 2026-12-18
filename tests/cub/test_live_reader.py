"""Behavioral checks for a differentiable, zero-LoRA-compatible CUB read."""
import copy

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from embedded_programs.cub.reader import AttributeReadHead, image_tokens_from_inputs
from embedded_programs.cub.live_reader import live_image_tokens, prepare_reader_backbone


def fixture():
    torch.manual_seed(7)
    model = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=32,
        intermediate_size=64, num_hidden_layers=3, num_attention_heads=4,
        num_key_value_heads=4, attention_dropout=0.0)).eval()
    inputs = {'input_ids': torch.tensor([[1, 7, 7, 4], [1, 7, 7, 5]]),
              'attention_mask': torch.ones(2, 4, dtype=torch.long)}
    return model, inputs


def test_zero_lora_preserves_frozen_features_bitwise():
    model, inputs = fixture()
    with torch.no_grad():
        cached, mask = image_tokens_from_inputs(model, inputs, read_layer=2, n_img=3, img_token_id=7)
    live = prepare_reader_backbone(copy.deepcopy(model), read_layer=2, rank=4,
                                   alpha=8, linear_attention=False).eval()
    with torch.no_grad():
        actual, actual_mask = live_image_tokens(live, inputs, n_img=3, img_token_id=7)
    assert torch.equal(actual, cached.half())
    assert torch.equal(actual_mask, mask.bool())


def test_answer_loss_overfits_and_updates_lora_and_residual():
    model, inputs = fixture()
    model = prepare_reader_backbone(model, read_layer=2, rank=4, alpha=8,
                                     linear_attention=False)
    head = AttributeReadHead(n_cats=2, n_values=2, value_mask=torch.ones(2, 2),
                             hidden=32, dim=16, n_heads=2, n_layers=1)
    # Two fixed compiled class-attribute rows; the answer is supervision only.
    table = torch.tensor([[1., -1., 1., -1.], [-1., 1., -1., 1.]])
    labels = torch.tensor([0, 1])
    # Put the differing token before the image, so causal states can distinguish rows.
    inputs['input_ids'][:, 0] = torch.tensor([2, 3])
    params = [p for p in model.parameters() if p.requires_grad] + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=.005)
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    with torch.no_grad():
        initial, _ = live_image_tokens(model, inputs, n_img=2, img_token_id=7)
    losses, gradient = [], 0.
    for _ in range(100):
        h, m = live_image_tokens(model, inputs, n_img=2, img_token_id=7)
        scores = head.posterior(h.float(), m).flatten(1) @ table.T * 5
        loss = torch.nn.functional.cross_entropy(scores, labels)
        opt.zero_grad()
        loss.backward()
        gradient += sum(float(p.grad.abs().sum()) for p in model.parameters()
                        if p.requires_grad and p.grad is not None)
        opt.step()
        losses.append(float(loss.detach()))
    assert gradient > 0
    assert losses[-1] < .05 and losses[-1] < losses[0] / 5
    assert all('lora_' in n for n in before)
    assert any(not torch.equal(before[n], p) for n, p in model.named_parameters() if n in before)
    with torch.no_grad():
        final, _ = live_image_tokens(model, inputs, n_img=2, img_token_id=7)
    assert not torch.equal(initial, final)


def test_checkpoint_restores_live_residual_head_and_scale(tmp_path):
    from scripts.train.cub_space import restore, save_checkpoint

    model, inputs = fixture()
    model = prepare_reader_backbone(model, read_layer=2, rank=4, alpha=8,
                                     linear_attention=False).eval()
    head = AttributeReadHead(n_cats=2, n_values=2, value_mask=torch.ones(2, 2),
                             hidden=32, dim=16, n_heads=2, n_layers=1).eval()
    scale = torch.nn.Parameter(torch.tensor(3.))
    with torch.no_grad():
        for name, param in model.named_parameters():
            if 'lora_B' in name:
                param.normal_(std=.03)
        residual, mask = live_image_tokens(model, inputs, n_img=2, img_token_id=7)
        expected = head.posterior(residual.float(), mask) * scale
    checkpoint = save_checkpoint(tmp_path, model, head, scale, {}, 1, 2)
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:
                param.add_(.1)
        head.query.add_(1.)
        scale.add_(10.)
    restore(checkpoint, model, head, scale)
    with torch.no_grad():
        restored, mask = live_image_tokens(model, inputs, n_img=2, img_token_id=7)
        actual = head.posterior(restored.float(), mask) * scale
    assert torch.equal(restored, residual)
    assert torch.equal(actual, expected)

"""CUB retraining preserves partial batches and restores one complete learned state."""
import torch


def test_epoch_visits_every_image_once_and_checkpoint_restores_predictions(tmp_path):
    from scripts.controls.cub_frozen_reader import train_epoch, save_checkpoint

    class Head(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(4, 3)
        def posterior(self, h, m, temperature):
            return self.linear(h[:, 0]).softmax(-1)[:, None]

    class Tool(torch.nn.Module):
        def forward(self, p):
            return p[:, 0]

    head, tool = Head(), Tool()
    scale = torch.nn.Parameter(torch.tensor(1.))
    optimizer = torch.optim.AdamW([*head.parameters(), scale], lr=.01)
    h, mask, labels = torch.randn(5, 1, 4), torch.ones(5, 1), torch.arange(5) % 3
    cfg = {'batch_size': 3, 'temperature': 1., 'device': 'cpu', 'commit_in_training': 'soft'}
    result = train_epoch(head, tool, scale, optimizer, None, h, mask, labels, cfg)
    assert result['presentations'] == 5 and result['updates'] == 2
    assert sorted(result['order']) == list(range(5))
    assert result['gradient_norm'] > 0
    before = (tool(head.posterior(h, mask, 1.)) * scale).detach()
    entry = save_checkpoint(tmp_path, head, scale, cfg, epoch=1, presentations=5)
    with torch.no_grad():
        scale.add_(17.)
        head.linear.weight.zero_()
    saved = torch.load(entry['path'], weights_only=True)
    head.load_state_dict(saved['head'])
    with torch.no_grad():
        scale.copy_(saved['scale'])
    after = tool(head.posterior(h, mask, 1.)) * scale
    assert torch.equal(before, after)

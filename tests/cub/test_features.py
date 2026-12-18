"""Fresh features preserve public image identity and the actual backbone width."""
import torch


def test_feature_export_has_no_labels_and_uses_observed_hidden_width(tmp_path):
    from scripts.data.cub.cache_features import export_features

    class Backend:
        device = 'cpu'

        def features(self, rows, timer):
            ids = torch.tensor([r['input']['image_id'] for r in rows])
            hidden = ids[:, None, None].expand(-1, 3, 7).float()
            mask = torch.ones(len(rows), 3, dtype=torch.bool)
            return hidden, mask, [False] * len(rows), {'images': len(rows)}

    rows = [{'id': str(i), 'input': {'image_id': i}, 'metadata': {'group': str(i)}}
            for i in [7, 2, 19]]
    entry = export_features(Backend(), rows, batch_size=2, out=tmp_path, split='train')
    cache = torch.load(entry['path'], weights_only=True)
    assert set(cache) == {'hidden', 'mask', 'image_ids'}
    assert cache['hidden'].shape == (3, 3, 7)
    assert cache['hidden'].dtype == torch.float16
    assert cache['image_ids'].tolist() == [7, 2, 19]
    assert cache['hidden'][:, 0, 0].tolist() == [7., 2., 19.]
    assert entry['counts']['images'] == 3

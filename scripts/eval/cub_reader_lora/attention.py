"""Final live-LoRA CUB attention panels and corrected part-hit diagnostics.

The untrained arm uses epoch-zero head/zero LoRA and the verified historical
features. The trained arm uses the final fixed head AND its trained backbone.
Species correctness is read from frozen scored predictions, never answer files.
"""
import argparse
import copy
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs, read_jsonl
from embedded_programs.evaluation.paper_study.engine import dump
from embedded_programs.cub.program import load_bird_db
from scripts.eval.cub_attention.attention_grounding import grounding, image_geometry
from scripts.eval.cub_attention.attention_overlays import render_maps
from scripts.eval.cub_attention.build_attention_figure import render_figure
from scripts.train.cub_space import attach, build, features, restore


class FeatureArm(torch.nn.Module):
    """Route each panel's paired residual tensors into that arm's own read head."""
    def __init__(self, head, start, width):
        super().__init__()
        self.head, self.start, self.width = head, start, width

    def attention(self, hidden, mask):
        return self.head.attention(hidden[..., self.start:self.start + self.width], mask)


@torch.no_grad()
def run(cfg):
    state = json.loads(Path(cfg['run']).read_text())
    assert state['status'] == 'complete'
    train = state['config']
    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    model, proc, head, tool, scale, manifest, train_cache = build(train)
    del train_cache
    model = attach(model, train)
    restore(state['initial_checkpoint'], model, head, scale)
    untrained = copy.deepcopy(head).eval()
    final = state['checkpoints'][-1]
    restore(final, model, head, scale)
    model.eval()
    head.eval()
    rows = load_inputs(manifest, 'test')
    ids = [row['input']['image_id'] for row in rows]
    paths = [Path(row['input']['image_path']) for row in rows]
    summary = json.loads(Path(train['feature_summary']).read_text())
    old = torch.load(summary['features']['test']['path'], map_location='cpu', mmap=True, weights_only=True)
    assert old['image_ids'].tolist() == ids
    target = out / 'final_test.features.pt'
    if target.exists():
        live = torch.load(target, map_location='cpu', mmap=True, weights_only=True)
    else:
        hidden, mask = torch.empty_like(old['hidden']), torch.empty_like(old['mask'])
        for start in range(0, len(rows), train['eval_batch']):
            chunk = rows[start:start + train['eval_batch']]
            h, m = features(model, proc, chunk, train)
            hidden[start:start + len(chunk)] = h.cpu()
            mask[start:start + len(chunk)] = m.cpu()
        live = {'hidden': hidden, 'mask': mask, 'image_ids': torch.tensor(ids)}
        torch.save(live, target)
    assert torch.equal(live['mask'], old['mask'])
    # This ablation measures representation changes without accessing species targets.
    with model.disable_adapter():
        zero, _ = features(model, proc, rows[:train['eval_batch']], train)
    delta = live['hidden'][:len(zero)].float() - zero.cpu().float()
    diag = {'config': cfg, 'training_config': train, 'checkpoint': final,
            'feature_sha256': file_digest(target),
            'lora_residual_ablation': {'max_absolute_change': float(delta.abs().max()),
                                       'rms_change': float(delta.square().mean().sqrt())},
            'renderer_sha256': file_digest('scripts/eval/cub_attention/attention_overlays.py'),
            'geometry_sha256': file_digest('embedded_programs/cub/grounding.py'),
            'arms': {}}
    # Retain just the small read heads on GPU while measuring maps.
    del model, proc, zero
    torch.cuda.empty_cache()
    db = load_bird_db(Path(train['database_root']))
    geometry = image_geometry(ids, paths, train['device'], vlm=train['vlm'],
        root=train['database_root'], max_image_pixels=train.get('max_image_pixels'))
    for name, reader, cache in [('untrained', untrained, old), ('exact', head, live)]:
        kwargs = dict(sigma=cfg['sigma'], n_perm=cfg['n_perm'], batch=cfg['batch'], device=train['device'])
        score = grounding(reader, cache['hidden'], cache['mask'], *geometry, db.categories, **kwargs)
        score['cross_image'] = grounding(reader, cache['hidden'], cache['mask'], *geometry,
                                          db.categories, **(kwargs | {'n_perm': 8}), shift_parts=True)
        score['plain'] = grounding(reader, cache['hidden'], cache['mask'], *geometry,
                                    db.categories, **kwargs, contrast=False)
        diag['arms'][name] = score
    frozen_test = state['fixed_evaluations'][str(final['epoch'])]
    diag['species_metrics'] = frozen_test['metrics']
    chosen = [ids.index(i) for i in cfg['image_ids']]
    width = live['hidden'].shape[-1]
    paired = {'hidden': torch.cat([old['hidden'][chosen], live['hidden'][chosen]], dim=-1),
              'mask': live['mask'][chosen]}
    panel_cfg = cfg | {k: train[k] for k in ('device', 'vlm', 'database_root', 'max_image_pixels')}
    panel_cfg['maps_png'] = str(out / 'fig_cub_attention_maps.png')
    render_maps(panel_cfg, paired, cfg['image_ids'], [paths[i] for i in chosen],
        {'untrained': FeatureArm(untrained, 0, width), 'exact': FeatureArm(head, width, width)}, db.categories)
    torch.save({name: reader.attention(cache['hidden'][chosen].to(train['device']).float(),
                cache['mask'][chosen].to(train['device'])).cpu()
                for name, reader, cache in [('untrained', untrained, old), ('exact', head, live)]},
               out / 'selected_attention.pt')
    dump(out / 'diagnostics.json', diag)
    (out / 'fig_cub_attention.tex').write_text(render_figure(diag))
    caption = (f"Attribute-query attention before and after species-label training, {train['backbone']} "
        f"reader LoRA at layer {train['read_layer']}. The same two CUB test images and four categories "
        "are shown for the untrained model and final fixed checkpoint. The trained maps use both "
        "the trained category reader and trained backbone LoRA. Eight-head mean attention has the "
        "28-query mean subtracted; its positive remainder is independently scaled to panel p99.5 "
        "and bilinearly interpolated without Gaussian smoothing. Brightness does not compare "
        "attention magnitude between panels. Full native aspect ratios are retained. Rings mark "
        "visible human parts; keypoints and attribute labels provide no training signal.\n")
    (out / 'caption.md').write_text(caption)
    print(json.dumps({'output': str(out), 'part_hit': {n: r['accuracy'] for n, r in diag['arms'].items()}}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config', type=Path)
    args = ap.parse_args()
    run(json.loads(args.config.read_text()))

#!/usr/bin/env python
"""Audit frozen CUB attention geometry and concentration without fitting or choosing images.

Writes small JSON measurements and the matched visualization. Large feature caches remain
memory mapped in place. Part annotations are scoring targets only; readers see hidden/mask.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.cub.program import BirdIdentifier, load_bird_db
from embedded_programs.cub.grounding import (
    _image_processor, cub_split, load_part_locs)
from embedded_programs.cub.reader import prepare_vlm_inputs
from scripts.eval.cub_attention.attention_grounding import grounding, image_geometry, species_accuracy
from scripts.eval.cub_attention.attention_overlays import render_maps, upsample_contrast, visible_part, SHOW
from scripts.eval.cub_attention.attention_sources import build_reader, load_feature_rows


def distribution_stats(p):
    """Entropy and concentration along the token axis; zero-mass maps stay marked empty."""
    mass = p.sum(-1, keepdim=True)
    p = p / mass.clamp_min(1e-30)
    return {
        'entropy_bits': -(p * p.clamp_min(1e-30).log2()).sum(-1),
        'top1_mass': p.max(-1).values,
        'top5_mass': p.topk(min(5, p.shape[-1]), -1).values.sum(-1),
        'positive_fraction': (p > 0).float().mean(-1),
        'mass': mass.squeeze(-1),
    }


@torch.no_grad()
def concentration(head, hidden, mask, grids, cats, batch, device, selected):
    """Report raw probabilities separately from the positive contrast actually displayed."""
    collected = {'raw': {}, 'positive_contrast': {}}
    panels = {}
    for s in range(0, len(hidden), batch):
        h, m = hidden[s:s + batch].to(device).float(), mask[s:s + batch].to(device).float()
        att = head.attention(h, m)
        contrast = (att - att.mean(1, keepdim=True)).clamp_min(0)
        for name, p in [('raw', att), ('positive_contrast', contrast)]:
            values = distribution_stats(p)
            # Exclude cache padding from spatial support and entropy normalization.
            values['positive_fraction'] *= p.shape[-1] / m.sum(-1, keepdim=True)
            values['normalized_entropy'] = values['entropy_bits'] / m.sum(-1, keepdim=True).log2()
            for k, v in values.items():
                collected[name].setdefault(k, []).append(v.cpu())
        for row in selected:
            if s <= row < s + len(h):
                j = row - s
                t = grids[row][0] * grids[row][1]
                panels[str(row)] = {}
                for c in SHOW:
                    a = contrast[j, cats.index(c), :t].cpu().numpy()
                    scale = float(np.percentile(a, 99.5))
                    display = np.clip(a / (scale + 1e-12), 0, 1)
                    panels[str(row)][c] = {
                        'positive_mass': float(a.sum()), 'p99_5': scale,
                        'positive_tokens': int((a > 0).sum()),
                        'tokens_above_half_display_scale': int((display > .5).sum()),
                        'peak_col_row': [int(a.argmax() % grids[row][0]), int(a.argmax() // grids[row][0])],
                    }
    result = {'panels': panels}
    for name, values in collected.items():
        result[name] = {}
        for key, chunks in values.items():
            v = torch.cat(chunks)
            result[name][key] = {'mean': v.mean().item(), 'median': v.median().item(),
                'p10': v.quantile(.1).item(), 'p90': v.quantile(.9).item(),
                'per_category': dict(zip(cats, v.mean(0).tolist()))}
    return result


def synthetic_processor_check(cfg, size, grid):
    """Put an off-diagonal white cell through the actual processor and merge ordering."""
    proc = _image_processor(cfg['vlm'], cfg.get('max_image_pixels'))
    w, h = size
    gw, gh = grid
    col, row = gw * 3 // 4, gh // 3
    a = np.zeros((h, w, 3), dtype=np.uint8)
    a[round(row * h / gh):round((row + 1) * h / gh),
      round(col * w / gw):round((col + 1) * w / gw)] = 255
    base = prepare_vlm_inputs(proc, [Image.new('RGB', size)], device='cpu')
    bump = prepare_vlm_inputs(proc, [Image.fromarray(a)], device='cpu')
    delta = (bump['pixel_values'] - base['pixel_values']).float().abs().mean(-1)
    if 'image_position_ids' in bump:
        from types import SimpleNamespace
        from transformers.models.gemma4.modeling_gemma4 import Gemma4VisionPooler
        pool = Gemma4VisionPooler(SimpleNamespace(hidden_size=1))
        pooled, live = pool._avg_pool_by_positions(delta.unsqueeze(-1),
            bump['image_position_ids'], delta.shape[-1] // proc.image_processor.pooling_kernel_size**2)
        energy = pooled[live].squeeze(-1)
    else:
        energy = delta.reshape(-1, proc.image_processor.merge_size**2).mean(-1)
    peak = int(energy.argmax())
    assert peak == row * gw + col, (cfg['vlm'], peak, row * gw + col)
    overlay = upsample_contrast(energy.reshape(gh, gw).numpy(), size)
    ys, xs = np.where(overlay == overlay.max())
    expected = np.array([(col + .5) * w / gw, (row + .5) * h / gh])
    # p99.5 clips the peak and sometimes its antialiasing spill into a plateau. Its
    # centroid need not equal the injected center; the center must remain on that plateau.
    distance = np.hypot(xs + .5 - expected[0], ys + .5 - expected[1])
    nearest = int(distance.argmin())
    observed = np.array([xs[nearest] + .5, ys[nearest] + .5])
    assert distance[nearest] < 2, (cfg['vlm'], size, grid, expected, observed)
    return {'size': list(size), 'grid': list(grid), 'injected_col_row': [col, row],
            'observed_col_row': [peak % gw, peak // gw],
            'expected_overlay_xy': expected.tolist(), 'nearest_overlay_max_xy': observed.tolist(),
            'nearest_max_distance_pixels': float(distance[nearest]),
            'overlay_max_bounds_xy': [float(xs.min()+.5), float(ys.min()+.5),
                                      float(xs.max()+.5), float(ys.max()+.5)],
            'passed': True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config', type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text())
    device = cfg['device']
    torch.set_num_threads(cfg.get('cpu_threads', 4))
    torch.backends.cuda.matmul.allow_tf32 = False
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    if 'legacy_cache' in cfg:
        source = cfg['legacy_cache']
        assert file_digest(Path(source['path'])) == source['sha256']
        legacy = torch.load(source['path'], mmap=True, weights_only=True, map_location='cpu')
        # Historical cache includes labels; select input tensors, never feed labels to a reader.
        d = {k: legacy[k] for k in ('hidden', 'mask')}
        ids, paths, _ = cub_split('test', root=Path(cfg['database_root']))
        assert len(ids) == len(d['hidden'])
    else:
        summary = json.loads(Path(cfg['feature_summary']).read_text())
        assert summary['config']['vlm'] == cfg['vlm']
        assert summary['config'].get('max_image_pixels') == cfg.get('max_image_pixels')
        d, ids, paths = load_feature_rows(cfg)
    print(f"loaded {len(ids)} {cfg['vlm']} {tuple(d['hidden'].shape)}", flush=True)
    db = load_bird_db(Path(cfg['database_root']))
    grids, parts, diags = image_geometry(ids, paths, device, vlm=cfg['vlm'],
        root=cfg['database_root'], max_image_pixels=cfg.get('max_image_pixels'))
    assert all(int(d['mask'][i].sum()) == gw * gh for i, (gw, gh) in enumerate(grids))
    assert all(torch.equal(d['mask'][i].bool(), torch.arange(d['mask'].shape[1]) < gw * gh)
               for i, (gw, gh) in enumerate(grids))
    rows = [ids.index(i) for i in cfg['image_ids']]
    synthetic = [synthetic_processor_check(cfg, Image.open(paths[i]).size, grids[i]) for i in rows]
    geometry = {'n_images': len(ids), 'cache_shape': list(d['hidden'].shape),
        'grid_counts': {f'{w}x{h}': n for (w,h), n in sorted(Counter(grids).items())},
        'token_count_min': min(w*h for w,h in grids), 'token_count_max': max(w*h for w,h in grids),
        'token_count_mean': float(d['mask'].float().sum(-1).mean()),
        'all_grid_counts_and_contiguous_masks_match': True, 'synthetic_processor_checks': synthetic,
        'categories': db.categories, 'images': []}
    locs = load_part_locs(Path(cfg['database_root']))
    for i in rows:
        geometry['images'].append({'row': i, 'id': ids[i], 'path': str(paths[i]),
            'size': list(Image.open(paths[i]).size), 'grid': list(grids[i]),
            'parts': {c: locs[ids[i]][visible_part(locs[ids[i]], c)].tolist() for c in SHOW}})
    result = {'config': cfg, 'geometry': geometry, 'arms': {}}
    heads = {}
    _, _, labels = cub_split('test', root=Path(cfg['database_root']))
    for arm in cfg['arms']:
        rule = arm.get('rule', cfg['rule'])
        tool = BirdIdentifier(db, rule=rule).to(device)
        head = build_reader(cfg['table1_checkpoint'], arm.get('checkpoint'), tool.value_mask,
            hidden_width=d['hidden'].shape[-1], device=device, expected_rule=rule)
        stats = concentration(head, d['hidden'], d['mask'], grids, db.categories,
                              cfg['batch'], device, rows)
        metrics = {}
        for name, options in [('corrected', {}), ('cross_image', {'shift_parts': True})]:
            metrics[name] = grounding(head, d['hidden'], d['mask'], grids, parts, diags, db.categories,
                sigma=cfg['sigma'], n_perm=cfg['n_perm'] if name == 'corrected' else 8,
                batch=cfg['batch'], device=device, **options)
        metrics['species_accuracy'] = species_accuracy(head, tool, d['hidden'], d['mask'], labels,
            commit=arm.get('commit', False), batch=cfg['batch'], device=device)
        result['arms'][arm['name']] = {'checkpoint': arm.get('checkpoint'), 'rule': rule,
            'concentration': stats, 'metrics': metrics}
        print(arm['name'], 'part', metrics['corrected']['accuracy'],
              'entropy', {k:stats[k]['entropy_bits']['mean'] for k in ['raw','positive_contrast']}, flush=True)
        (out/'diagnostics.json').write_text(json.dumps(result, indent=2))
        if arm['name'] in ('untrained', cfg.get('display_arm', 'exact')):
            heads['untrained' if arm['name'] == 'untrained' else 'exact'] = head
    render_maps(cfg, d, ids, paths, heads, db.categories)
    # Save only the selected input-derived maps, useful for reproduction without loading a VLM.
    selected = {}
    for i in rows:
        for name, head in heads.items():
            with torch.no_grad():
                att = head.attention(d['hidden'][i:i+1].to(device).float(),
                                     d['mask'][i:i+1].to(device).float())[0, :, :grids[i][0]*grids[i][1]]
            selected[f'{ids[i]}_{name}'] = att.cpu().numpy()
    np.savez_compressed(out/'selected_attention.npz', **selected)


if __name__ == '__main__':
    main()

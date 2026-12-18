"""Cache fresh, label-free CUB image states from a pinned multimodal backbone.

Usage: uv run python scripts/data/cub/cache_features.py configs/<dataset>/<config>.json
The same public image-to-token path is used for caching and full image inference.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from embedded_programs.evaluation.paper_study.base_identity import verify
from embedded_programs.cub.readout import CubImageBackend
from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs
from embedded_programs.evaluation.paper_study.engine import dump, synchronize
from embedded_programs.evaluation.inference import InferenceTimer
from embedded_programs.cub.reader import READ_PROMPT, load_vlm


def export_features(backend, rows, *, batch_size, out, split):
    """Export actual backbone-width features in manifest order, without answer keys."""
    began = time.monotonic()
    hidden, mask, counts, phases = None, None, {}, {}
    for offset in range(0, len(rows), batch_size):
        chunk = rows[offset:offset + batch_size]
        timer = InferenceTimer(backend.device, True)
        h, m, _, measured = backend.features(chunk, timer)
        if hidden is None:
            hidden = torch.empty((len(rows), *h.shape[1:]), dtype=torch.float16)
            mask = torch.empty((len(rows), *m.shape[1:]), dtype=torch.bool)
        hidden[offset:offset + len(chunk)] = h.to(dtype=torch.float16, device='cpu')
        mask[offset:offset + len(chunk)] = m.to(dtype=torch.bool, device='cpu')
        for key, value in measured.items():
            counts[key] = counts.get(key, 0) + value
        for key, value in timer.phases.items():
            phases[key] = phases.get(key, 0.) + value
        if offset // batch_size % 25 == 0:
            progress = {'split': split, 'completed': offset + len(chunk), 'total': len(rows),
                        'seconds': time.monotonic() - began, 'counts': counts}
            dump(out / 'progress.json', progress)
            print(json.dumps(progress), flush=True)
    path = out / f'{split}.features.pt'
    torch.save({'hidden': hidden, 'mask': mask,
                'image_ids': torch.tensor([r['input']['image_id'] for r in rows])}, path)
    return {'path': str(path.resolve()), 'sha256': file_digest(path), 'n': len(rows),
            'shape': list(hidden.shape), 'counts': counts, 'phases': phases,
            'wall_seconds': time.monotonic() - began}


def run(cfg):
    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'run.json').exists():
        raise ValueError('feature run already exists; preserve its provenance')
    began = time.monotonic()
    torch.set_num_threads(cfg['cpu_threads'])
    torch.backends.cuda.matmul.allow_tf32 = False
    manifest = json.loads(Path(cfg['manifest']).read_text())
    pools = {s: load_inputs(manifest, s) for s in cfg['splits']}
    state = {'config': cfg, 'status': 'loading', 'manifest_sha256': file_digest(cfg['manifest']),
             'base_identity': verify(cfg['base_identity'], cfg['vlm']),
             'source_sha256': {str(p): file_digest(p) for p in [Path(__file__),
                 Path('embedded_programs/cub/reader.py'),
                 Path('embedded_programs/cub/readout.py')]},
             'prompt': READ_PROMPT, 'supervision': 'none; image feature extraction only',
             'features': {}, 'image_sha256': {}}
    for rows in pools.values():
        for row in rows:
            p = row['input']['image_path']
            state['image_sha256'][p] = file_digest(p)
    dump(out / 'run.json', state)
    start = time.monotonic()
    model, proc = load_vlm(cfg['vlm'], device=cfg['device'])
    synchronize(cfg['device'])
    state['model_loading_seconds'] = time.monotonic() - start
    state['base_identity_after_load'] = verify(cfg['base_identity'], cfg['vlm'])
    backend = CubImageBackend(model, proc, None, device=cfg['device'],
                              read_layer=cfg['read_layer'], n_img=cfg['n_img'],
                              max_image_pixels=cfg.get('max_image_pixels'))
    for split, rows in pools.items():
        state['features'][split] = export_features(backend, rows, batch_size=cfg['batch_size'],
                                                  out=out, split=split)
        state['status'] = 'extracting'
        dump(out / 'run.json', state)
    for path, expected in state['image_sha256'].items():
        if file_digest(path) != expected:
            raise ValueError(f'image changed during feature extraction: {path}')
    state.update(status='complete', wall_seconds=time.monotonic() - began)
    dump(out / 'summary.json', state)
    dump(out / 'run.json', state)
    return state


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config', type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    began = time.monotonic()
    try:
        run(cfg)
    except BaseException as error:
        dump(Path(cfg['output_dir']) / 'failure.json', {'config': cfg, 'error': str(error),
             'type': type(error).__name__, 'wall_seconds': time.monotonic() - began})
        raise

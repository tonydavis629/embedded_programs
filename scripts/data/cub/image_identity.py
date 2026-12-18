"""Freeze every raw image in the declared CUB development/test evaluation pools."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs, read_jsonl
from embedded_programs.evaluation.paper_study.engine import dump


def prepare(cfg):
    began = time.monotonic()
    out = Path(cfg['output_dir'])
    if (out / 'summary.json').exists():
        raise ValueError('raw-image identity already frozen')
    manifest = json.loads(Path(cfg['manifest']).read_text())
    pools = {split: load_inputs(manifest, split) for split in cfg['splits']}
    rows = [r for pool in pools.values() for r in pool]
    reference = Path(cfg['reference_predictions'])
    predictions = read_jsonl(reference)
    if any(set(p) & {'answer', 'gold', 'correct'} for p in predictions):
        raise ValueError('replay reference must contain predictions only')
    if {(p['id'], p['readout']) for p in predictions} != {
            (r['id'], mode) for r in pools['test'] for mode in ('soft', 'commit')}:
        raise ValueError('prediction reference does not cover the full test image pool')
    identity = {'config': cfg, 'ids_by_split': {split: [r['id'] for r in pool] for split, pool in pools.items()},
        'image_sha256': {r['input']['image_path']: file_digest(r['input']['image_path']) for r in rows},
        'source_inputs': {split: manifest['splits'][split]['inputs'] for split in pools},
        'manifest_sha256': file_digest(cfg['manifest']),
        'reference_predictions': {'path': str(reference.resolve()), 'sha256': file_digest(reference)},
        'selection': 'All declared development and test images in frozen order; no outcome-based selection or class-label access.',
        'preparation_source_sha256': file_digest(__file__)}
    dump(out / 'identity.json', identity)
    result = {'config': cfg, 'status': 'complete', 'n': len(rows),
        'n_by_split': {split: len(pool) for split, pool in pools.items()},
        'image_identity': {'path': str((out / 'identity.json').resolve()), 'sha256': file_digest(out / 'identity.json')},
        'reference_predictions': identity['reference_predictions'], 'wall_seconds': time.monotonic() - began}
    dump(out / 'summary.json', result)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    print(json.dumps(prepare(cfg), indent=2))

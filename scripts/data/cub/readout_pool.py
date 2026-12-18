"""Separate CUB calibration features from labels and preserve the original development split."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from embedded_programs.evaluation.paper_study.data import digest, file_digest, write_jsonl, write_task
from embedded_programs.evaluation.paper_study.engine import dump
from embedded_programs.evaluation.paper_study.supervision import adjudicate_legacy_pair
from embedded_programs.cub.grounding import cub_split


def prepare(cfg):
    out = Path(cfg['output_dir'])
    if (out / 'cub/manifest.json').exists():
        raise ValueError('CUB calibration pool is already frozen')
    out.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    checkpoint = torch.load(cfg['checkpoint'], map_location='cpu', weights_only=False)
    args = checkpoint['args']
    archive = json.loads(Path(cfg['archive']).read_text())[cfg['archive_key']]
    if args != archive['args']:
        raise ValueError('checkpoint configuration differs from the archived readout')
    pools, features, orderings, cache_meta = {}, {}, {}, {}
    for split in ('train', 'test'):
        source = torch.load(cfg[f'{split}_cache'], map_location='cpu', mmap=True, weights_only=False)
        ids, paths, labels = cub_split(split, Path(cfg['database_root']))
        if len(ids) != len(source['hidden']) or not torch.equal(labels, source['label']):
            raise ValueError('cache rows differ from the original CUB split order/labels')
        if source['meta']['read_layer'] != args['read_layer']:
            raise ValueError('cache read layer differs from the frozen reader')
        orderings[split], cache_meta[split] = ids, source['meta']
        if split == 'train':
            perm = torch.randperm(len(ids), generator=torch.Generator().manual_seed(args['seed']))
            indices = perm[:int(len(ids) * args['val_frac'])].tolist()
            target = 'validation'
        else:
            if len(archive['rows']) != len(ids) or any(r['gold'] != int(y) for r, y in zip(archive['rows'], labels)):
                raise ValueError('archived CUB outcomes differ from the declared test pool')
            indices = sorted(range(len(ids)), key=lambda i: digest(ids[i]))[:cfg['n_replay']]
            target = 'test_replay'
            pools['test'] = [{'id': str(i), 'input': {'image_id': image, 'image_path': str(paths[i])},
                'metadata': {'group': f'cub_image:{image}'}, 'answer': int(labels[i]), 'arguments': {}}
                for i, image in enumerate(ids)]
        pools[target] = [{'id': f'cub:validation:{ids[i]}' if split == 'train' else str(i),
            'input': {'image_id': ids[i], 'image_path': str(paths[i])}, 'metadata': {'group': f'cub_image:{ids[i]}'},
            'answer': int(labels[i]), 'arguments': {}} for i in indices]
        path = out / f'{target}.features.pt'
        torch.save({'hidden': source['hidden'][indices], 'mask': source['mask'][indices],
                    'image_ids': torch.tensor([ids[i] for i in indices])}, path)
        features[target] = {'path': str(path.resolve()), 'sha256': file_digest(path), 'bytes': path.stat().st_size}
    if set(orderings['train']) & set(orderings['test']):
        raise ValueError('CUB official train/test images overlap')
    validation_ids = {r['input']['image_id'] for r in pools['validation']}
    trained = [i for i in orderings['train'] if i not in validation_ids]
    groups = [r['metadata']['group'] for r in pools['test']]
    scored = adjudicate_legacy_pair(archive['rows'], groups)
    sources = [cfg[k] for k in ('checkpoint', 'archive', 'train_cache', 'test_cache')]
    sources += cfg.get('ordering_files', []) + cfg['symbolic_files']
    provenance = {'config': cfg, 'checkpoint_args': args, 'features': features, 'historical_cache_metadata': cache_meta,
        'source_sha256': {p: file_digest(p) for p in sources},
        'symbolic_spec_sha256': {p: file_digest(p) for p in cfg['symbolic_files']},
        'n_training_images': len(trained), 'training_image_ids_sha256': digest(trained),
        'validation_image_ids': sorted(validation_ids), 'train_test_image_overlap': 0,
        'ordered_test_image_ids_sha256': digest(orderings['test']),
        'archived_test_scored': write_jsonl(out / 'test.archived.scored.jsonl', scored),
        'split_rule': 'original seeded torch permutation of all train images; first val_frac is development',
        'feature_scope': 'copied historical cached image features, not fresh VLM extraction; no labels in feature files',
        'ordering_evidence': 'canonical cache-builder order and exact class-label alignment; no historical per-image feature hashes',
        'supervision': 'answer-trained fixed reader; no attribute/program supervision',
        'wall_seconds': time.monotonic() - began,
        'preparation_source_sha256': file_digest(Path(__file__))}
    manifest = write_task(out, 'cub', pools, provenance)
    dump(out / 'audit.json', provenance)
    print(json.dumps({'manifest': str(out / 'cub/manifest.json'), 'n_validation': len(pools['validation']),
                      'n_test': len(pools['test']), 'n_replay': len(pools['test_replay'])}), flush=True)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    prepare(json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())})

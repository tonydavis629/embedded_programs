"""Preserve CUB's original reader split while separating public images and labels."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from embedded_programs.evaluation.paper_study.data import digest, file_digest, load_inputs, write_task
from embedded_programs.cub.grounding import cub_split


def prepare(cfg):
    out = Path(cfg['output_dir'])
    if (out / 'cub/manifest.json').exists():
        raise ValueError('training pool already frozen')
    original = json.loads(Path(cfg['original_manifest']).read_text())
    validation = {r['input']['image_id'] for r in load_inputs(original, 'validation')}
    pools = {'train': [], 'validation': [], 'test': []}
    for source in ('train', 'test'):
        ids, paths, labels = cub_split(source, Path(cfg['database_root']))
        for i, (image, path, label) in enumerate(zip(ids, paths, labels, strict=True)):
            split = 'test' if source == 'test' else 'validation' if image in validation else 'train'
            key = str(i) if split == 'test' else f'cub:{split}:{image}'
            pools[split].append({'id': key, 'input': {'image_id': image, 'image_path': str(path)},
                'metadata': {'group': f'cub_image:{image}'}, 'answer': int(label), 'arguments': {}})
    for split in ('validation', 'test'):
        old = {r['id']: r['input'] for r in load_inputs(original, split)}
        if old != {r['id']: r['input'] for r in pools[split]}:
            raise ValueError(f'{split} images differ from the original split')
    training_ids = [r['input']['image_id'] for r in pools['train']]
    if digest(training_ids) != original['provenance']['training_image_ids_sha256']:
        raise ValueError('training image membership/order differs from the original reader')
    return write_task(out, 'cub', pools, {'config': cfg,
        'original_manifest_sha256': file_digest(cfg['original_manifest']),
        'source_sha256': file_digest(__file__), 'training_image_ids_sha256': digest(training_ids),
        'supervision': 'answer-only SPACE; training argument targets are not prepared yet',
        'split_rule': 'same 5395/599/5794 image membership as the original seed-0 reader',
        'program_supervision': 'none', 'test_scope': 'official same-species test; not an established OOD split'})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config', type=Path)
    args = ap.parse_args()
    cfg = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    result = prepare(cfg)
    print(json.dumps({s: v['n'] for s, v in result['splits'].items()}))

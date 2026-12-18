"""Freeze Super-CLEVR SFT arguments after the independent public grammar is frozen."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump
from embedded_programs.superclevr.data.arguments import part_targets, tool_target
from embedded_programs.superclevr.data.grammar import load_public_inventory
from embedded_programs.superclevr.program.programs import parse


def prepare(cfg):
    out = Path(cfg['output_dir'])
    if (out / 'manifest.json').exists():
        raise ValueError('argument targets are already frozen')
    started = time.monotonic()
    inventory = load_public_inventory(cfg['public_grammar'])
    manifest = json.loads(Path(cfg['manifest']).read_text())
    rows = load_inputs(manifest, 'train')
    entry = manifest['splits']['train']['arguments']
    if file_digest(entry['path']) != entry['sha256']:
        raise ValueError('training program labels changed')
    arguments = {r['id']: r for r in read_jsonl(entry['path'])}
    scenes = {r['image_index']: r for r in read_jsonl(cfg['training_scenes'])}
    # Open only the train listing source. No evaluation scenes/programs are available here.
    audit = json.loads(Path(cfg['input_audit']).read_text())
    listing_source = audit['splits']['train']['listings']
    if file_digest(listing_source['path']) != listing_source['sha256']:
        raise ValueError('public training listings changed')
    listings = {int(k): v for k, v in json.loads(Path(listing_source['path']).read_text()).items()}
    images, counts, matching = {}, Counter(), []
    for image in sorted({r['input']['image_index'] for r in rows}):
        parts, matches, stats = part_targets(listings[image], scenes[image], min_iou=cfg['min_iou'])
        images[image] = parts
        counts.update(stats)
        matching.append({'image_index': image, 'listing_to_reference': matches, **stats})
    targets, missing_skeletons = [], Counter()
    for row in rows:
        source = arguments[row['id']]
        try:
            inventory.encode(parse(source['program']))
        except KeyError as exc:
            missing_skeletons[str(exc)] += 1
            continue
        targets.append({'id': row['id'], 'tool_target': tool_target(source['program'], images[row['input']['image_index']]),
                        'source': 'training reference program and geometrically matched part labels'})
    if missing_skeletons:
        raise ValueError(f'training target outside frozen public grammar; do not revise using labels: {missing_skeletons}')
    manifest['splits']['train']['arguments'] = write_jsonl(out / 'train.arguments.jsonl', targets)
    manifest['splits']['train']['argument_targets_available'] = len(targets)
    provenance = {'config': cfg, 'training_questions': len(rows), 'training_images': len(images),
        'covered_training_programs': len(targets), 'uncovered_training_programs': 0,
        'public_grammar_frozen_before_label_audit': True, 'evaluation_reference_arguments_accessed': False,
        'matching': dict(counts), 'matching_rows': write_jsonl(out / 'train.matching.jsonl', matching),
        'inputs_and_answers_unchanged': True, 'reference_answers_accessed': False,
        'matching_policy': 'one-to-one maximum IoU, exact predicted fine shape, IoU >= declared threshold',
        'unmatched_policy': 'keep every question; omit unmatched part labels, tool defaults to inherited body',
        'scope_limit': 'program/part-supervised diagnostic with weak inherited defaults for unmatched objects',
        'sources': {p: file_digest(p) for p in (cfg['manifest'], cfg['training_scenes'], entry['path'],
            cfg['public_grammar'], cfg['input_audit'], listing_source['path'], str(Path(__file__).resolve()),
            'embedded_programs/superclevr/data/arguments.py')}}
    manifest['provenance']['argument_target_preparation'] = provenance
    dump(out / 'manifest.json', manifest)
    dump(out / 'audit.json', provenance)
    result = provenance | {'status': 'complete', 'wall_seconds': time.monotonic() - started,
        'manifest': {'path': str(out / 'manifest.json'), 'sha256': file_digest(out / 'manifest.json')},
        'timing_scope': 'CPU argument preparation; no model inference or parameter updates'}
    dump(out / 'summary.json', result)
    print(json.dumps({k: provenance[k] for k in ('training_questions', 'training_images', 'covered_training_programs', 'matching')}, indent=2))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    began = time.monotonic()
    try:
        prepare(cfg)
    except BaseException as error:
        dump(Path(cfg['output_dir']) / 'failure.json', {'config': cfg, 'error': str(error),
            'type': type(error).__name__, 'wall_seconds': time.monotonic() - began})
        raise

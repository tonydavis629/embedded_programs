"""Rebuild every required public scene cache and record actual standalone construction costs."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from embedded_programs.evaluation.paper_study.base_identity import model_files
from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump, source_hashes
from embedded_programs.superclevr.data.dataset import IMAGE_DIR
from embedded_programs.superclevr.reader.crop_features import CropCache
from embedded_programs.superclevr.reader.listing_belief import listing_boxes
from embedded_programs.superclevr.reader.preprocessing import FrozenScenePreprocessor


def rebuild(cfg):
    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'construction.json').exists():
        raise ValueError('construction already recorded; inspect its status and costs before any retry')
    started = time.monotonic()
    torch.set_num_threads(cfg['cpu_threads'])
    profile = json.loads(Path(cfg['profile_result']).read_text())
    if profile['status'] != 'complete' or any(profile['selected'][k] is None for k in ('listings', 'features')):
        raise ValueError('a completed listing/feature profile is required')
    settings = profile['config']
    manifest = json.loads(Path(cfg['manifest']).read_text())
    split_tags = {'train': 'train', 'validation': 'val', 'test_small': 'test', 'test_big': 'test'}
    images, split_images = {}, {}
    for split, tag in split_tags.items():
        split_images[split] = {r['input']['image_index'] for r in load_inputs(manifest, split)}
        images.setdefault(tag, set()).update(split_images[split])
    images = {tag: sorted(ids) for tag, ids in images.items()}
    state = {'config': cfg, 'profile_sha256': file_digest(cfg['profile_result']), 'profile_settings': settings,
        'status': 'fingerprinting_inputs', 'supervision': {'answers': False, 'program': 'none', 'inherited': []},
        'reference_annotations_accessed': False, 'training_updates': 0,
        'stage_images': {tag: len(ids) for tag, ids in images.items()}, 'stages': {}, 'oom_attempts': [],
        'source_hashes': source_hashes('superclevr') | {str(Path(__file__).resolve()): file_digest(Path(__file__))}}
    dump(out / 'construction.json', state)
    image_sources = []
    for image in sorted(set().union(*map(set, images.values()))):
        path = IMAGE_DIR / f'superCLEVR_new_{image:06d}.png'
        image_sources.append({'image_index': image, 'path': str(path), 'sha256': file_digest(path)})
    state['source_images'] = write_jsonl(out / 'source_images.jsonl', image_sources)
    state['base_model_sha256'] = {str(p): file_digest(p) for p in model_files(settings['model_path'])}
    if profile.get('base_model_sha256') and state['base_model_sha256'] != profile['base_model_sha256']:
        raise ValueError('base model changed after the frozen preprocessing profile')
    state['input_fingerprinting_seconds'] = time.monotonic() - started

    def sync():
        if torch.device(cfg['device']).type == 'cuda':
            torch.cuda.synchronize(cfg['device'])

    began = time.monotonic()
    pipeline = FrozenScenePreprocessor(model_path=settings['model_path'], device=cfg['device'],
        scale=settings['image_scale'], max_new=settings['max_new'])
    sync()
    state['initialization_seconds'] = time.monotonic() - began
    for tag, ids in images.items():
        outputs = {}
        state['stages'][tag] = {}
        for phase in ('listings', 'features'):
            batch = profile['selected'][phase]['batch']
            began, offset, truncated = time.monotonic(), 0, 0
            cache = CropCache(scale=settings['image_scale'], margin_tokens=settings['margin_tokens'])
            while offset < len(ids):
                chunk = ids[offset:offset + batch]
                operation = time.monotonic()
                state.update(status='constructing', active_stage=tag, active_phase=phase, completed_images=offset,
                             operation_started_at=time.time(), current_batch=batch)
                dump(out / 'construction.json', state)
                try:
                    if phase == 'listings':
                        listed, stats = pipeline.listings(chunk)
                        outputs.update({str(i): row for i, row in zip(chunk, listed)})
                        truncated += sum(stats['truncated'])
                    else:
                        cache.extend(chunk, pipeline.features(chunk),
                            [listing_boxes(outputs[str(image)], settings['n_slots']) for image in chunk])
                    sync()
                except torch.OutOfMemoryError:
                    state['oom_attempts'].append({'tag': tag, 'phase': phase, 'image_ids': chunk,
                        'batch': batch, 'seconds': time.monotonic() - operation})
                    if batch == 1:
                        raise
                    batch = max(1, batch // 2)
                    torch.cuda.empty_cache()
                    continue
                offset += len(chunk)
                state.update(completed_images=offset, operation_started_at=None)
                dump(out / 'construction.json', state)
                print(json.dumps({'stage': tag, 'phase': phase, 'images': offset, 'total': len(ids),
                                  'seconds': time.monotonic() - began, 'batch': batch}), flush=True)
            if phase == 'listings':
                path = out / f'listings_{tag}.json'
                path.write_text(json.dumps(outputs))
            else:
                path = out / f'object_tokens_{tag}.pt'
                torch.save(cache.payload(), path)
            entry = {'path': str(path), 'sha256': file_digest(path), 'bytes': path.stat().st_size}
            state['stages'][tag][phase] = {'file': entry, 'seconds': time.monotonic() - began,
                'images': len(ids), 'final_batch': batch, 'truncated_images': truncated if phase == 'listings' else None}
            dump(out / 'construction.json', state)
    common = state['input_fingerprinting_seconds'] + state['initialization_seconds']
    listings_cost = sum(stage['listings']['seconds'] for stage in state['stages'].values())
    features_cost = sum(stage['features']['seconds'] for stage in state['stages'].values())
    # The approved cap charges every required cache, including those used for evaluation.
    # Keep train/evaluation breakdowns too; downstream reports must not double-count them.
    state['standalone_upstream_seconds'] = {'SPACE': common + listings_cost + features_cost,
                                          'GRPO': common + listings_cost, 'SFT': common + listings_cost}
    train = state['stages']['train']
    state['training_inputs_only_seconds'] = {'SPACE': common + train['listings']['seconds'] + train['features']['seconds'],
        'GRPO': common + train['listings']['seconds'], 'SFT': common + train['listings']['seconds']}
    audit = {'config': cfg, 'reference_annotations_accessed': False, 'construction_record': str(out / 'construction.json'),
        'cache_cost_status': 'actual frozen construction measured; see per-stage breakdown and standalone charge', 'splits': {}}
    for split, tag in split_tags.items():
        stage = state['stages'][tag]
        audit['splits'][split] = {'images': len(split_images[split]), 'questions': manifest['splits'][split]['n'],
            'inputs_sha256': manifest['splits'][split]['inputs']['sha256'],
            'listings': stage['listings']['file'], 'features': stage['features']['file']}
    dump(out / 'input_audit.json', audit)
    state.update(status='complete', wall_seconds=time.monotonic() - started,
        input_audit={'path': str(out / 'input_audit.json'), 'sha256': file_digest(out / 'input_audit.json')},
        argument_target_status='Regenerate SFT part matching against these new listings before final training.',
        accounting_note='One physical build is shared in the study; charge each standalone method its full required preprocessing. Evaluation cache costs are already included in that charge.')
    dump(out / 'construction.json', state)
    dump(out / 'summary.json', state)
    return state


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    began = time.monotonic()
    try:
        rebuild(cfg)
    except BaseException as error:
        dump(Path(cfg['output_dir']) / 'failure.json', {'config': cfg, 'error': str(error),
            'type': type(error).__name__, 'wall_seconds': time.monotonic() - began})
        raise

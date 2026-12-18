"""Merge the digest shards of one checkpoint evaluation into an ordinary evaluation summary.

Each shard is a complete run of `paper_checkpoint_evaluation.py` with `"shard": [i, n]`: the same
checkpoint, the same development pass and calibrators, and a disjoint part of every test pool.
The merged summary has the layout of an unsharded evaluation, so every reader takes it unchanged.
"""
import json
from pathlib import Path

from embedded_programs.evaluation.paper_study.base_identity import require_same_content
from embedded_programs.evaluation.confidence_calibration import apply_calibrator
from embedded_programs.evaluation.paper_study.data import digest, file_digest, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump, summarize

FILES = {'predictions': 'predictions', 'raw_scored': 'scored', 'calibrated_scored': 'calibrated.scored'}


def evaluation_protocol(summary):
    """Compare applied inference settings, excluding dispatch/retry provenance."""
    metadata = ('shard', 'output_dir', 'device', 'config_path', 'base_identity',
                'retry_note', 'dispatch_note', 'previous_evaluation_config', 'preserved_failed_attempt', 'source_config')
    config = {k: v for k, v in summary['config'].items() if k not in metadata}
    training = summary['training_config']
    if 'evaluation_batching' in summary:
        batching = summary['evaluation_batching']
    elif training.get('native_tool') and 'native_tool' not in config:
        # Before batching was recorded, inherited-native evaluation ignored these
        # overrides. Its actual grouping was the saved training configuration.
        batching = training
    else:
        batching = training | config
    for key in ('eval_batch', 'inference_gen_batch'):
        config.pop(key, None)
        if key in batching:
            config[key] = batching[key]
    return config


def recalibrate(rows, calibrators):
    """Apply frozen calibrators to merged raw rows, keeping the merged row order."""
    out = [c for mode, fitted in calibrators.items()
           for c in apply_calibrator([r for r in rows if r['readout'] == mode], fitted)]
    if len(out) != len(rows):
        raise ValueError('a readout has no calibrator')
    return sorted(out, key=lambda r: (digest(r['id']), r['readout']))


def shard_file(path, shard_dir):
    """A shard restored from another host may record that host's storage root for its files. Read the
    same relative file from the restored shard folder; the recorded sha256 is still checked."""
    path, name = Path(path), Path(shard_dir).name
    if path.exists() or name not in path.parts:
        return path
    return Path(shard_dir, *path.parts[path.parts.index(name) + 1:])


def single_calibrator(cfg, shards):
    """The declared rule for shards whose development passes do not replay bit for bit (B200): every shard keeps its
    own fitted calibrator in the record, and the merge applies the named shard's calibrator to every shard's raw rows."""
    declared = [r for r in (cfg.get('single_calibrator'), shards[0]['config'].get('single_calibrator')) if r is not None]
    if not declared:
        return None, None
    rule = declared[0]
    if any(r != rule for r in declared):
        raise ValueError('merge and shard configs declare different single_calibrator rules')
    if not (isinstance(rule, dict) and isinstance(rule.get('reason'), str) and rule['reason'].strip()):
        raise ValueError('single_calibrator must give the shard and the reason')
    picks = [k for k, s in enumerate(shards) if s['config']['shard'][0] == rule.get('shard')]
    if len(picks) != 1:
        raise ValueError('single_calibrator must name exactly one merged shard')
    return rule, picks[0]


def merge_shards(cfg):
    shards = [json.loads((Path(d) / 'summary.json').read_text()) for d in cfg['merge_shards']]
    if any(s['status'] != 'complete' for s in shards):
        raise ValueError('every shard must be a complete evaluation')
    # Shards may have different counts ([0, 2] with [1, 4] and [3, 4]): together their residue
    # classes must cover every residue of the largest count exactly once.
    count = max(s['config']['shard'][1] for s in shards)
    residues = [r for s in shards for index, n in [s['config']['shard']]
                for r in range(index, count, n) if count % n == 0]
    if sorted(residues) != list(range(count)):
        raise ValueError('shards must cover every digest residue exactly once')
    # Host receipts differ between machines: the base fingerprint file is compared by its hashed content instead.
    common = evaluation_protocol
    first = shards[0]
    identities = [s['config'].get('base_identity') for s in shards]
    if any((i is None) != (identities[0] is None) for i in identities):
        raise ValueError('shards differ in base identity')
    for identity in identities[1:] if identities[0] else []:
        require_same_content(identities[0], identity)
    if any(common(s) != common(first) or s['training_config'] != first['training_config'] for s in shards):
        raise ValueError('shards differ in evaluation or training config')
    rule, pick = single_calibrator(cfg, shards)
    out = Path(cfg['output_dir'])
    evaluations = []
    for position, entry in enumerate(first['evaluations']):
        parts = [s['evaluations'][position] for s in shards]
        same = ('checkpoint', 'weights_sha256', 'views') + (() if rule else ('calibrators',))
        if any(p[k] != entry[k] for p in parts for k in same) or any(set(p['splits']) != set(entry['splits']) for p in parts):
            raise ValueError('shards differ in checkpoint, weights, calibrators or splits')
        source = cfg['merge_shards'][pick if rule else 0]
        entry = parts[pick] if rule else entry
        directory = out / f"step_{entry['checkpoint']['step']:07d}"
        dev = write_jsonl(directory / 'validation.scored.jsonl',
                          read_jsonl(shard_file(entry['development_scored']['path'], source)))
        merged = dict(entry, development_scored=dev, splits={})
        if rule:
            merged.update(single_calibrator=rule, shard_calibrators=[p['calibrators'] for p in parts],
                          shard_development_replays=[p.get('development_replay') for p in parts],
                          calibrator_candidates=[{'shard': s['config']['shard'], 'calibrators': p['calibrators'],
                                                  'splits': {}} for s, p in zip(shards, parts)])
        for split in entry['splits']:
            result = {'split': split, 'supervision': entry['splits'][split]['supervision'],
                      'seconds': sum(p['splits'][split]['seconds'] for p in parts),
                      'shard_seconds': [p['splits'][split]['seconds'] for p in parts]}
            for key, name in FILES.items():
                if rule and key == 'calibrated_scored':
                    raw = rows
                    rows = recalibrate(raw, entry['calibrators'])
                    for candidate in merged['calibrator_candidates']:
                        candidate['splits'][split] = {mode: {m: v for m, v in metrics.items() if m in (
                            'acc', 'ece', 'brier', 'binary_log_loss')} for mode, metrics in
                            summarize(recalibrate(raw, candidate['calibrators'])).items()}
                    result[key] = write_jsonl(directory / f'{split}.{name}.jsonl', rows)
                    result['calibrated_metrics'] = summarize(rows)
                    continue
                rows = []
                for part, shard_dir in zip(parts, cfg['merge_shards']):
                    descriptor = part['splits'][split][key]
                    path = shard_file(descriptor['path'], shard_dir)
                    if file_digest(path) != descriptor['sha256']:
                        raise ValueError('shard output changed after its evaluation')
                    rows.extend(read_jsonl(path))
                if len({(r['id'], r['readout']) for r in rows}) != len(rows):
                    raise ValueError('a question appears in more than one shard')
                rows.sort(key=lambda r: (digest(r['id']), r['readout']))
                result[key] = write_jsonl(directory / f'{split}.{name}.jsonl', rows)
                if key != 'predictions':
                    result['metrics' if key == 'raw_scored' else 'calibrated_metrics'] = summarize(rows)
            merged['splits'][split] = result
        dump(directory / 'evaluation.json', merged)
        evaluations.append(merged)
    config = (common(first) | {'output_dir': str(out)} | ({'base_identity': identities[0]} if identities[0] else {})
              | ({'single_calibrator': rule} if rule else {}))
    state = dict(first, config=config, evaluations=evaluations, shard_base_identities=identities,
                 merged_shards=list(cfg['merge_shards']), wall_seconds=max(s['wall_seconds'] for s in shards),
                 shard_wall_seconds=[s['wall_seconds'] for s in shards])
    dump(out / 'summary.json', state)
    return state

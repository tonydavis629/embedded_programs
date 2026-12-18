"""Score the separate 512-question K=8 extension against exact SPACE laws."""
from __future__ import annotations

import argparse
import csv
import fcntl
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from embedded_programs.evaluation.paper_study.answer_marginal import distribution_brier
from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl
from embedded_programs.evaluation.stats import cluster_bootstrap_ci
from scripts.eval.calibration.brier_matrix import sampled_source
from scripts.eval.calibration.brier_sampling import dump


def interval(values, groups, cfg):
    return cluster_bootstrap_ci(values, [0.] * len(values), groups,
                                n_boot=cfg['bootstrap_replicates'], seed=cfg['seed'])


def verify_reused_calls(job, original_job, new_calls_path):
    """Verify all eight reused draws on every original question byte-for-byte as JSON."""
    old_output = Path(original_job['output_dir'])
    old_summary = old_output / 'summary.json'
    source = (original_job.get('cached_calls') or
              json.loads(old_summary.read_text())['calls']['path'])
    old = read_jsonl(source)
    new = read_jsonl(new_calls_path)
    if len(old) != 128 or len(new) != 512:
        raise ValueError(f"Unexpected reuse lengths: {job['key']}")
    for previous, current in zip(old, new[:128], strict=True):
        if previous['id'] != current['id'] or previous['calls'][:8] != current['calls'][:8]:
            raise ValueError(f"Frozen K=8 prefix changed: {job['key']} / {previous['id']}")
    return {'questions': 128, 'draws_per_question': 8, 'matched_calls': 1024,
            'source_calls': str(source), 'source_sha256': file_digest(source),
            'new_calls': str(new_calls_path), 'new_sha256': file_digest(new_calls_path)}


def run(config):
    cfg = json.loads(Path(config).read_text())
    output = Path(cfg['output_dir'])
    with (output / '.aggregation.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _run_locked(config, cfg, output)


def _run_locked(config, cfg, output):
    matrix = json.loads(Path(cfg['source_matrix_config']).read_text())
    original_jobs = {j['key']: j for j in matrix['jobs'] + matrix.get('cached_jobs', [])}
    records, paired, missing = [], [], []
    cache = {}
    for task in ('clutrr', 'superclevr'):
        ids = [r['id'] for r in read_jsonl(cfg['selection'][task]['inputs_512']['path'])]
        for family in ('qwen', 'gemma'):
            source = Path(matrix['output_dir']) / f'{task}_{family}_SPACE/full.scored.jsonl'
            if not source.exists():
                missing.append({'key': f'{task}_{family}_Soft', 'reason': 'exact full-law scored rows absent'})
                continue
            rows = read_jsonl(source)
            indexed = {r['id']: r for r in rows if r['readout'] == 'soft'}
            selected = [indexed[key] for key in ids]
            scores = {r['id']: {'group': r.get('group', r['id']), 'brier': distribution_brier(r)} for r in selected}
            cache[task, family] = scores
            values = [scores[key]['brier'] for key in ids]
            groups = [scores[key]['group'] for key in ids]
            records.append({'key': f'{task}_{family}_Soft', 'task': task, 'backbone': family,
                'arm': 'Soft', 'n': 512, 'samples_per_question': None, 'estimator': 'exact complete answer law',
                'brier': interval(values, groups, cfg), 'source': {'path': str(source), 'sha256': file_digest(source)}})
    for job in cfg['jobs']:
        record = sampled_source(job, cfg)
        if record is None:
            missing.append({'key': job['key'], 'reason': '512-question frozen K=8 calls incomplete',
                            'worker': str(Path(job['output_dir']) / 'worker.json')})
            continue
        records.append({key: record[key] for key in ('key', 'task', 'backbone', 'arm', 'n',
                       'samples_per_question', 'estimator', 'brier', 'provenance')})
        records[-1]['reused_prefix'] = verify_reused_calls(
            job, original_jobs[job['key']], record['provenance']['calls']['path'])
        exact = cache[job['task'], job['backbone']]
        sample = {r['id']: r for r in record['question_scores']}
        if sample.keys() != exact.keys():
            raise ValueError(f"Unpaired 512-question comparison: {job['key']}")
        ids = sorted(sample)
        if any(sample[k]['group'] != exact[k]['group'] for k in ids):
            raise ValueError(f"Group mismatch: {job['key']}")
        diffs = [exact[k]['brier'] - sample[k]['brier'] for k in ids]
        paired.append({'left': f"{job['task']}_{job['backbone']}_Soft", 'right': job['key'],
                       'n_questions': 512, 'samples_per_question': 8,
                       **interval(diffs, [exact[k]['group'] for k in ids], cfg)})
    report = {'config': str(config), 'config_sha256': file_digest(config),
              'source_matrix_config': cfg['source_matrix_config'], 'records': records,
              'paired_space_minus_text': paired, 'missing': missing}
    dump(output / 'k8_512_brier.json', report)
    with (output / 'k8_512_brier.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow(['key', 'task', 'backbone', 'arm', 'n', 'K', 'brier', 'low', 'high'])
        for r in records:
            b = r['brier']
            writer.writerow([r['key'], r['task'], r['backbone'], r['arm'], r['n'],
                             r['samples_per_question'], b['mean'], b['low'], b['high']])
    with (output / 'k8_512_pairs.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow(['left', 'right', 'n', 'K', 'difference', 'low', 'high'])
        for r in paired:
            writer.writerow([r['left'], r['right'], r['n_questions'], r['samples_per_question'],
                             r['mean'], r['low'], r['high']])
    print(json.dumps({'scored_cells': len(records), 'paired': len(paired), 'missing': len(missing)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    run(args.config)

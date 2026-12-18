"""Export Table 1 SPACE accuracies as mean +/- sample std over three frozen seeds.

This is an appendix artifact, never a replacement for Table 1. It reuses the
paper's audited frozen-output readers and never opens reference answer files.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.evaluation.paper_study.engine import dump, summarize
from embedded_programs.evaluation.matched_records import verified_outputs
from scripts.results.iso_data_results import load_records, verified_json


def audit_recipe(cell, seed):
    """Permit the declared seed, placement, base receipt and fixed-exposure stop only."""
    source = verified_json({'path': cell['source_training_config'],
                            'sha256': cell['source_training_sha256']})
    if seed.get('original'):
        return
    training = verified_json({'path': seed['training_config'],
                              'sha256': seed['training_config_sha256']})
    operational = {'seed', 'output_dir', 'device', 'base_identity', 'stop_after_presentations'}
    if ({k: v for k, v in source.items() if k not in operational}
            != {k: v for k, v in training.items() if k not in operational}):
        raise ValueError('seed training recipe changed beyond declared operational fields')
    if training['seed'] != seed['seed'] or training['output_dir'] != seed['training_dir']:
        raise ValueError('seed or training directory changed')
    if cell['task'] != 'cub' and training['stop_after_presentations'] != cell['presentations']:
        raise ValueError('training must stop exactly at the Table 1 exposure')
    if source.get('base_identity') != training.get('base_identity'):
        from embedded_programs.evaluation.paper_study.base_identity import require_same_content
        require_same_content(source['base_identity'], training['base_identity'])


def check_evaluation_recipe(source, evaluation, presentations):
    """Keep all batch, split, sample-count, profiling and calibration settings frozen."""
    references = {'run_dir', 'output_dir', 'device', 'source_config_sha256',
                  'base_identity', 'data_presentations', 'training_summary',
                  'comparison_runs', 'config_path'}
    if ({k: v for k, v in source.items() if k not in references}
            != {k: v for k, v in evaluation.items() if k not in references}):
        raise ValueError('evaluation recipe changed beyond seed-specific references')
    if evaluation['data_presentations'] != presentations:
        raise ValueError('evaluation must use the exact Table 1 exposure')


def check_recorded_training(config, recorded):
    """Connect the audited config file to the recipe actually saved by training."""
    def normalize(value):
        return {'resume': False} | {k: v for k, v in value.items() if k != 'config_path'}
    if normalize(config) != normalize(recorded):
        raise ValueError('recorded training recipe differs from the pinned config')


def check_training_stop(summary, presentations):
    """New replicas must end at the mark, not merely retain that checkpoint."""
    if summary['budget']['examples'] != presentations:
        raise ValueError('training ended away from the prescribed Table 1 mark')


def check_published_reference(cell, metrics):
    """Reject a stale source cohort even when its replicas match its own recipe."""
    reference = cell['published_reference']
    path = Path(reference['path'])
    if file_digest(path) != reference['sha256']:
        raise ValueError('published Table 1 reference file changed')
    text = path.read_text()
    for subset, modes in reference['macros'].items():
        for mode, macro in modes.items():
            pattern = (r'\\newcommand\{\\' + re.escape(macro)
                       + r'\}\{(?:\\textbf\{)?([0-9]+\.[0-9]+)')
            match = re.search(pattern, text)
            if match is None or f"{metrics[subset][mode]['acc']:.3f}" != match[1]:
                raise ValueError(f'original seed does not reproduce published Table 1: {macro}')


def seed_metrics(task, outputs):
    """Use exactly the splits used by the two existing Table 1 exporters."""
    if task == 'clutrr':
        test = outputs['test']['raw']
        subsets = {'ID': [r for r in test if r['length'] <= 4],
                   'OOD': [r for r in test if r['length'] >= 5]}
    else:
        splits = ({'ID': 'test_small', 'OOD': 'test_big'} if task == 'superclevr'
                  else {'ID': 'development', 'Test': 'test'})
        subsets = {name: outputs[split]['raw'] for name, split in splits.items()}
    result = {}
    for subset, rows in subsets.items():
        metrics = summarize(rows)
        if set(metrics) != {'soft', 'commit'}:
            raise ValueError('both SPACE readouts must cover every declared subset')
        result[subset] = {mode: {k: value[k] for k in ('n', 'acc')}
                          for mode, value in metrics.items()}
    return result


def load_seed(cell, seed):
    """Verify the exact exposure and load immutable outputs through canonical readers."""
    audit_recipe(cell, seed)
    path = Path(seed['evaluation_summary'])
    descriptor = {'path': str(path), 'sha256': file_digest(path)}
    if not seed.get('original'):
        template = verified_json({'path': cell['source_evaluation_config'],
                                  'sha256': cell['source_evaluation_sha256']})
        evaluation = json.loads(Path(seed['evaluation_config']).read_text())
        check_evaluation_recipe(template, evaluation, cell['presentations'])
        actual = json.loads(path.read_text())['config']
        if {k: v for k, v in actual.items() if k != 'config_path'} != evaluation:
            raise ValueError('evaluation summary differs from its declared config')
    if cell['task'] == 'cub':
        result = verified_json(descriptor)
        if result['status'] != 'complete':
            raise ValueError('CUB evaluation must be complete')
        source = verified_json(result['training_summary'])
        checkpoint = result['checkpoint']
        if checkpoint not in source['checkpoints'] or checkpoint['presentations'] != cell['presentations']:
            raise ValueError('CUB evaluation differs from prescribed exposure')
        if checkpoint['epoch'] != source['config']['epochs']:
            raise ValueError('CUB requires the final epoch, not the development-selected epoch')
        # The shared verifier checks weights, input coverage, scored-record hashes,
        # predictions, and calibration replay. Epoch order may vary across seeds.
        adapted = source | {'best_checkpoint': checkpoint,
            'best_development': result['validation'], 'test': result['test'],
            'calibrators': result['calibrators'], 'calibrated_test': result['calibrated_test']}
        outputs, _ = verified_outputs(adapted)
        training = source['config']
        base = source['base_identity']
        if base['status'] != 'verified':
            raise ValueError('unverified CUB base identity')
        base_hash = base['content_sha256']
    else:
        spec = {'task': cell['task'], 'backbones': [cell['backbone']],
                'presentations': cell['presentations'], 'seeds': [seed['seed']],
                'evaluations': [descriptor]}
        record, = load_records(spec, allow_incomplete=True)
        training, outputs = record['config'], record['outputs']
        checkpoint, base_hash = record['checkpoint'], record['base']
        if not seed.get('original'):
            check_training_stop(record['source']['summary'], cell['presentations'])
    if (training['seed'] != seed['seed'] or training['backbone'] != cell['backbone']
            or training['task'] != cell['task'] or training['method'] != 'SPACE'):
        raise ValueError('evaluation identity differs from the declared seed/cell')
    if not seed.get('original'):
        check_recorded_training(json.loads(Path(seed['training_config']).read_text()), training)
    metrics = seed_metrics(cell['task'], outputs)
    if seed.get('original'):
        check_published_reference(cell, metrics)
    return {'seed': seed['seed'], 'metrics': metrics,
            'source': descriptor, 'checkpoint': checkpoint, 'base': base_hash,
            'pool_ids': {split: sorted((r['id'], r['readout']) for r in modes['raw'])
                         for split, modes in outputs.items()}}


def aggregate_cell(cell, loaded):
    """Average seeds equally; sample std describes training variation, not a CI."""
    declared = [s['seed'] for s in cell['seeds']]
    observed = [s['seed'] for s in loaded]
    if len(declared) != 3 or len(set(observed)) != 3 or sorted(declared) != sorted(observed):
        raise ValueError('each cell requires three distinct declared seeds')
    first = loaded[0]
    for seed in loaded[1:]:
        for key in ('base', 'pool_ids'):
            if key in first and seed[key] != first[key]:
                raise ValueError(f'seeds have different {key}')
        if seed['metrics'].keys() != first['metrics'].keys():
            raise ValueError('seeds have different subsets')
    rows = []
    for subset, metrics in first['metrics'].items():
        for mode in ('soft', 'commit'):
            ns = [s['metrics'][subset][mode]['n'] for s in loaded]
            if len(set(ns)) != 1:
                raise ValueError('seeds have different evaluation counts')
            values = [s['metrics'][subset][mode]['acc'] for s in loaded]
            rows.append({k: cell[k] for k in ('task', 'backbone', 'presentations')} |
                {'subset': subset, 'readout': mode, 'n': ns[0], 'n_seeds': 3,
                 'seeds': observed, 'values': values,
                 'mean': statistics.mean(values), 'std': statistics.stdev(values)})
    return rows


def render(rows):
    """A standalone input-ready table with no macros that override Table 1."""
    lines = ['% Generated by scripts/controls/seeds.py.',
             '% Accuracy fractions; mean +/- sample standard deviation over three seeds.',
             r'\begin{tabular}{lllcc}', r'\toprule',
             r'Dataset & Backbone & Split & SPACE Soft & SPACE Commit \\', r'\midrule']
    names = {'clutrr': 'CLUTRR', 'cub': 'CUB', 'superclevr': 'Super-CLEVR',
             'gsm8k': 'GSM8K', 'sat': 'SATBench'}
    groups = {}
    for row in rows:
        groups.setdefault((row['task'], row['backbone'], row['subset']), {})[row['readout']] = row
    for (task, backbone, subset), modes in groups.items():
        # Retain small nonzero variation, such as one differing SAT prediction.
        values = [rf"${modes[m]['mean']:.4f} \pm {modes[m]['std']:.4f}$" for m in ('soft', 'commit')]
        lines.append(' & '.join([names[task], backbone.title(), subset, *values]) + r' \\')
    return '\n'.join(lines + [r'\bottomrule', r'\end{tabular}', ''])


def export(cfg):
    rows, records = [], []
    for cell in cfg['cells']:
        loaded = [load_seed(cell, seed) for seed in cell['seeds']]
        rows.extend(aggregate_cell(cell, loaded))
        records.append({'task': cell['task'], 'backbone': cell['backbone'],
                        'seeds': [{k: v for k, v in s.items() if k != 'pool_ids'} for s in loaded]})
    result = {'status': 'complete', 'config': cfg, 'rows': rows, 'records': records,
              'std_ddof': 1, 'source_sha256': file_digest(__file__),
              'completed_at_utc': datetime.now(timezone.utc).isoformat()}
    out = Path(cfg['output_dir'])
    text = render(rows)
    path = Path(cfg['tex_output'])
    temporary = path.with_suffix('.tex.tmp')
    temporary.write_text(text)
    temporary.replace(path)
    dump(out / 'summary.json', result)
    (out / 'space_seed_results.tex').write_text(text)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    result = export(cfg)
    print(f"Exported {len(result['rows'])} three-seed accuracy cells to {cfg['tex_output']}")

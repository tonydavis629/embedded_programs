"""Export the declared equal-data CLUTRR comparison from frozen, verified outcomes.

The earlier three-seed compute exporter remains a analysis utility. This
entry point selects an exact training-data checkpoint; it never chooses by accuracy.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from embedded_programs.evaluation.checkpoints import load_study
from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.evaluation.paper_study.engine import summarize
from embedded_programs.evaluation.matched_records import FrozenOutputs, METHODS
from embedded_programs.evaluation.paired_analysis import paired_summary
from embedded_programs.evaluation.paper_study.protocol import supervision_record


def validate_cohort(records, presentations, seeds, *, allow_incomplete=False):
    """Require the declared methods/seeds, public pool, base, and data exposure.

    Supervision is a reported experimental factor, so program-supervised SPACE is
    allowed. Its supervision record travels with every exported result.
    """
    expected = {(s, m) for s in seeds for m in METHODS}
    observed = {(r['config']['seed'], r['config']['method']) for r in records}
    coverage_ok = bool(observed) and observed <= expected if allow_incomplete else observed == expected
    if not coverage_ok or len(records) != len(observed):
        raise ValueError('incomplete or duplicate declared seed/method coverage')
    first = records[0]
    for record in records:
        if record['presentations'] != presentations:
            raise ValueError('unequal training presentations')
        if record['pool'] != first['pool'] or record['base'] != first['base']:
            raise ValueError('different training/evaluation pool or base checkpoint')
        if any(record['config'][k] != first['config'][k] for k in ('task', 'backbone')):
            raise ValueError('different task/backbone within cohort')


def verified_json(descriptor, *, resolve=Path):
    path = resolve(descriptor['path'])
    if file_digest(path) != descriptor['sha256']:
        raise ValueError(f'source hash changed: {path}')
    return json.loads(path.read_text())


def verify_training_record(result, source, *, resolve=Path):
    """An exact saved checkpoint can come from a paused longer training run."""
    descriptor = result.get('training_record') or {
        'path': str(Path(source['directory']) / 'summary.json'),
        'sha256': result['training_summary_sha256']}
    if resolve(descriptor['path']).resolve() != resolve(source['record_path']).resolve():
        raise ValueError('training source record changed after evaluation')
    path = resolve(descriptor['path'])
    if file_digest(path) == descriptor['sha256']:
        return
    archived = result.get('training_source_record')
    if (path.name != 'run.json' or archived is None
            or hashlib.sha256(json.dumps(archived, indent=2, default=str).encode()).hexdigest() != descriptor['sha256']):
        raise ValueError('training source hash changed without a verified embedded snapshot')
    current = json.loads(path.read_text())
    progress = {'status', 'step', 'budget', 'heartbeat', 'completed_at'}
    if ({k: v for k, v in archived.items() if k not in progress}
            != {k: v for k, v in current.items() if k not in progress}):
        raise ValueError('training recipe changed after the embedded snapshot')


def verify_saved_checkpoints(result, source, *, resolve=Path):
    """Later training may append checkpoints, but the evaluated budget is immutable."""
    for entry in result['evaluations']:
        checkpoint = entry['checkpoint']
        if checkpoint not in source['accounting']['checkpoints']:
            raise ValueError('evaluated checkpoint changed in training accounting')
        metadata = json.loads(resolve(Path(checkpoint['path']) / 'metadata.json').read_text())
        budget = metadata['budget']
        if (metadata['step'] != checkpoint['step'] or budget['examples'] != checkpoint['examples']
                or abs(budget['seconds'] + budget['initial_seconds'] - checkpoint['seconds']) > 1e-6):
            raise ValueError('evaluated checkpoint budget changed')


def load_evaluation_source(result, *, resolve=Path):
    """Verify a frozen evaluation's training lineage, including a completed split."""
    if result['training_updates'] != 0:
        raise ValueError('evaluation must have zero training updates')
    training = result['training_config']
    # Compute evaluations can freeze a prefix before the source run finishes.
    source_dir = (result['config']['run_dir'] if result.get('config', {}).get('frozen_training_source')
                  else training['output_dir'])
    record_name = Path(result.get('training_record', {}).get('path', 'summary.json')).name
    if record_name not in ('run.json', 'summary.json'):
        raise ValueError('undeclared training record')
    source = load_study([source_dir], allow_unfinished=True, resolve=resolve, record_name=record_name)[0]
    if training != source['config'] or result['supervision'] != supervision_record(training):
        raise ValueError('training config or supervision differs from source')
    verify_training_record(result, source, resolve=resolve)
    verify_saved_checkpoints(result, source, resolve=resolve)
    for directory, hashes in result['comparison_record_sha256'].items():
        for name, sha in hashes.items():
            if file_digest(resolve(Path(directory) / name)) != sha:
                # Exact checkpoints evaluated during training keep the pinned run
                # record; the ledger can subsequently grow without changing them.
                if not (record_name == 'run.json'
                        and (name == 'accounting.json' or
                             (name == 'run.json' and sha == result['training_record']['sha256']))
                        and Path(directory).resolve() == Path(source_dir).resolve()):
                    raise ValueError('training accounting changed after evaluation')
    if result['base_checkpoint']['status'] != 'verified':
        raise ValueError('evaluation base identity is unverified')
    return source


def load_records(cfg, *, allow_incomplete=False):
    records = []
    for descriptor in cfg['evaluations']:
        from embedded_programs.evaluation.remote_artifacts import RemoteArtifacts
        bundle = (RemoteArtifacts(descriptor['path'])
                  if (Path(descriptor['path']).parent.parent / 'verification.json').exists() else None)
        resolve = bundle.resolve if bundle else Path
        result = verified_json(descriptor, resolve=resolve)
        if result['status'] != 'complete' or result['training_updates'] != 0:
            raise ValueError('evaluation must be complete and frozen')
        training = result['training_config']
        source = load_evaluation_source(result, resolve=resolve)
        entries = [e for e in result['evaluations'] if f"data_{cfg['presentations']}" in e['views']]
        if len(entries) != 1:
            raise ValueError('exact data checkpoint is missing or ambiguous')
        entry = entries[0]
        if entry['checkpoint'] not in source['accounting']['checkpoints']:
            raise ValueError('checkpoint differs from training accounting')
        weights = Path(entry['checkpoint']['path']) / 'trainable.pt'
        if bundle:
            bundle.verify_weights(weights, entry['weights_sha256'])
        elif file_digest(weights) != entry['weights_sha256']:
            raise ValueError('evaluated checkpoint weights changed')
        base = result['base_checkpoint']
        record = {'config': training, 'source': source, 'result': result,
                  'pool': source['pool'], 'base': base['content_sha256'],
                  'presentations': entry['checkpoint']['examples'], 'checkpoint': entry['checkpoint'],
                  'supervision': result['supervision'], 'evaluation': descriptor}
        reader = FrozenOutputs(source['manifest'], training['validation_limit'], resolve=resolve)
        record['outputs'] = reader.checkpoint(record, entry)
        records.append(record)
    for backbone in cfg['backbones']:
        selected = [r for r in records if r['config']['backbone'] == backbone]
        validate_cohort(selected, cfg['presentations'], cfg['seeds'], allow_incomplete=allow_incomplete)
    if {r['config']['backbone'] for r in records} != set(cfg['backbones']):
        raise ValueError('undeclared backbone')
    return records


def run(cfg):
    records = load_records(cfg)
    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=False)
    rows, budgets, contrasts = [], [], {}
    for record in records:
        training = record['config']
        base = {k: training[k] for k in ('task', 'backbone', 'method', 'seed')}
        budgets.append(base | {'presentations': record['presentations'],
            'checkpoint': record['checkpoint'], 'supervision': record['supervision'],
            'evaluation': record['evaluation'],
            'discarded_attempt_presentations': record['result']['schedule']['discarded_attempt_presentations'][training['method']],
            'training_initialization_identity': record['result']['base_checkpoint']['training_initialization_identity']})
        for confidence, scored in record['outputs']['test'].items():
            for subset, selected in [('ID', [r for r in scored if r['length'] <= 4]),
                                     ('OOD', [r for r in scored if r['length'] >= 5])]:
                for mode, metrics in summarize(selected).items():
                    rows.append(base | {'confidence': confidence, 'subset': subset, 'readout': mode,
                                        **{k: metrics[k] for k in ('n', 'acc', 'ece', 'brier')}})
    # The current paper declares one seed; do not invent uncertainty over training runs.
    if cfg['seeds'] != [0] or cfg['task'] != 'clutrr':
        raise ValueError('this paper export currently declares CLUTRR seed zero only')
    macros = ['% Generated by scripts/results/iso_data_results.py; exact data checkpoint, seed 0.']
    for row in rows:
        method = row['readout'].title() if row['method'] == 'SPACE' else row['method'].title()
        for metric in ('acc', 'ece', 'brier'):
            name = 'equalClutrr' + row['backbone'].title() + method + row['subset'] + row['confidence'].title() + metric.title()
            macros.append(rf'\newcommand{{\{name}}}{{{row[metric]:.3f}}}')
    (out / 'equal_data_results.tex').write_text('\n'.join(macros) + '\n')
    for backbone in cfg['backbones']:
        chosen = [r for r in records if r['config']['backbone'] == backbone]
        for confidence in ('raw', 'calibrated'):
            outcomes = {}
            for record in chosen:
                for row in record['outputs']['test'][confidence]:
                    if row['length'] >= 5:
                        label = row['readout'].title() if record['config']['method'] == 'SPACE' else record['config']['method']
                        outcomes.setdefault(label, []).append(row | {'readout': label})
            for other in ('GRPO', 'SFT', 'Commit'):
                # Preserve raw keys used by the installed table's source report.
                prefix = '' if confidence == 'raw' else 'calibrated/'
                key = backbone + '/' + prefix + 'Soft_minus_' + other
                contrasts[key] = paired_summary(
                    {'0': outcomes['Soft'] + outcomes[other]}, modes=('Soft', other),
                    n_boot=cfg['bootstrap_samples'], bootstrap_seed=cfg['bootstrap_seed'])
                if confidence == 'calibrated':
                    contrasts[key]['confidence'] = (
                        'development-only calibrated confidence; binary Brier (c-y)^2 '
                        'and 10 equal-width ECE bins; calibrated replay verified')
    with (out / 'table.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 2.9), sharey=True, layout='constrained')
    styles = {'Soft': ('#197449', '-'), 'Commit': ('#197449', '--'),
              'GRPO': ('#b65c18', '-'), 'SFT': ('#4650a8', '-')}
    for axis, backbone in zip(axes, cfg['backbones']):
        for record in records:
            if record['config']['backbone'] != backbone:
                continue
            for mode, metrics in summarize(record['outputs']['test']['raw']).items():
                label = mode.title() if record['config']['method'] == 'SPACE' else record['config']['method']
                color, style = styles[label]
                axis.plot(range(2, 11), [100 * metrics['by_length'][str(k)]['acc'] for k in range(2, 11)],
                          marker='o', markersize=3, color=color, linestyle=style,
                          label='SPACE ' + label if label in ('Soft', 'Commit') else label)
        axis.axvspan(1.5, 4.5, color='#eeeeee', zorder=-1)
        axis.set(title=backbone.title(), xlabel='Chain length', xlim=(1.8, 10.2), ylim=(25, 102), xticks=range(2, 11))
        axis.text(3, 98, 'Training lengths', fontsize=8, ha='center')
        axis.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Accuracy (%)')
    axes[1].legend(loc='lower left', fontsize=8, frameon=False, ncol=2)
    fig.savefig(out / 'clutrr_equal_data.pdf')
    plt.close(fig)
    summary = {'config': cfg, 'budgets': budgets, 'rows': rows, 'contrasts': contrasts,
               'limitations': cfg['limitations'], 'source_sha256': file_digest(__file__)}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    for name, destination in cfg['install'].items():
        shutil.copyfile(out / name, destination)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    result = run(config)
    print(json.dumps({'output_dir': config['output_dir'], 'rows': len(result['rows'])}))

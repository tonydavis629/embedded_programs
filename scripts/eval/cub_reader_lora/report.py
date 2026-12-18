"""Paired same-image CUB comparisons using already frozen correctness records only."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from embedded_programs.evaluation.stats import cluster_bootstrap_ci
from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl
from embedded_programs.evaluation.paper_study.engine import dump


def compare(left, right, *, n_boot):
    """Join by public image identity, then bootstrap paired correctness by image."""
    a, b = ({r['id']: r for r in rows} for rows in (left, right))
    if len(a) != len(left) or len(b) != len(right) or set(a) != set(b):
        raise ValueError('paired pool differs or has duplicate identities')
    ids = sorted(a)
    if any(a[i]['group'] != b[i]['group'] for i in ids):
        raise ValueError('paired pool groups differ')
    ac, bc = ([int(rows[i]['correct']) for i in ids] for rows in (a, b))
    return {'n': len(ids), 'live_accuracy': sum(ac) / len(ids),
            'reference_accuracy': sum(bc) / len(ids),
            'delta_ci': cluster_bootstrap_ci(ac, bc, [a[i]['group'] for i in ids],
                                              n_boot=n_boot, seed=0)}


def checked_rows(entry):
    if file_digest(entry['path']) != entry['sha256']:
        raise ValueError(f"scored records changed: {entry['path']}")
    return read_jsonl(entry['path'])


def make_report(cfg):
    out = Path(cfg['output_dir'])
    out.mkdir(parents=True, exist_ok=True)
    report = {'config': cfg, 'models': {},
              'uncertainty': '95% percentile paired bootstrap, 10,000 image resamples, seed 0; one training seed'}
    lines = ['# CUB reader LoRA retrain', '',
        'Full live backbone → learned category reader → fixed compiled bird identifier. '
        'Only training species answers supervise the reader and LoRA. '
        'Test predictions are frozen before `score_frozen`; checkpoint selection uses validation Soft accuracy.', '',
        '| Model / checkpoint | Presentations | Dev Soft | Dev Commit | Test Soft | Test Commit |',
        '|---|---:|---:|---:|---:|---:|']
    detail = []
    for family, spec in cfg['models'].items():
        state = json.loads(Path(spec['run']).read_text())
        if state['status'] != 'complete':
            raise ValueError(f'{family} training/evaluation is incomplete')
        frozen = {split: checked_rows(entry) for split, entry in spec['frozen'].items()}
        sft = {split: checked_rows(entry) for split, entry in spec['sft'].items()}
        history = {r['epoch']: r for r in state['history']}
        results = {}
        for epoch, test in state['fixed_evaluations'].items():
            e = int(epoch)
            row = history[e]
            labels = []
            if e in state['config']['fixed_epochs'] or e == state['checkpoints'][-1]['epoch']:
                labels.append('fixed')
            if e == state['best_checkpoint']['epoch']:
                labels.append('dev-selected')
            name = f'epoch {e} ({", ".join(labels)})'
            val = row['validation']
            lines.append(f'| {family} / {name} | {row["presentations"]:,} | '
                f'{val["metrics"]["soft"]["acc"]:.4f} | {val["metrics"]["commit"]["acc"]:.4f} | '
                f'{test["metrics"]["soft"]["acc"]:.4f} | {test["metrics"]["commit"]["acc"]:.4f} |')
            comparisons = {}
            for split, entry in [('validation', val), ('test', test)]:
                live = checked_rows(entry['scored'])
                comparisons[split] = {}
                for mode in ('soft', 'commit'):
                    a = [r for r in live if r['readout'] == mode]
                    refs = {'frozen_' + mode: [r for r in frozen[split] if r['readout'] == mode],
                            'SFT': sft[split]}
                    comparisons[split][mode] = {key: compare(a, b, n_boot=cfg['n_boot'])
                                                for key, b in refs.items()}
                    for ref, result in comparisons[split][mode].items():
                        ci = result['delta_ci']
                        detail.append(f'| {family} / {name} | {split} | {mode} − {ref} | '
                                      f'{100*ci["mean"]:+.2f} | [{100*ci["low"]:+.2f}, {100*ci["high"]:+.2f}] |')
            results[epoch] = {'selection': labels, 'presentations': row['presentations'],
                'validation': val['metrics'], 'test': test['metrics'], 'comparisons': comparisons}
        report['models'][family] = {'training_config': state['config'], 'below_budget': state['below_budget'],
            'run_sha256': file_digest(spec['run']), 'best_checkpoint': state['best_checkpoint'],
            'final_checkpoint': state['checkpoints'][-1], 'results': results,
            'training_seconds': state['training_seconds'], 'wall_seconds': state['wall_seconds']}
    lines += ['', 'Paired accuracy differences in percentage points. The fixed checkpoints were declared '
              'before training; the development-selected checkpoint is separately marked. '
              'Intervals condition on this fitted seed and do not quantify seed variability.', '',
              '| Model / checkpoint | Pool | Comparison | Difference (pp) | 95% CI (pp) |',
              '|---|---|---|---:|---:|', *detail, '',
              'Training configs and exact baseline record hashes are included in `results.json` and the '
              'timestamped report config. Attention visualizations and part-hit diagnostics use only '
              'the final fixed checkpoint, without selecting examples by attention quality.', '']
    dump(out / 'results.json', report)
    (out / 'README.md').write_text('\n'.join(lines))
    return report


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config', type=Path)
    args = ap.parse_args()
    make_report(json.loads(args.config.read_text()))

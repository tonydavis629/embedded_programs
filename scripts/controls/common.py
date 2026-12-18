"""Atomic artifacts and paired accuracy summaries for the controls."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path

from embedded_programs.evaluation.stats import cluster_bootstrap_ci


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    os.replace(temporary, path)


def append_result(cfg, text):
    """Serialize concurrent appends without replacing another owner's results."""
    path = Path(cfg['result_log'])
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        prior = path.read_text() if path.exists() else '# Experiment results\n'
        stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
        entry = f"\n## {cfg['item']} — {stamp}\n\n{text}\n\nConfig: `{cfg['config_path']}`. Output: `{cfg['output_dir']}`.\n"
        temporary = path.with_name(f'{path.name}.{os.getpid()}.tmp')
        temporary.write_text(prior + entry)
        os.replace(temporary, path)


def paired_accuracy(rows, reference, cfg):
    """Pair frozen correctness by public ID and resample whole image/scene groups."""
    ref = {r['id']: r for r in reference}
    assert len({r['id'] for r in rows}) == len(rows)
    assert all(r['id'] in ref for r in rows)
    left = [float(r['correct']) for r in rows]
    right = [float(ref[r['id']]['correct']) for r in rows]
    groups = [r.get('group', r['id']) for r in rows]
    options = dict(n_boot=cfg['n_boot'], seed=cfg['bootstrap_seed'])
    return {'n': len(rows), 'accuracy': sum(left)/len(left),
            'reference_accuracy': sum(right)/len(right),
            'accuracy_ci': cluster_bootstrap_ci(left, [0.] * len(left), groups, **options),
            'delta_vs_space_soft': cluster_bootstrap_ci(left, right, groups, **options)}

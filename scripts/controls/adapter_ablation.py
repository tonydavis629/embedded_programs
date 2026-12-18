"""Adapter GRPO vs SPACE Soft at the equal-data checkpoint: accuracy by seed, paired cluster-bootstrap CIs, clocks.

Reads only frozen scored test files (the final scoring boundary) and training accounting.
    uv run python scripts/controls/adapter_ablation.py g32_std_ent0p03_lr0p3x g64_std_ent0p03_lr0p3x   (chosen CLUTRR recipes)
"""
import json
from pathlib import Path
import re
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from embedded_programs.evaluation.paper_study.data import read_jsonl
from embedded_programs.evaluation.stats import cluster_bootstrap_ci

OUT = Path('records/controls/adapter_ablation')
ARMS = {'qwen': sys.argv[1], 'gemma': sys.argv[2]}

# Paired SPACE runs (training dir, evaluation step dir) per task, backbone and seed.
SPACE = {
    ('superclevr', 'qwen', 0): ('runs/superclevr/qwen/space', 'runs/superclevr/qwen/eval/space/step_0001024'),
    ('superclevr', 'gemma', 0): ('runs/superclevr/gemma/space', 'runs/superclevr/gemma/eval/space/step_0001024'),
    ('clutrr', 'qwen', 0): ('runs/clutrr/qwen/space', 'runs/clutrr/qwen/eval/space/step_0002048'),
    ('clutrr', 'gemma', 0): ('runs/clutrr/gemma/space', 'runs/clutrr/gemma/eval/space/step_0002048'),
    ('superclevr', 'qwen', 1): ('runs/superclevr/qwen/space_s1', 'runs/superclevr/qwen/eval/space_s1/step_0001024'),
    ('superclevr', 'qwen', 2): ('runs/superclevr/qwen/space_s2', 'runs/superclevr/qwen/eval/space_s2/step_0001024'),
    ('superclevr', 'gemma', 1): ('runs/superclevr/gemma/space_s1', 'runs/superclevr/gemma/eval/space_s1/step_0001024'),
    ('superclevr', 'gemma', 2): ('runs/superclevr/gemma/space_s2', 'runs/superclevr/gemma/eval/space_s2/step_0001024'),
    ('clutrr', 'qwen', 1): ('runs/clutrr/qwen/space_s1', 'runs/clutrr/qwen/eval/space_s1/step_0002048'),
    ('clutrr', 'qwen', 2): ('runs/clutrr/qwen/space_s2', 'runs/clutrr/qwen/eval/space_s2/step_0002048'),
    ('clutrr', 'gemma', 1): ('runs/clutrr/gemma/space_s1', 'runs/clutrr/gemma/eval/space_s1/step_0002048'),
    ('clutrr', 'gemma', 2): ('runs/clutrr/gemma/space_s2', 'runs/clutrr/gemma/eval/space_s2/step_0002048'),
}
# Adapter GRPO runs (training dir, evaluation step dir); CLUTRR keyed also by recipe.
GRPO = {
    ('superclevr', 'qwen', 0): ('runs/superclevr/qwen/controls/adapter_grpo_s0', 'runs/superclevr/qwen/controls/adapter_grpo_s0_eval/step_0001024'),
    ('superclevr', 'qwen', 1): ('runs/superclevr/qwen/controls/adapter_grpo_s1', 'runs/superclevr/qwen/controls/adapter_grpo_s1_eval/step_0001024'),
    ('superclevr', 'qwen', 2): ('runs/superclevr/qwen/controls/adapter_grpo_s2', 'runs/superclevr/qwen/controls/adapter_grpo_s2_eval/step_0001024'),
    ('clutrr', 'qwen', 'g32_std_ent0p03_lr0p3x', 0): ('runs/clutrr/qwen/controls/adapter_grpo/g32_std_ent0p03_lr0p3x_s0', 'runs/clutrr/qwen/controls/adapter_grpo/g32_std_ent0p03_lr0p3x_s0_eval/step_0002048'),
    ('clutrr', 'qwen', 'g32_std_ent0p03_lr0p3x', 1): ('runs/clutrr/qwen/controls/adapter_grpo/g32_std_ent0p03_lr0p3x_s1', 'runs/clutrr/qwen/controls/adapter_grpo/g32_std_ent0p03_lr0p3x_s1_eval/step_0002048'),
    ('clutrr', 'qwen', 'g32_std_ent0p03_lr0p3x', 2): ('runs/clutrr/qwen/controls/adapter_grpo/g32_std_ent0p03_lr0p3x_s2', 'runs/clutrr/qwen/controls/adapter_grpo/g32_std_ent0p03_lr0p3x_s2_eval/step_0002048'),
    ('clutrr', 'qwen', 'untuned_g8_center_ent0p01_lr1x', 0): ('runs/clutrr/qwen/controls/adapter_grpo/untuned_g8_center_ent0p01_lr1x_s0', 'runs/clutrr/qwen/controls/adapter_grpo/untuned_g8_center_ent0p01_lr1x_s0_eval/step_0002048'),
    ('superclevr', 'gemma', 0): ('runs/superclevr/gemma/controls/adapter_grpo_s0', 'runs/superclevr/gemma/controls/adapter_grpo_s0_eval/step_0001024'),
    ('superclevr', 'gemma', 1): ('runs/superclevr/gemma/controls/adapter_grpo_s1', 'runs/superclevr/gemma/controls/adapter_grpo_s1_eval/step_0001024'),
    ('superclevr', 'gemma', 2): ('runs/superclevr/gemma/controls/adapter_grpo_s2', 'runs/superclevr/gemma/controls/adapter_grpo_s2_eval/step_0001024'),
    ('clutrr', 'gemma', 'g64_std_ent0p03_lr0p3x', 0): ('runs/clutrr/gemma/controls/adapter_grpo/g64_std_ent0p03_lr0p3x_s0', 'runs/clutrr/gemma/controls/adapter_grpo/g64_std_ent0p03_lr0p3x_s0_eval/step_0002048'),
    ('clutrr', 'gemma', 'g64_std_ent0p03_lr0p3x', 1): ('runs/clutrr/gemma/controls/adapter_grpo/g64_std_ent0p03_lr0p3x_s1', 'runs/clutrr/gemma/controls/adapter_grpo/g64_std_ent0p03_lr0p3x_s1_eval/step_0002048'),
    ('clutrr', 'gemma', 'g64_std_ent0p03_lr0p3x', 2): ('runs/clutrr/gemma/controls/adapter_grpo/g64_std_ent0p03_lr0p3x_s2', 'runs/clutrr/gemma/controls/adapter_grpo/g64_std_ent0p03_lr0p3x_s2_eval/step_0002048'),
    ('clutrr', 'gemma', 'untuned_g8_center_ent0p01_lr1x', 0): ('runs/clutrr/gemma/controls/adapter_grpo/untuned_g8_center_ent0p01_lr1x_s0', 'runs/clutrr/gemma/controls/adapter_grpo/untuned_g8_center_ent0p01_lr1x_s0_eval/step_0002048'),
}
# The untuned recipe (the paper's original sampled-adapter settings), seed 0.
UNTUNED = {
    'qwen': 'runs/clutrr/qwen/controls/adapter_grpo/untuned_g8_center_ent0p01_lr1x_s0_eval/step_0002048',
    'gemma': 'runs/clutrr/gemma/controls/adapter_grpo/untuned_g8_center_ent0p01_lr1x_s0_eval/step_0002048',
}
TARGET = {'superclevr': 8192, 'clutrr': 32768}


def grpo_run(task, backbone, seed):
    key = (task, backbone, seed) if task == 'superclevr' else (task, backbone, ARMS[backbone], seed)
    name, step = GRPO.get(key, (None, '-'))
    return name, Path(step)


def scored(step, task):
    """{(split, readout): {id: row}} with CLUTRR split by chain length (ID 2-4, OOD 5-10)."""
    out = {}
    files = {'ID': 'test_small', 'OOD': 'test_big'} if task == 'superclevr' else {'all': 'test'}
    for split, name in files.items():
        for row in read_jsonl(step / f'{name}.scored.jsonl'):
            key = split if task == 'superclevr' else ('ID' if row['length'] <= 4 else 'OOD')
            out.setdefault((key, row['readout']), {})[row['id']] = row
    return out


def clock(run, examples):
    """Initialization plus training seconds at the checkpoint (the paper training-time table clock)."""
    ledger = json.loads((Path(run) / 'accounting.json').read_text())
    return next(c['seconds'] for c in ledger['checkpoints'] if c['examples'] == examples)


def paired(arms_a, arms_b, readout_a, readout_b):
    """Cluster bootstrap over scenes/stories of mean-over-seeds correctness, A minus B."""
    ids = sorted(arms_a[0])
    a = [statistics.mean(float(s[i]['correct']) for s in arms_a) for i in ids]
    b = [statistics.mean(float(s[i]['correct']) for s in arms_b) for i in ids]
    ci = cluster_bootstrap_ci(a, b, [arms_a[0][i]['group'] for i in ids], n_boot=10000)
    return {k: ci[k] for k in ('mean', 'low', 'high', 'n', 'n_groups')}


def main():
    result = {'cells': {}, 'clocks': {}}
    for task in ('superclevr', 'clutrr'):
        for backbone in ('qwen', 'gemma'):
            grpo, space, seeds = [], [], []
            for seed in (0, 1, 2):
                name, step = grpo_run(task, backbone, seed)
                if not (step / ('test_big.scored.jsonl' if task == 'superclevr' else 'test.scored.jsonl')).exists():
                    continue
                space_run, space_step = SPACE[task, backbone, seed]
                grpo.append(scored(step, task))
                space.append(scored(Path(space_step), task))
                seeds.append(seed)
                result['clocks'][f'{task}/{backbone}/s{seed}'] = {
                    'adapter_grpo_seconds': clock(name, TARGET[task]), 'space_seconds': clock(space_run, TARGET[task]),
                    'adapter_grpo_run': name, 'space_run': space_run}
            if not seeds:
                continue
            for split in ('ID', 'OOD'):
                cell = {'seeds': seeds}
                for arm, runs in (('adapter_grpo', grpo), ('space', space)):
                    for readout in ('soft', 'commit'):
                        values = [statistics.mean(float(r['correct']) for r in run[split, readout].values()) for run in runs]
                        cell[f'{arm}_{readout}'] = {'values': values, 'mean': statistics.mean(values),
                                                    'sd': statistics.stdev(values) if len(values) > 1 else None,
                                                    'n': len(runs[0][split, readout])}
                for g, s in zip(grpo, space):
                    if set(g[split, 'soft']) != set(s[split, 'soft']):
                        raise ValueError('adapter GRPO and SPACE test pools differ')
                ga = lambda r: [run[split, r] for run in grpo]
                sa = lambda r: [run[split, r] for run in space]
                cell['soft_minus_space_soft'] = paired(ga('soft'), sa('soft'), 'soft', 'soft')
                cell['commit_minus_space_commit'] = paired(ga('commit'), sa('commit'), 'commit', 'commit')
                cell['per_seed_soft_minus_space_soft'] = [paired([g], [s], 'soft', 'soft')
                                                          for g, s in zip(ga('soft'), sa('soft'))]
                result['cells'][f'{task}/{backbone}/{split}'] = cell
            if task == 'clutrr':
                # Soft accuracy by chain length, mean over seeds.
                by_length = lambda runs: {n: statistics.mean(statistics.mean(float(r['correct']) for r in rows.values()
                    if r['length'] == n) for rows in (run[s, 'soft'] for run in runs for s in ('ID', 'OOD') if any(
                    x['length'] == n for x in run[s, 'soft'].values()))) for n in range(2, 11)}
                result.setdefault('clutrr_by_length_soft', {})[backbone] = {'adapter_grpo': by_length(grpo), 'space': by_length(space)}
    # The untuned recipe (paper's original sampled-adapter settings), seed 0, same pipeline.
    for backbone in ('qwen', 'gemma'):
        step = Path(UNTUNED[backbone])
        if (step / 'test.scored.jsonl').exists():
            rows = scored(step, 'clutrr')
            result[f'untuned/clutrr/{backbone}'] = {f'{split}_{r}': statistics.mean(float(x['correct']) for x in rows[split, r].values())
                                                    for split in ('ID', 'OOD') for r in ('soft', 'commit')}
            print('untuned', backbone, result[f'untuned/clutrr/{backbone}'])
    (OUT / 'analysis.json').write_text(json.dumps(result, indent=1))
    for key, cell in result['cells'].items():
        f = lambda c: f"{c['mean']:.3f}" + (f" ± {c['sd']:.3f}" if c['sd'] is not None else '')
        d = cell['soft_minus_space_soft']
        print(f"{key:24s} seeds {cell['seeds']}  GRPO soft {f(cell['adapter_grpo_soft'])}  commit {f(cell['adapter_grpo_commit'])}"
              f"  | SPACE soft {f(cell['space_soft'])}  | Δsoft {d['mean']:+.3f} [{d['low']:+.3f}, {d['high']:+.3f}]")
    for key, c in result['clocks'].items():
        print(key, f"adapter GRPO {c['adapter_grpo_seconds']:.0f} s, SPACE {c['space_seconds']:.0f} s")


if __name__ == '__main__':
    main()

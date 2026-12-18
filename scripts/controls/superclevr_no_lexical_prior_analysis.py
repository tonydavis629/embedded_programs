"""No-lexical-prior SPACE vs paper SPACE on the same public IDs: accuracy, no-answer share, templates.

Reference answers only score frozen predictions (the `correct` flags written by the evaluator).
Paired scene-clustered intervals come from the evaluator's paired_results.json.
    uv run python scripts/controls/superclevr_no_lexical_prior_analysis.py qwen gemma qwen2048
"""
import collections, json, sys
from pathlib import Path

D = Path('records/controls/superclevr_no_lexical_priors')


def rows(path, readout):
    return {r['id']: r for r in map(json.loads, open(path)) if r['readout'] == readout}


out = {}
for name in sys.argv[1:]:
    cfg = json.loads((D / f'evaluation_{name}' / 'run.json').read_text())['config']
    paired = json.loads((D / f'evaluation_{name}' / 'paired_results.json').read_text())['comparisons']
    step = next((D / f'evaluation_{name}').glob('step_*'))
    for split in cfg['test_splits']:
        ref = {m: rows(cfg['reference_scored'][split]['path'], m) for m in ('soft', 'commit')}
        new = {m: rows(step / f'{split}.scored.jsonl', m) for m in ('soft', 'commit')}
        ids = sorted(new['soft'])
        res = {'n': len(ids)}
        for m in ('soft', 'commit'):
            res[f'no_prior_{m}'] = sum(new[m][i]['correct'] for i in ids) / len(ids)
            res[f'space_{m}'] = sum(ref[m][i]['correct'] for i in ids) / len(ids)
            res[f'no_prior_{m}_minus_space_soft'] = {k: paired[split][m]['delta_vs_space_soft'][k] for k in ('mean', 'low', 'high')}
        res['no_prior_soft_no_answer'] = sum(new['soft'][i]['pred'] is None for i in ids) / len(ids)
        res['space_soft_no_answer'] = sum(ref['soft'][i]['pred'] is None for i in ids) / len(ids)
        by = collections.defaultdict(lambda: [0, 0, 0])
        for i in ids:
            t = by[new['soft'][i]['template']]
            t[0] += 1; t[1] += new['soft'][i]['correct']; t[2] += ref['soft'][i]['correct']
        res['by_template_soft'] = {k: {'n': n, 'no_prior': a / n, 'space': b / n} for k, (n, a, b) in sorted(by.items())}
        out[f'{name}/{split}'] = res
        print(name, split, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items() if k != 'by_template_soft'})
        for k, v in res['by_template_soft'].items():
            print('   ', k, v['n'], round(v['no_prior'], 3), round(v['space'], 3))
(D / 'analysis.json').write_text(json.dumps(out, indent=1))

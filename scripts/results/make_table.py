"""Recompute the paper's results table from the records.

Iso-data cells of CLUTRR, CUB-200 and Super-CLEVR are means of three seeds per method. Each mean
comes from the matched-seed record (`records/seeds/baselines/results.json`); the seed-0 accuracy in
that record must equal the value recomputed from the seed-0 per-example rows. The GSM8K and
SATBench SPACE Test cells are SPACE three-seed means (`records/seeds/*_three_seeds.json`). The other
cells come from one run: each is recomputed from the per-example rows that
`records/table_cells.json` names. Every value is printed next to the value in the paper.

    uv run python scripts/results/make_table.py            # prints the table, writes runs/table.md
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from embedded_programs.evaluation.calibration import confidence_metrics

DATASETS = ('clutrr', 'cub', 'superclevr', 'gsm8k', 'sat')
METHODS = (('SFT', 'Sft'), ('GRPO', 'Grpo'), ('SPACE', 'Soft'), ('zero-shot', 'text'))
COLUMNS = (('iso-data', 'ID', 'acc'), ('iso-data', 'Test', 'acc'), ('iso-data', 'Test', 'brier'), ('iso-clock', 'Test', 'acc'))
SEEDED = ('clutrr', 'cub', 'superclevr')
# Seed-record pool and macro suffix of each iso-data column.
POOLS = {('ID', 'acc'): ('ID', 'ID'), ('Test', 'acc'): ('OOD', ''), ('Test', 'brier'): ('brier', 'Brier')}
# SPACE Test means on GSM8K and SATBench are typed in the table, not macros.
TYPED = {('gsm8k', 'qwen'): '0.025', ('gsm8k', 'gemma'): '0.024', ('sat', 'qwen'): '0.498', ('sat', 'gemma'): '0.498'}


def rows_of(cell):
    """The record rows one cell covers: its readout and, on CLUTRR, its chain lengths."""
    with gzip.open(ROOT / cell['record'], 'rt') as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    rows = [r for r in rows if r['readout'] == cell['readout']]
    if cell['dataset'] == 'clutrr':
        rows = [r for r in rows if (r['length'] < 5) == (cell['subset'] == 'ID')]
    return rows


def recompute(cell):
    rows = rows_of(cell)
    return confidence_metrics([r['conf'] for r in rows], [r['correct'] for r in rows])[cell['metric']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cells', type=Path, default=ROOT / 'records/table_cells.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'runs/table.md')
    args = parser.parse_args()
    paper = dict(re.findall(r'\\renewcommand\{\\(\w+)\}\{(.*)\}$', (ROOT / 'records/revision_macros.tex').read_text(), re.M))
    table, mismatches, seed_zero = defaultdict(dict), [], {}

    def put(key, column, value, printed, name):
        table[key][column] = value
        if value != printed:
            mismatches.append(f'{name}: records {value}, paper {printed}')

    # One-run cells, and the seed-0 values that the three-seed means must contain.
    for cell in json.loads(args.cells.read_text()):
        if cell['confidence'] != 'Raw' or cell['metric'] != 'acc' or cell['label'] == 'Commit':
            continue
        subset = 'Test' if cell['subset'] in ('OOD', 'Test') else 'ID'
        key = (cell['dataset'], cell['method'], cell['label'])
        column = (cell['backbone'], (cell['view'] if cell['view'] != 'zero-shot' else 'iso-data', subset, 'acc'))
        if cell['record'] is None:
            table[key][column] = f"{cell['paper']}*"
            continue
        value = f'{recompute(cell):.3f}'
        if cell['view'] == 'iso-data' and cell['method'] != 'zero-shot' and cell['dataset'] in SEEDED:
            seed_zero[key, column] = (value, cell['macro'])
        else:
            put(key, column, value, cell['paper'], cell['macro'])

    # Three-seed means of the matched-seed record.
    for cell in json.loads((ROOT / 'records/seeds/baselines/results.json').read_text())['cells']:
        task, backbone = cell['task'], cell['backbone']
        for method, label in METHODS[:3]:
            arm = cell.get('space' if method == 'SPACE' else method)
            if arm is None:
                continue
            key = (task, method, label)
            for (subset, metric), (pool, suffix) in POOLS.items():
                column = (backbone, ('iso-data', subset, metric))
                name = f"rbSeed{task.title()}{backbone.title()}{'Space' if method == 'SPACE' else label}{suffix}Mean"
                put(key, column, f"{arm[pool]['mean']:.3f}", paper[name], name)
                zero = seed_zero.pop((key, column), None)
                if zero and zero[0] != f"{arm[pool]['values'][0]:.3f}":
                    mismatches.append(f"{zero[1]}: seed-0 rows {zero[0]}, seed 0 in the seed record {arm[pool]['values'][0]:.3f}")
    for (task, backbone), printed in TYPED.items():
        rows = json.loads(next((ROOT / 'records/seeds').glob(f'*_{task}_{backbone}_three_seeds.json')).read_text())['rows']
        mean = next(r['mean'] for r in rows if r['subset'] == 'Test' and r['readout'] == 'soft')
        put((task, 'SPACE', 'Soft'), (backbone, ('iso-data', 'Test', 'acc')), f'{mean:.3f}', printed, f'{task} {backbone} SPACE Test')

    header = ['Dataset', 'Method'] + [f'{b.title()} {v} {s} {m.title() if m == "brier" else m.upper()}'
                                      for b in ('qwen', 'gemma') for v, s, m in COLUMNS]
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    for dataset in DATASETS:
        for method, label in METHODS:
            row = table.get((dataset, method, label))
            if row:
                lines.append('| ' + ' | '.join([dataset, method] + [row.get((b, c), '---') for b in ('qwen', 'gemma')
                                                                     for c in COLUMNS]) + ' |')
    text = '\n'.join(lines) + ('\n\nIso-data cells of CLUTRR, CUB-200 and Super-CLEVR and the SPACE Test cells of GSM8K and '
                               'SATBench are three-seed means. `*` printed in the paper, but its per-example record is not '
                               'in `records/`. `---`: not in the table, or a one-run Brier cell (`records/calibration/brier/`).\n')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(text)
    print(text)
    print(f'{len(mismatches)} values differ from the paper' + ''.join(f'\n  {m}' for m in mismatches))
    return len(mismatches)


if __name__ == '__main__':
    raise SystemExit(main())

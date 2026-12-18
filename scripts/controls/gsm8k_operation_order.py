"""Score the four GSM8K operation-order runs next to the paper references.

Arm A (clamp, wiring given at training and test) is scored on the 669 test questions that have a
reference program (`oracle_order: true` rows). Arm B (ce, wiring supervised in training only) is scored
on all 1,319 test questions and on the same 669. References on the same rows: paper SPACE (soft) and
argument SFT (text). Reference programs are used only to select the 669 rows; the metric reads `correct`.
    uv run python scripts/controls/gsm8k_operation_order.py OUT_DIR
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORACLE = Path('records/gsm8k/oracle_programs/eval_oracle_programs.jsonl')
ARM = {
    ('clamp', 'qwen'): 'runs/gsm8k/qwen/controls/operation_order_clamp',
    ('clamp', 'gemma'): 'runs/gsm8k/gemma/controls/operation_order_clamp',
    ('ce', 'qwen'): 'runs/gsm8k/qwen/controls/operation_order_ce',
    ('ce', 'gemma'): 'runs/gsm8k/gemma/controls/operation_order_ce',
}
REFERENCE = {
    'SPACE (paper)': ({'qwen': 'runs/gsm8k/qwen/eval/space/step_0000512', 'gemma': 'runs/gsm8k/gemma/eval/space/step_0000512'}, 'soft'),
    'argument SFT (paper)': ({'qwen': 'runs/gsm8k/qwen/eval/sft/step_0000512', 'gemma': 'runs/gsm8k/gemma/eval/sft/step_0000512'}, 'text'),
}


def rows(run, readout):
    hits = sorted(Path(run).glob('**/test.scored.jsonl'))
    if len(hits) != 1:
        raise SystemExit(f'{run}: {len(hits)} test.scored.jsonl files')
    return hits[0], {r['id']: r for r in map(json.loads, open(hits[0])) if r.get('readout') == readout}


def acc(found, ids, seed=0, draws=2000):
    """Accuracy with a 95% bootstrap interval over questions."""
    v = [int(found[i]['correct']) for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(v, k=len(v))) / len(v) for _ in range(draws))
    return {'correct': sum(v), 'n': len(v), 'acc': sum(v) / len(v), 'low': means[int(0.025 * draws)], 'high': means[int(0.975 * draws)]}


def main(out):
    oracle = {r['id'] for r in map(json.loads, open(ORACLE)) if r['split'] == 'test' and r['program']}
    result = {}
    for b in ('qwen', 'gemma'):
        ref = {name: rows(run[b], readout) for name, (run, readout) in REFERENCE.items()}
        everything = sorted(ref['SPACE (paper)'][1])
        cell = {name: {'file': str(path), 'subset': acc(found, sorted(oracle)), 'all': acc(found, everything)}
                for name, (path, found) in ref.items()}
        for arm in ('clamp', 'ce'):
            run = ARM[arm, b]
            summary = json.loads((Path(run) / 'summary.json').read_text())
            for readout in ('soft', 'commit'):
                path, found = rows(run, readout)
                entry = {'file': str(path), 'status': summary.get('status')}
                if arm == 'clamp':
                    clamped = sorted(i for i, r in found.items() if r.get('oracle_order'))
                    assert set(clamped) == oracle, (b, len(clamped))
                    entry['subset'] = acc(found, clamped)
                else:
                    assert not any('oracle_order' in r for r in found.values()), b
                    entry |= {'subset': acc(found, sorted(oracle)), 'all': acc(found, everything)}
                cell[f'{arm} {readout}'] = entry
        result[b] = cell
    out.mkdir(parents=True, exist_ok=True)
    (out / 'scores.json').write_text(json.dumps(result, indent=1))
    for b, cell in result.items():
        for name, e in cell.items():
            s = e['subset']
            line = f"{b:5s} {name:22s} 669: {s['correct']:4d}/{s['n']} = {s['acc']:.3f} [{s['low']:.3f}, {s['high']:.3f}]"
            if 'all' in e:
                line += f"   1,319: {e['all']['acc']:.3f}"
            print(line)


if __name__ == '__main__':
    main(Path(sys.argv[1]))

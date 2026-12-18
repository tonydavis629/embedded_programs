"""Soft vs Commit vs Legal MAP on CLUTRR checkpoints trained with spread beliefs.

For each run directory, restore one checkpoint, read test edge beliefs, and score three readouts
of the same beliefs, optionally with a test-time uniform floor mixed into the beliefs. Reference
answers only score outputs.

    uv run python scripts/controls/clutrr_readouts.py OUT.json --step 2048 --device cuda:0 RUN_DIR...
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from embedded_programs.evaluation.paper_study.backends import build_backend
from embedded_programs.evaluation.readout_diagnostics import ClutrrChart
from embedded_programs.clutrr.data import load_split
from embedded_programs.clutrr.reader import edge_readings


@torch.no_grad()
def read_beliefs(run_dir, step, device):
    cfg = json.loads((Path(run_dir) / 'run.json').read_text())['config'] | {'device': device}
    backend = build_backend(cfg)
    backend.restore(Path(run_dir) / 'checkpoints' / f'step_{step:07d}')
    backend.model.eval()
    rows = load_split('gen_train234_test2to10', 'test')
    beliefs = []
    for i in range(0, len(rows), 16):
        padded, lengths, _ = edge_readings(backend.model, rows[i:i + 16], cfg, device)
        beliefs += [b[:n].double().cpu() for b, n in zip(padded, lengths.tolist())]
    return cfg, rows, beliefs, backend.executor.double().cpu()


def score(rows, beliefs, executor, chart, floor):
    relations, out = chart.relations, {}
    for split, keep in (('ID', lambda n: n <= 4), ('OOD', lambda n: n > 4)):
        acc = {k: [] for k in ('soft', 'commit', 'legal_map', 'max_law')}
        brier = {k: [] for k in acc}
        top, disagree = [], []
        for row, b in zip(rows, beliefs):
            if not keep(len(b)):
                continue
            q = (1 - floor) * b + floor / b.shape[-1]
            law = executor(q[None])[0].numpy()
            labeling = chart.legal_map(q.numpy())
            preds = {'soft': int(law.argmax()), 'commit': chart.answer(q.numpy().argmax(-1)),
                     'legal_map': chart.answer(labeling) if labeling else None}
            max_law = chart.max_law(q.numpy())
            preds['max_law'] = int(max_law.argmax()) if max_law.sum() else None
            laws = {'soft': law, 'max_law': max_law}
            gold = relations.index(row.target)
            for k, p in preds.items():
                acc[k].append(p == gold)
                forecast = laws[k] if k in laws else np.eye(len(relations))[p] if p is not None else np.zeros(len(relations))
                brier[k].append(float(((forecast - np.eye(len(relations))[gold]) ** 2).sum()))
            top += q.max(-1).values.tolist()
            disagree.append((preds['soft'] != preds['legal_map'], preds['soft'] == gold, preds['legal_map'] == gold))
        d = [x for x in disagree if x[0]]
        out[split] = {'n': len(acc['soft']),
                      'acc': {k: float(np.mean(v)) for k, v in acc.items()},
                      'brier': {k: float(np.mean(v)) for k, v in brier.items()},
                      'soft_ne_legal_map': len(d), 'soft_right_there': sum(x[1] for x in d),
                      'legal_map_right_there': sum(x[2] for x in d),
                      'median_top_prob': float(np.median(top)), 'share_top_below_0p9': float(np.mean(np.array(top) < .9))}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('runs', nargs='+')
    parser.add_argument('--step', type=int, default=2048)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--test_floors', type=float, nargs='+', default=[0., .05, .2])
    args = parser.parse_args()
    results = json.loads(args.out.read_text()) if args.out.exists() else {}
    for run in args.runs:
        cfg, rows, beliefs, executor = read_beliefs(run, args.step, args.device)
        chart = ClutrrChart(executor.algebra)
        knobs = {k: cfg.get(k, 0.) for k in ('edge_entropy_weight', 'belief_floor')}
        results[Path(run).name] = {'step': args.step, 'train': knobs,
                                   'test_floor': {str(f): score(rows, beliefs, executor, chart, f) for f in args.test_floors}}
        r = results[Path(run).name]['test_floor']['0.0']['OOD']
        print(Path(run).name, knobs, 'OOD acc', r['acc'], 'brier', r['brier'], flush=True)
        args.out.write_text(json.dumps(results, indent=1))


if __name__ == '__main__':
    main()

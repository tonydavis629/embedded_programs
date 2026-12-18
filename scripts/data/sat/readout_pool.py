"""Separate SAT public prompts from annotations before fixed-checkpoint beam sweeps."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from embedded_programs.evaluation.paper_study.data import digest, file_digest, read_jsonl, write_jsonl, write_task


def public(row):
    return {key: row['raw'].get(key) for key in ('scenario', 'variable_mapping', 'conditions', 'question')}


def prepare(cfg):
    out = Path(cfg['output_dir'])
    if (out / 'sat/manifest.json').exists():
        raise ValueError('SAT readout manifest already frozen')
    test = read_jsonl(cfg['test'])[:cfg['test_count']]
    expected = [r['id'] for r in test]
    historical = []
    for source in cfg['historical_evaluations']:
        saved = json.loads(Path(source).read_text())
        if [r['id'] for r in saved['rows']] != expected:
            raise ValueError('historical SAT readouts used a different ordered test pool')
        # Replay needs only the earlier predictions, never their reference answers
        # or correctness. Freeze this public artifact at the data boundary.
        predictions = [{'id': r['id'], 'readout': mode, 'pred': r[f'{old}_pred'], 'conf': r[f'{old}_conf']}
            for r in saved['rows'] for old, mode in (('marginal', 'soft'), ('argmax', 'commit'))]
        historical.append({'source': source, 'config': saved['config'],
            'predictions': write_jsonl(out / 'historical' / f'{Path(source).stem}.predictions.jsonl', predictions)})
    development = sorted(read_jsonl(cfg['development']), key=lambda r: digest(r['id']))[:cfg['development_count']]
    train_ids, train_inputs = set(), set()
    with Path(cfg['training']).open() as handle:
        for line in handle:
            row = json.loads(line)
            train_ids.add(row['id'])
            train_inputs.add(digest(public(row)))
    splits = {}
    for split, rows in (('validation', development), ('test', test)):
        if {r['id'] for r in rows} & train_ids or {digest(public(r)) for r in rows} & train_inputs:
            raise ValueError('historical train and readout inputs overlap')
        splits[split] = []
        for row in rows:
            inputs = public(row)
            count = len(inputs['conditions'])
            splits[split].append({'id': row['id'], 'input': inputs, 'answer': row['satisfiable'], 'arguments': {},
                'metadata': {'group': 'sat:' + digest(inputs), 'condition_count': count,
                    'length_bucket': 'short' if count <= 12 else 'medium' if count <= 35 else 'long'}})
    manifest = write_task(out, 'sat', splits, {'config': cfg, 'historical_order_preserved': True,
        'training_input_overlap': 0, 'evaluation_programs_exported': False,
        'development_role': 'confidence fit only; may have been used by historical checkpoint selection',
        'historical_predictions': historical,
        'sources': {p: file_digest(p) for p in [cfg['test'], cfg['training'], cfg['development'], *cfg['historical_evaluations']]}})
    print(json.dumps({s: {'n': v['n'], 'groups': v['groups']} for s, v in manifest['splits'].items()}, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    prepare(json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())})

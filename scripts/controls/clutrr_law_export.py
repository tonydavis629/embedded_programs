"""Export CLUTRR conditional laws and their legal mass on frozen public IDs."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from embedded_programs.evaluation.paper_study.backends import build_backend
from embedded_programs.evaluation.paper_study.base_identity import verify_config
from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl, write_jsonl


def run(config_path):
    cfg = json.loads(Path(config_path).read_text())
    output = Path(cfg['output_dir']); output.mkdir(parents=True, exist_ok=True)
    source = Path(cfg['source_summary'])
    if file_digest(source) != cfg['source_sha256']:
        raise ValueError('frozen source summary changed')
    summary = json.loads(source.read_text())
    training = summary['training_config']
    if training['task'] != 'clutrr' or training['method'] != 'SPACE' or training['backbone'] != cfg['backbone']:
        raise ValueError('wrong frozen model')
    entries = [e for e in summary['evaluations'] if e['checkpoint']['examples'] == cfg['examples']]
    if len(entries) != 1:
        raise ValueError('ambiguous checkpoint')
    checkpoint = entries[0]['checkpoint']['path']
    if file_digest(Path(checkpoint) / 'trainable.pt') != entries[0]['weights_sha256']:
        raise ValueError('frozen trainable weights changed')
    inputs = Path(cfg['inputs']['path'])
    if file_digest(inputs) != cfg['inputs']['sha256']:
        raise ValueError('public input selection changed')
    rows = read_jsonl(inputs)
    if len(rows) != cfg['n_questions']:
        raise ValueError('unexpected question count')
    torch.set_num_threads(cfg['cpu_threads'])
    evaluation = training | {'device': cfg['device'], 'eval_batch': cfg['eval_batch'],
                             'base_identity': cfg['base_identity']}
    verify_config(evaluation)
    backend = build_backend(evaluation)
    backend.restore(checkpoint)
    predictions = []
    for start in range(0, len(rows), cfg['eval_batch']):
        predictions.extend(backend.predict(rows[start:start + cfg['eval_batch']]))
        if (start // cfg['eval_batch']) % 4 == 3:
            print(json.dumps({'backbone': cfg['backbone'], 'questions': start + cfg['eval_batch']}), flush=True)
    if len(predictions) != 2 * len(rows) or any('legal_mass' not in r for r in predictions):
        raise ValueError('missing legal-mass readouts')
    descriptor = write_jsonl(output / 'predictions.jsonl', predictions)
    (output / 'summary.json').write_text(json.dumps({'config': str(config_path),
        'source_summary': str(source), 'source_sha256': cfg['source_sha256'],
        'base_identity': cfg['base_identity'],
        'checkpoint': checkpoint, 'weights_sha256': entries[0]['weights_sha256'],
        'inputs': cfg['inputs'], 'n_questions': len(rows), 'predictions': descriptor}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    run(parser.parse_args().config)

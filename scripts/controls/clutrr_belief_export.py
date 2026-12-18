"""Freeze CLUTRR edge beliefs on public questions before any scoring."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from embedded_programs.evaluation.paper_study.backends import build_backend, kinship_row
from embedded_programs.evaluation.paper_study.base_identity import verify_config
from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl, write_jsonl
from embedded_programs.clutrr.reader import edge_readings


def run(config_path):
    cfg = json.loads(Path(config_path).read_text())
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    source = Path(cfg['source_summary'])
    if file_digest(source) != cfg['source_sha256']:
        raise ValueError('frozen evaluation source changed')
    summary = json.loads(source.read_text())
    training = summary['training_config']
    if (training['task'], training['method'], training['backbone']) != ('clutrr', 'SPACE', cfg['backbone']):
        raise ValueError('wrong frozen model')
    entries = [e for e in summary['evaluations'] if e['checkpoint']['examples'] == cfg['examples']]
    if len(entries) != 1:
        raise ValueError('ambiguous checkpoint')
    checkpoint = entries[0]['checkpoint']['path']
    if file_digest(Path(checkpoint) / 'trainable.pt') != entries[0]['weights_sha256']:
        raise ValueError('frozen weights changed')
    inputs = Path(cfg['inputs']['path'])
    if file_digest(inputs) != cfg['inputs']['sha256']:
        raise ValueError('public question selection changed')
    rows = read_jsonl(inputs)
    if len(rows) != cfg['n_questions']:
        raise ValueError('question count changed')
    torch.set_num_threads(cfg['cpu_threads'])
    evaluation = training | {'device': cfg['device'], 'base_identity': cfg['base_identity'],
                             'eval_batch': cfg['eval_batch']}
    verify_config(evaluation)
    backend = build_backend(evaluation)
    backend.restore(checkpoint)
    backend.model.eval()
    partial = out / 'beliefs.partial.jsonl'
    existing = read_jsonl(partial) if partial.exists() else []
    if [r['id'] for r in existing] != [r['id'] for r in rows[:len(existing)]] \
            or len(existing) % cfg['eval_batch']:
        raise ValueError('partial belief export does not match frozen batch order')
    with torch.no_grad(), partial.open('a') as handle:
        for start in range(len(existing), len(rows), cfg['eval_batch']):
            batch = rows[start:start + cfg['eval_batch']]
            beliefs, lengths, _ = edge_readings(backend.model,
                [kinship_row(r) for r in batch], evaluation, cfg['device'])
            for public, belief, length in zip(batch, beliefs.cpu(), lengths.cpu(), strict=True):
                handle.write(json.dumps({'id': public['id'], 'group': public['metadata']['group'],
                    'length': int(length), 'edge_beliefs': belief[:int(length)].tolist()}) + '\n')
            handle.flush()
            print(json.dumps({'backbone': cfg['backbone'], 'questions': min(start + len(batch), len(rows))}),
                  flush=True)
    complete = read_jsonl(partial)
    if len(complete) != len(rows):
        raise ValueError('incomplete belief export')
    descriptor = write_jsonl(out / 'beliefs.jsonl', complete)
    (out / 'summary.json').write_text(json.dumps({'config': str(config_path),
        'source_summary': str(source), 'source_sha256': cfg['source_sha256'],
        'base_identity': cfg['base_identity'], 'checkpoint': checkpoint,
        'weights_sha256': entries[0]['weights_sha256'], 'inputs': cfg['inputs'],
        'n_questions': len(rows), 'beliefs': descriptor}, indent=2) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    run(parser.parse_args().config)

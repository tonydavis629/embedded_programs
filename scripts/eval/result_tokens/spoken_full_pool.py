"""Expand a frozen spoken sample to its full public pool, verifying reuse first."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from embedded_programs.result_tokens.end_to_end import (sample_public_rows, replay_differences, merge_generations)
from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.result_tokens.data import read_jsonl
from scripts.eval.result_tokens.end_to_end import main as evaluate, dump
from scripts.eval.result_tokens.adherence import adherence_metrics


def verified_archive(plan):
    """A newly fitted reader/speaker pair starts from scratch when no archive is declared."""
    source = plan.get('source_summary')
    if source is None:
        return [], None, None
    if file_digest(source['path']) != source['sha256']:
        raise ValueError('archived sample summary changed')
    previous = json.loads(Path(source['path']).read_text())
    cfg = plan['evaluation']
    for key in ('task', 'backbone', 'max_new_tokens', 'evaluation_split'):
        if cfg[key] != previous['config'][key]:
            raise ValueError(f'sample reuse setting differs: {key}')
    for key in ('reader_artifact', 'selection'):
        field = 'sha256' if key == 'reader_artifact' else 'speaker_sha256'
        if cfg[key][field] != previous['config'][key][field]:
            raise ValueError(f'sample reuse frozen weights differ: {key}')
    frozen = previous['metrics']['frozen_generations']
    if file_digest(frozen['path']) != frozen['sha256']:
        raise ValueError('archived generations changed')
    return read_jsonl(frozen['path']), source, frozen


def run(plan):
    old, source, frozen = verified_archive(plan)
    cfg = plan['evaluation']
    manifest = json.loads(Path(cfg['manifest']).read_text())
    public = manifest['splits'][cfg['evaluation_split']]['inputs']
    if file_digest(public['path']) != public['sha256']:
        raise ValueError('full public pool changed')
    pool = read_jsonl(public['path'])
    ids = [r['id'] for r in sample_public_rows(pool, examples=len(pool), seed=cfg['seed'])]
    if len(ids) != plan['expected_n'] or len(set(ids)) != len(ids):
        raise ValueError('unexpected full-pool size')
    if len({r['id'] for r in old}) != len(old) or not {r['id'] for r in old} <= set(ids):
        raise ValueError('old sample is not a unique subset of the full pool')
    root = Path(plan['output_dir']); root.mkdir(parents=True, exist_ok=True)
    config_dir = Path(plan['config_dir']); config_dir.mkdir(parents=True, exist_ok=True)

    def execute(name, wanted):
        dest = root / name
        dest.mkdir(exist_ok=True)
        sample = dest/'ids.json'; dump(sample, {'ids': wanted})
        c = cfg | {'examples':len(wanted), 'row_ids':wanted, 'output_dir':str(dest),
                   'sample_artifact':{'path':str(sample), 'sha256':file_digest(sample)}}
        path = config_dir/f"{plan['timestamp']}_spoken_full_pool_{cfg['task']}_{cfg['backbone']}_{name}.json"
        c['config_path'] = str(path.resolve()); dump(path, c)
        if not (dest/'summary.json').exists():
            evaluate(c)
        summary = json.loads((dest/'summary.json').read_text())
        receipt = summary['metrics']['frozen_generations']
        if file_digest(receipt['path']) != receipt['sha256']:
            raise ValueError('completed generation changed')
        rows = read_jsonl(receipt['path'])
        if [r['id'] for r in rows] != wanted:
            raise ValueError('completed generation has different IDs')
        if summary['selection']['speaker_sha256'] != cfg['selection']['speaker_sha256']:
            raise ValueError('completed generation has different speaker')
        return rows, summary

    # Deterministic input-only choice: first 50 archived rows in the fixed hash order.
    replay_ids = [i for i in ids if i in {r['id'] for r in old}][:50]
    replay, replay_summary = (execute('replay50', replay_ids) if replay_ids else
                              ([], {'generation_seconds':0}))
    differences = replay_differences(old, replay)
    reused = old if not differences else []
    reuse = {'checked_n':len(replay), 'difference_ids':differences,
             'comparison':'exact generated text, program answer, emitted-result state',
             'reused_n':len(reused), 'source_summary':source, 'source_generations':frozen,
             'policy':'If any replay differs, regenerate the entire pool; never patch by reference answers.'}
    dump(root/'reuse_verification.json', reuse)
    todo = [i for i in ids if i not in {r['id'] for r in reused}]
    print(json.dumps({'full_n':len(ids), 'reused_n':len(reused), 'remaining_n':len(todo)}), flush=True)
    fresh, fresh_summary = execute('remaining', todo)
    records = merge_generations(ids, reused, fresh)
    dest = root/'full';dest.mkdir(exist_ok=True)
    stream = dest/'generations.jsonl'
    if (dest/'generation_receipt.json').exists():
        receipt=json.loads((dest/'generation_receipt.json').read_text())
        if file_digest(stream)!=receipt['artifact']['sha256']:raise ValueError('full generation changed')
    else:
        with stream.open('w') as f:
            for row in records:f.write(json.dumps(row)+'\n')
        dump(dest/'generation_receipt.json', {'artifact':{'path':str(stream),'sha256':file_digest(stream)},
            'selection':cfg['selection'], 'metrics':adherence_metrics(records,cfg['task']),
            'seconds':replay_summary['generation_seconds']+fresh_summary['generation_seconds'],
            'reuse':reuse, 'completed_at_utc':datetime.now(timezone.utc).isoformat()})
    _, full_summary = execute('full', ids)  # Only the separate frozen-record CPU audit runs here.
    dump(root/'summary.json', full_summary)  # Completion marker for the shared GPU queue.
    print('FULL POOL COMPLETE', str(dest/'summary.json'), flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('config',type=Path)
    run(json.loads(parser.parse_args().config.read_text()))

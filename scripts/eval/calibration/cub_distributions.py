"""Recover CUB distributions with a CPU cached-feature head replay, never an LLM rerun."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch

from embedded_programs.evaluation.checkpoints import compare_replay
from embedded_programs.cub.readout import load_reader
from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from scripts.eval.cub_cached import verified
from scripts.controls.cub_frozen_reader import predict


def run(cfg):
    started = time.monotonic()
    torch.set_num_threads(cfg['cpu_threads'])
    out = Path(cfg['output_dir'])
    result = {'config': cfg, 'sources': []}
    for source in cfg['sources']:
        summary_path = Path(source['summary'])
        summary = json.loads(summary_path.read_text())
        training = json.loads(verified(summary['training_summary']).read_text())
        train_cfg = training['config']
        checkpoint = verified(summary['checkpoint'])
        manifest_path = verified({'path': train_cfg['manifest'], 'sha256': training['manifest_sha256']})
        manifest = json.loads(manifest_path.read_text())
        features = json.loads(verified({'path': train_cfg['feature_summary'],
                                       'sha256': training['feature_summary_sha256']}).read_text())
        for descriptor in summary['config']['database_identity']:
            verified(descriptor)
        record = {'backbone': source['backbone'], 'summary': source['summary'],
                  'summary_sha256': file_digest(summary_path), 'checkpoint': summary['checkpoint'], 'replay': {}}
        evaluation = train_cfg | {'device': 'cpu', 'eval_batch': summary['config']['eval_batch'],
                                  'save_distributions': True}
        reader = None
        for split in ('validation', 'test'):
            rows = load_inputs(manifest, split)
            cache = torch.load(verified(features['features'][split]), map_location='cpu', mmap=True, weights_only=True)
            if set(cache) != {'hidden', 'mask', 'image_ids'}:
                raise ValueError('feature cache must contain public inputs only')
            if cache['image_ids'].tolist() != [r['input']['image_id'] for r in rows]:
                raise ValueError('feature order differs from input pool')
            if reader is None:
                reader = load_reader(checkpoint, database_root=train_cfg['database_root'],
                    hidden_size=cache['hidden'].shape[-1], device='cpu')
            predicted = predict(reader, cache, rows, cfg=evaluation)
            archived = read_jsonl(verified(summary[split]['predictions']))
            replay = compare_replay(archived, predicted)
            record['replay'][split] = replay
            if replay['changed_answers'] or replay['max_absolute_confidence_change'] > 1e-3:
                raise ValueError('cached head replay changed predictions; do not score')
            print(json.dumps({'backbone': source['backbone'], 'split': split, 'replay': replay}), flush=True)
            if split == 'test':
                folder = out / source['backbone']
                record['predictions'] = write_jsonl(folder / 'test.predictions.jsonl', predicted)
                support = list(range(len(predicted[0]['probs'])))
                scored = score_frozen(record['predictions']['path'], manifest['splits'][split]['answers']['path'],
                                      task='cub', answer_support=support)
                statistics = [{k: r[k] for k in ('id', 'readout', 'correct', 'observed_probability')} for r in scored]
                record['statistics'] = write_jsonl(folder / 'distribution.scored.jsonl', statistics)
            del cache
        result['sources'].append(record)
        out.mkdir(parents=True, exist_ok=True)
        result['wall_seconds'] = time.monotonic() - started
        (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())})

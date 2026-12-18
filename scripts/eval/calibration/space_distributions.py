"""Export complete numeric SPACE answer laws with one public-input inference pass."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch

from embedded_programs.evaluation.paper_study.backends import build_backend
from embedded_programs.evaluation.checkpoints import compare_replay
from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from embedded_programs.evaluation.paper_study.answer_marginal import entry_for, loss_summary


def run_source(source, cfg, output):
    """Replay fixed weights, save predictions, then export scorer sufficient statistics."""
    began = time.monotonic()
    output.mkdir(parents=True, exist_ok=True)
    summary = json.loads(Path(source['summary']).read_text())
    entry = entry_for(summary, source.get('examples'))
    training = dict(summary['training_config'], device=cfg['device'], save_distributions=True)
    manifest = json.loads(Path(training['manifest']).read_text())
    checkpoint = entry['checkpoint']['path']
    weights_hash = file_digest(Path(checkpoint) / 'trainable.pt')
    if weights_hash != entry['weights_sha256']:
        raise ValueError('checkpoint weights changed')
    torch.manual_seed(training['seed'])
    print(f"loading {source['task']} {source['backbone']}", flush=True)
    backend = build_backend(training)
    backend.restore(checkpoint)
    backend.model.eval()
    backend.model.requires_grad_(False)
    rows = load_inputs(manifest, cfg['split'])
    predictions = []
    batch = training['eval_batch']
    for offset in range(0, len(rows), batch):
        predictions.extend(backend.predict(rows[offset:offset + batch]))
        if offset % (16 * batch) == 0:
            print(f"{source['task']} {source['backbone']}: {min(offset + batch, len(rows))}/{len(rows)} "
                  f"in {time.monotonic() - began:.1f}s", flush=True)
    frozen = write_jsonl(output / 'test.predictions.jsonl', predictions)
    archived = entry['splits'][cfg['split']]['predictions']
    if file_digest(archived['path']) != archived['sha256']:
        raise ValueError('archived predictions changed')
    replay = compare_replay(read_jsonl(archived['path']), predictions)
    print(f"replay {source['task']} {source['backbone']}: {replay}", flush=True)
    mass_errors = [abs(sum(r['probs']) + r.get('failure_p', 0.) - 1.) for r in predictions]
    if max(mass_errors) > 1e-4:
        raise ValueError(f'export is not a complete law: maximum mass error {max(mass_errors)}')
    scored = score_frozen(frozen['path'], manifest['splits'][cfg['split']]['answers']['path'], task=source['task'])
    statistics = [{k: r[k] for k in ('id', 'readout', 'correct', 'observed_probability')} for r in scored]
    descriptor = write_jsonl(output / 'distribution.scored.jsonl', statistics)
    result = {'source': source, 'training_config': training, 'checkpoint': entry['checkpoint'],
              'weights_sha256': weights_hash, 'summary_sha256': file_digest(source['summary']),
              'predictions': frozen, 'statistics': descriptor, 'replay': replay,
              'reproduces_archived_predictions': replay['changed_answers'] == 0 and
                  replay['max_absolute_confidence_change'] <= cfg['confidence_tolerance'],
              'max_total_mass_error': max(mass_errors), 'metrics': {}, 'seconds': time.monotonic() - began}
    for mode in ('soft', 'commit'):
        part = [r for r in scored if r['readout'] == mode]
        result['metrics'][mode] = {'n': len(part), 'accuracy': sum(r['correct'] for r in part) / len(part),
            **loss_summary([r['observed_probability'] for r in part], cfg['clips'])}
    (output / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    del backend
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    torch.set_num_threads(cfg['cpu_threads'])
    out = Path(cfg['output_dir'])
    result = {'config': cfg, 'config_path': str(Path(args.config).resolve()), 'sources': []}
    for source in cfg['sources']:
        output = out / (source['task'] + '_' + source['backbone'])
        saved = output / 'summary.json'
        result['sources'].append(json.loads(saved.read_text()) if saved.exists() else run_source(source, cfg, output))
        (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps([{'task': r['source']['task'], 'backbone': r['source']['backbone'],
                       'metrics': r['metrics']} for r in result['sources']], indent=2), flush=True)


if __name__ == '__main__':
    main()

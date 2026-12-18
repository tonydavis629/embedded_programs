"""Measure full-backbone language retention for explicitly selected paper checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from embedded_programs.evaluation.language_retention import corpus_texts, encode_corpus, evaluate, load_checkpoint


def run(cfg):
    torch.set_num_threads(cfg['cpu_threads'])
    torch.manual_seed(cfg['seed'])
    corpus = json.loads(Path(cfg['data_config']).read_text())
    texts = corpus_texts(corpus, 'validation')
    output = Path(cfg['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    result = {'config': cfg, 'data_config': corpus, 'stage': 'before_readback_training',
              'measurement': 'ordinary full-backbone text continuation; no task result requested',
              'corpus_sha256': hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
              'paragraphs': len(texts), 'entries': [], 'status': 'running'}
    for entry in cfg['entries']:
        began = time.monotonic()
        print(json.dumps({'loading': entry['name']}), flush=True)
        model, tokenizer, evidence = load_checkpoint(entry, cfg['device'])
        examples = encode_corpus(tokenizer, texts, corpus['max_length'])
        metric = evaluate(model, tokenizer, examples, batch_size=cfg['batch_size'], device=cfg['device'])
        measured = {'name': entry['name'], 'task': entry['task'], 'family': entry['family'],
                    **metric, 'checkpoint': evidence, 'bos_token_id': tokenizer.bos_token_id,
                    'first_token_id': examples[0][0], 'seconds': time.monotonic()-began,
                    'additional_training_required': metric['perplexity'] > cfg['threshold']}
        result['entries'].append(measured)
        (output / 'retention.json').write_text(json.dumps(result, indent=2))
        print(json.dumps(measured), flush=True)
        del model
        torch.cuda.empty_cache()
    result['status'] = 'complete'
    (output / 'retention.json').write_text(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())})

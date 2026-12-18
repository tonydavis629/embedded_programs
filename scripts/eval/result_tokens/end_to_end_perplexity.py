"""WikiText paragraph losses and CIs for a frozen, validation-selected SPACE speaker."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch

from embedded_programs.evaluation.language_retention import corpus_texts, encode_corpus, paragraph_losses, paragraph_perplexity
from embedded_programs.result_tokens.checkpoints import load_trained_readback
from embedded_programs.evaluation.paper_study.data import file_digest, write_jsonl
from embedded_programs.evaluation.paper_study.base_identity import verify
from embedded_programs.core.lm_family import MODEL_PATHS
from scripts.controls.common import atomic_json


def run(cfg):
    started = time.monotonic()
    torch.set_num_threads(cfg['cpu_threads'])
    selected = cfg['selection']
    for path, expected in [(Path(selected['run'])/'readback.pt', selected['speaker_sha256']),
                           (selected['validation_artifact'], selected['validation_sha256']),
                           (cfg['reader_artifact']['path'], cfg['reader_artifact']['sha256'])]:
        if file_digest(path) != expected:
            raise ValueError(f'frozen artifact changed: {path}')
    identity = verify(cfg['base_identity'], cfg.get('base_path', MODEL_PATHS[cfg['backbone']]))
    if identity['content_sha256'] != cfg['base_content_sha256']:
        raise ValueError('base content differs from the published checkpoint')
    model, tokenizer, _, training_cfg = load_trained_readback(selected['run'], device=cfg['device'])
    entry = training_cfg['entry']
    if file_digest(entry.get('checkpoint') or entry['feature_checkpoint']) != cfg['reader_artifact']['sha256']:
        raise ValueError('selected speaker uses a different reader')
    corpus = json.loads(Path(cfg['data_config']).read_text())
    baseline = json.loads(Path(cfg['baseline_summary']).read_text())
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    result = {'config':cfg, 'status':'running', 'selection':selected, 'reader_artifact':cfg['reader_artifact'],
              'base_identity':identity, 'data_config':corpus, 'splits':{}}
    for split in ('validation', 'test'):
        texts = corpus_texts(corpus, split)
        digest = hashlib.sha256(json.dumps(texts).encode()).hexdigest()
        if digest != baseline['splits'][split]['corpus_sha256']:
            raise ValueError('SPACE and R5 must score the identical raw paragraphs')
        examples = encode_corpus(tokenizer, texts, corpus['max_length'])
        # Ordinary text exercises the deployed backbone and both LoRAs without
        # requesting a task result, exactly as in the appendix protocol.
        rows = paragraph_losses(model, examples, pad_id=tokenizer.pad_token_id,
                                batch_size=cfg['batch_size'], device=cfg['device'])
        rows = [{'id':f'{split}:{i}', **row} for i, row in enumerate(rows)]
        artifact = write_jsonl(out/f'{split}.paragraph_nll.jsonl', rows)
        result['splits'][split] = paragraph_perplexity(rows, n_boot=cfg['n_boot'], seed=cfg['bootstrap_seed']) | {
            'paragraphs':artifact, 'corpus_sha256':digest}
        atomic_json(out/'partial.json', result)
    result.update(status='complete', seconds=time.monotonic()-started,
        source_sha256={str(p):file_digest(p) for p in [Path(__file__),
            Path('embedded_programs/evaluation/language_retention.py'),
            Path('embedded_programs/result_tokens/checkpoints.py')]})
    atomic_json(out/'summary.json', result)
    print(json.dumps(result['splits']), flush=True)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('config', type=Path)
    args=parser.parse_args()
    run(json.loads(args.config.read_text()) | {'config_path':str(args.config.resolve())})

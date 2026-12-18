"""R5: pretrained WikiText perplexity using the reader/speaker paragraph protocol."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch

from embedded_programs.evaluation.language_retention import (
    corpus_texts, encode_corpus, load_checkpoint, paragraph_losses, paragraph_perplexity)
from embedded_programs.evaluation.paper_study.data import file_digest, write_jsonl
from scripts.controls.common import atomic_json, append_result


@torch.no_grad()
def run(cfg):
    start = time.monotonic()
    torch.set_num_threads(cfg['cpu_threads'])
    torch.manual_seed(cfg['seed'])
    corpus = json.loads(Path(cfg['data_config']).read_text())
    model, tokenizer, evidence = load_checkpoint(cfg['entry'], cfg['device'])
    result = {'config': cfg, 'status': 'running', 'checkpoint': evidence,
              'data_config': corpus, 'splits': {}}
    out = Path(cfg['output_dir'])
    for split in ('validation', 'test'):
        texts = corpus_texts(corpus, split)
        examples = encode_corpus(tokenizer, texts, corpus['max_length'])
        rows = paragraph_losses(model, examples, pad_id=tokenizer.pad_token_id,
                                batch_size=cfg['batch_size'], device=cfg['device'])
        rows = [{'id':f'{split}:{i}', **row} for i, row in enumerate(rows)]
        entry = write_jsonl(out / f'{split}.paragraph_nll.jsonl', rows)
        result['splits'][split] = {
            **paragraph_perplexity(rows, n_boot=cfg['n_boot'], seed=cfg['bootstrap_seed']),
            'paragraphs': entry,
            'corpus_sha256': hashlib.sha256(json.dumps(texts).encode()).hexdigest()}
        atomic_json(out / 'partial.json', result)
        print(json.dumps(result['splits'][split]), flush=True)
    result.update(status='complete', seconds=time.monotonic()-start,
                  source_sha256=file_digest(__file__))
    atomic_json(out / 'summary.json', result)
    lines = [f"{cfg['entry']['name']} pretrained, no LoRA or task adapter:"]
    for split, r in result['splits'].items():
        lines.append(f"{split} PPL {r['perplexity']:.4f} (paragraph bootstrap 95% CI "
                     f"[{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}]), {r['scored_tokens']} tokens.")
    lines.append('Paired checkpoint-difference CI is not estimable from the historical aggregate-only perplexities; per-paragraph losses are saved for paired comparisons. No model selection used test paragraphs.')
    append_result(cfg, ' '.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    run(cfg)

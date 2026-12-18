"""8-draw multiclass Brier of CLUTRR text GRPO checkpoints, with and without legal sampling.

For each cohort of a constrained-decoding config (`paper_constrained_decoding.py`), reload the equal-data
checkpoint and draw K independent temperature-1 calls per test story, either unconstrained or under the
`grammar_legal` call grammar (`call_grammar.SampledCallConstraint`). The answer law is the empirical draw
frequency, an invalid call is the failure outcome, and the score is the unbiased K-draw estimator
(`answer_marginal.sample_brier`). SPACE Soft is scored from its complete answer law on the same stories.
Reference answers enter only `score_frozen`, after every draw is written.

    uv run python scripts/controls/grpo_legal_sampling_brier.py CONFIG --cohort NAME --device cuda:0   # GPU
    uv run python scripts/controls/grpo_legal_sampling_brier.py CONFIG --analyze                       # CPU
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from embedded_programs.evaluation.paper_study.answer_marginal import distribution_brier, sample_brier, sample_counts
from embedded_programs.evaluation.paper_study.backends import build_backend
from embedded_programs.evaluation.paper_study.call_grammar import (
    FORMATS, SampledCallConstraint, clutrr_alphabet, clutrr_row_grammar)
from embedded_programs.evaluation.checkpoints import evaluation_pool
from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from embedded_programs.evaluation.stats import cluster_bootstrap_ci
from embedded_programs.clutrr.algebra import KinshipAlgebra
from embedded_programs.training.grpo_text import generate
from scripts.controls.constrained_decoding import source

VARIANTS = ('unconstrained', 'grammar_legal')


def draw(cfg, cohort):
    out = Path(cfg['output_dir']) / cohort['name'] / 'sampled_brier'
    summary, entry, _ = source(cohort['evaluation'])
    training = summary['training_config']
    torch.manual_seed(cfg['seed'])
    backend = build_backend(training | {'device': cohort['device']})
    path = Path(entry['checkpoint']['path'])
    if file_digest(path / 'trainable.pt') != entry['weights_sha256']:
        raise ValueError('checkpoint differs from the published evaluation')
    backend.restore(path)
    backend.model.eval()
    manifest = json.loads(Path(training['manifest']).read_text())
    rows = evaluation_pool(load_inputs(manifest, 'test'), summary['config'])
    prompts = backend.prompts(rows)
    algebra = backend.task.executor().algebra
    legal = SampledCallConstraint(backend.tokenizer, backend.stops,
                                  clutrr_row_grammar(training['backbone'], algebra, legal=True),
                                  clutrr_alphabet(FORMATS[training['backbone']], algebra.edge_relations))
    jobs = [(i, prompts[i]) for i in range(len(rows)) for _ in range(cfg['draws'])]
    for variant in VARIANTS:
        constraint, calls = (legal if variant == 'grammar_legal' else None), [[] for _ in rows]
        for offset in range(0, len(jobs), cfg['batch']):
            part = jobs[offset:offset + cfg['batch']]
            if constraint is not None:
                constraint.bind([rows[i] for i, _ in part], [p for _, p in part])
            completions = generate(backend.model, backend.tokenizer, [p for _, p in part], max_new=backend.cfg['max_new'],
                                   batch=len(part), device=backend.device, sample=True, temperature=1.,
                                   include_eos=True, stop_strings=backend.cfg['stop_strings'], constraint=constraint)
            for (i, _), pred in zip(part, backend.execute_many([rows[i] for i, _ in part], completions)):
                calls[i].append(pred)
            print(json.dumps({'cohort': cohort['name'], 'variant': variant, 'draws': offset + len(part), 'of': len(jobs)}), flush=True)
        predicted = write_jsonl(out / f'{variant}.counts.predictions.jsonl',
                                [{'id': r['id'], 'length': r['metadata']['length'], 'group': r['metadata']['group'],
                                  **sample_counts(c)} for r, c in zip(rows, calls)])
        write_jsonl(out / f'{variant}.counts.scored.jsonl',
                    score_frozen(predicted['path'], manifest['splits']['test']['answers']['path'], task='clutrr'))
    dump(out / 'draws.json', {'config': cfg, 'cohort': cohort, 'checkpoint': entry['checkpoint'],
                              'weights_sha256': entry['weights_sha256']})


def analyze(cfg):
    """Brier by pool, and minus SPACE Soft on the same stories (cluster bootstrap by story group)."""
    table = {}
    for cohort in cfg['brier_cohorts']:
        space = {r['id']: r for r in score_frozen(
            write_jsonl(Path(cfg['output_dir']) / cohort['name'] / 'sampled_brier' / 'space.predictions.jsonl',
                        # Complete declared law: missing mass is the failure outcome (as in paper_clutrr_probability).
                        [r | {'failure_p': max(0., 1. - sum(r['probs']))} for r in read_jsonl(cohort['space_soft']['test'])
                         if r['readout'] == 'soft'])['path'],
            json.loads(Path(source(cohort['evaluation'])[0]['training_config']['manifest']).read_text())
            ['splits']['test']['answers']['path'], task='clutrr', answer_support=list(KinshipAlgebra().relations))}
        for variant in VARIANTS:
            rows = read_jsonl(Path(cfg['output_dir']) / cohort['name'] / 'sampled_brier' / f'{variant}.counts.scored.jsonl')
            for pool, keep in (('ID', lambda r: r['length'] < 5), ('OOD', lambda r: r['length'] >= 5)):
                kept = [r for r in rows if keep(r)]
                text = np.array([sample_brier(r) for r in kept])
                soft = np.array([distribution_brier(space[r['id']]) for r in kept])
                gap = cluster_bootstrap_ci(text, soft, [r['group'] for r in kept], n_boot=cfg['n_boot'], seed=cfg['bootstrap_seed'])
                key = f"{cohort['name']}/{variant}/{pool}"
                table[key] = {
                    'n': len(kept), 'brier': text.mean(), 'space_soft_brier': soft.mean(),
                    'minus_space': {k: gap[k] for k in ('mean', 'low', 'high')},
                    'failure_rate': np.mean([r['failure_count'] / r['sample_count'] for r in kept])}
                print(f"{cohort['name']:34s} {variant:14s} {pool:4s} Brier {text.mean():.3f} SPACE {soft.mean():.3f} "
                      f"diff {gap['mean']:+.3f} [{gap['low']:+.3f}, {gap['high']:+.3f}] fail {table[key]['failure_rate']:.3f}")
    dump(Path(cfg['output_dir']) / 'sampled_brier.json', {'config': cfg, 'rows': table})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', type=Path)
    parser.add_argument('--cohort')
    parser.add_argument('--device')
    parser.add_argument('--analyze', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    config = config | config['sampled_brier']
    if args.analyze:
        analyze(config)
    else:
        cohort = next(c for c in config['brier_cohorts'] if c['name'] == args.cohort)
        draw(config, cohort | ({'device': args.device} if args.device else {}))

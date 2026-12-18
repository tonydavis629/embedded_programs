"""Publish verified outcomes at compute-selected checkpoints, with actual estimates."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.results.iso_data_results import load_records
from embedded_programs.evaluation.matched_records import verified_outputs
from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.evaluation.paper_study.engine import dump, summarize


def export(cfg, states):
    out = Path(cfg['output_dir'])
    sources = [Path(e['summary']) for s in states if s['status'] == 'selected'
               for e in s['evaluations'].values() if 'summary' in e and Path(e['summary']).exists()]
    signature = {str(p): file_digest(p) for p in sources}
    previous = out / 'published.json'
    if previous.exists() and json.loads(previous.read_text())['sources'] == signature:
        return
    rows, identities = [], {}
    for state in states:
        if state['status'] != 'selected':
            continue
        cohort = next(c for c in cfg['cohorts'] if c['name'] == state['name'])
        for method, evaluation in state['evaluations'].items():
            if 'summary' not in evaluation or not Path(evaluation['summary']).exists():
                continue
            path = Path(evaluation['summary'])
            result = json.loads(path.read_text())
            checkpoint = state['checkpoints'][method]
            if result.get('status') != 'complete':
                continue
            if method == 'SPACE' and cohort['task'] == 'cub':
                if result['best_checkpoint']['path'] != checkpoint['path']:
                    raise ValueError('cached CUB checkpoint differs from compute selection')
                outputs, _ = verified_outputs(result)
                predictions = outputs['test']['raw']
                manifest = json.loads(Path(result['config']['manifest']).read_text())
                pool = {s: {'inputs': v['inputs']['sha256'], 'answers': v['answers']['sha256'], 'n': v['n']}
                        for s, v in manifest['splits'].items()}
                base = result['base_identity']['content_sha256']
            else:
                training = result['training_config']
                records = load_records({'evaluations': [{'path': str(path), 'sha256': signature[str(path)]}],
                    'presentations': checkpoint['examples'], 'backbones': [cohort['backbone']],
                    'seeds': [training['seed']]}, allow_incomplete=True)
                record = records[0]
                if record['checkpoint']['path'] != checkpoint['path']:
                    raise ValueError('evaluation differs from compute-selected weights')
                split = 'test_big' if cohort['task'] == 'superclevr' else 'test'
                predictions = record['outputs'][split]['raw']
                pool, base = record['pool'], record['base']
            if cohort['task'] == 'clutrr':
                predictions = [p for p in predictions if p['length'] >= 5]
            identity = {'pool': pool, 'base': base}
            if identities.setdefault(state['name'], identity) != identity:
                raise ValueError('compute comparison differs in public pools or base weights')
            for mode, metrics in summarize(predictions).items():
                label = mode.title() if method == 'SPACE' else method.title()
                rows.append({'cohort': state['name'], 'task': cohort['task'], 'backbone': cohort['backbone'],
                    'label': label, 'metrics': metrics, 'checkpoint': checkpoint,
                    'program_supervision': result['supervision'], 'source': str(path),
                    'budget_seconds': checkpoint['budget_seconds'], 'target_seconds': state['target_seconds'],
                    'budget_ratio': checkpoint['budget_seconds'] / state['target_seconds'],
                    'max_min_ratio': state['max_min_ratio'], 'cost': state['costs'][method]})
    tex = '% Approximate compute-selected checkpoints; actual costs recorded with results.\n'
    for cohort in cfg['cohorts']:
        for label in ('Sft', 'Grpo', 'Soft', 'Commit'):
            row = next((r for r in rows if r['cohort'] == cohort['name'] and r['label'] == label), None)
            task_label = "Gsm" if cohort["task"] == "gsm8k" else cohort["task"].title()
            name = f"approx{task_label}{cohort['backbone'].title()}{label}Acc"
            value = f"{row['metrics']['acc']:.3f}" if row else r'\texttt{TODO}'
            tex += rf'\newcommand{{\{name}}}{{{value}}}' + '\n'
    path = Path(cfg['tex_output'])
    temp = path.with_suffix('.tex.tmp')
    temp.write_text(tex)
    temp.replace(path)
    dump(out / 'published.json', {'config': cfg, 'sources': signature, 'rows': rows})

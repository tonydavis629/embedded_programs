"""Grammar-constrained greedy tool calls for the Table 1 SFT/GRPO checkpoints (appendix control).

Inference only. Each cohort reloads the exact equal-data checkpoint of a published evaluation and
writes one greedy native call per test question under each declared variant, with the paper's
prompts, call format, token budget and batch sizes:

  CLUTRR       unconstrained (replay), grammar, grammar_legal
  Super-CLEVR  unconstrained (replay sample), grammar, grammar_lexical
               grammar_exec, grammar_lexical_exec (execution-guided; `--variants`, a later job)

Execution-guided variants also require every program prefix and the finished call to execute on
the scene the tool runs on (call_grammar.Executes). A reply with no executing completion falls
back to its base variant's reply (counted as `fallback`).

Super-CLEVR uses the greedy shortcut (call_grammar module docstring): a stored greedy reply that a
variant's grammar accepts is that variant's reply, so only the rejected replies are decoded again
(from the archived reply for `grammar`, from the `grammar` reply for `grammar_lexical`). CLUTRR is
small, so every variant decodes every question; that also measures the shortcut on real outputs.
Reference answers enter only `score_frozen`, after every prediction is written.

    uv run python scripts/controls/constrained_decoding.py CONFIG --cohort NAME   # GPU, one cohort
    uv run python scripts/controls/constrained_decoding.py CONFIG --analyze       # CPU, all cohorts
"""
import argparse
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch

from embedded_programs.evaluation.paper_study.backends import build_backend
from embedded_programs.evaluation.paper_study.call_grammar import (
    FORMATS, Executes, GreedyCallConstraint, LexicalRule, accepts, clutrr_row_grammar, lexical_program,
    program_values, scene_grammar)
from embedded_programs.evaluation.checkpoints import evaluation_pool
from embedded_programs.evaluation.paper_study.data import digest, file_digest, load_inputs, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump
from embedded_programs.evaluation.paper_study.native_tool import NativeFormat, read_call, tool_schema
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from embedded_programs.evaluation.stats import cluster_bootstrap_ci

VARIANTS = {'clutrr': ('unconstrained', 'grammar', 'grammar_legal'),
            'superclevr': ('unconstrained', 'grammar', 'grammar_lexical')}
# Execution-guided variants and the variant each one decodes from (and falls back to).
EXEC_BASE = {'grammar_exec': 'grammar', 'grammar_lexical_exec': 'grammar_lexical'}
# Super-CLEVR slices of Table tab:sc_slices, by public template name.
SLICES = {'relation_chains': lambda t: t in ('deep_count', 'deep_query'), 'part_attributes': lambda t: t.startswith('part_')}


def source(summary_path):
    """The published equal-data evaluation: training config, checkpoint and archived predictions."""
    summary = json.loads(Path(summary_path).read_text())
    entry = next(e for e in summary['evaluations'] if e['checkpoint']['examples'] == summary['config']['data_presentations'])
    archived = {}
    for split, result in entry['splits'].items():
        path = Path(result['predictions']['path'])
        if not path.exists():   # bundles copied between machines keep their relative layout
            path = Path(summary_path).parent / path.parent.name / path.name
        archived[split] = path
    return summary, entry, archived


def grammars(backend, task, variant, cfg):
    """Row -> call grammar for one variant, built from public inputs only."""
    fmt = FORMATS[backend.cfg['backbone']]
    if task == 'clutrr':
        return clutrr_row_grammar(backend.cfg['backbone'], backend.task.executor().algebra, variant == 'grammar_legal')
    from embedded_programs.superclevr.data.grammar import load_public_lexicon
    keys = backend.tool.inventory.keys
    rule = (LexicalRule(backend.model.get_input_embeddings(), backend.tokenizer, keys, load_public_lexicon(cfg['public_lexicon']))
            if 'lexical' in variant else None)
    execute = Executes(backend.tool) if variant in EXEC_BASE else None
    levels = {}

    def grammar_of(row):
        allowed, values = keys, program_values()
        if rule is not None:
            allowed, values, levels[row['id']] = lexical_program(rule, row['input']['question'], keys)
        return scene_grammar(backend.tool, fmt, row, allowed, values, execute)
    grammar_of.levels = levels
    return grammar_of


def call_status(backend, task, row, text, pred):
    """answer | unreadable (no well-formed call) | rejected (the tool refuses the arguments) | no_answer."""
    if pred is not None:
        return 'answer'
    call = read_call(backend.native, text, backend.schema)
    if call is None:
        return 'unreadable'
    if task == 'superclevr':
        try:
            backend.tool._decode(row, json.dumps({'parts': []} | call))
        except (ValueError, KeyError, TypeError, AssertionError):
            return 'rejected'
        return 'no_answer'
    return 'rejected'


def decode(backend, rows, task, batch):
    """One greedy reply per row through the backend's own prompts, generation and tool execution."""
    out = []
    for offset in range(0, len(rows), batch):
        part = rows[offset:offset + batch]
        completions = backend.complete(part if backend.batcher else backend.prompts(part), part)
        for row, completion, pred in zip(part, completions, backend.execute_many(part, completions)):
            text = backend.decode(completion)
            out.append({'id': row['id'], 'readout': 'text', 'pred': pred, 'tokens': len(completion),
                        'truncated': backend.truncated(completion), 'text': text, 'source': 'decoded',
                        'call_status': call_status(backend, task, row, text, pred), **row['metadata']})
        print(json.dumps({'decoded': min(offset + batch, len(rows)), 'of': len(rows)}), flush=True)
    return out


def exec_predictions(rows, base, fresh):
    """Execution-guided predictions: fresh decodes, kept base replies, and the base reply where the
    decode found no executing call (`fallback`)."""
    predictions = []
    for r in rows:
        p = fresh.get(r['id'])
        if p is None:
            p = base[r['id']] | {'source': f"kept:{base[r['id']].get('source', 'archived')}"}
        elif p['pred'] is None:    # no executing completion was found: the base reply
            p = base[r['id']] | {'source': 'fallback', 'exec_text': p['text']}
        predictions.append(p)
    return predictions


def in_shard(row_id, shard):
    return shard is None or int(digest(row_id), 16) % shard[1] == shard[0]


def run_cohort(cfg, cohort, split=None, variants=None, shard=None):
    """All splits (record `cohort.json`) or one split (record `cohort_<split>.json`, a parallel job).
    ``variants`` (execution-guided ones) runs after the base variants, reading their frozen files
    (record `cohort_<variants>[_<split>].json`). ``shard=(i, k)`` decodes only shard i of one exec
    variant and writes its decodes; `merge_shards` assembles the variant."""
    out = Path(cfg['output_dir']) / cohort['name']
    name = 'cohort' + (f"_{'+'.join(variants)}" if variants else '') + (f'_{split}' if split else '') + '.json'
    if shard:
        assert split and len(variants) == 1 and variants[0] in EXEC_BASE
        name = f'shard{shard[0]}of{shard[1]}_{variants[0]}_{split}.json'
    if (out / name).exists() or (not variants and (out / 'cohort.json').exists()):
        raise ValueError('cohort already recorded; use a new output directory for a retry')
    summary, entry, archived = source(cohort['evaluation'])
    training = summary['training_config']
    task = training['task']
    evaluation = training | {'device': cohort['device']}
    evaluation.update({k: summary['config'][k] for k in ('eval_batch', 'inference_gen_batch')
                       if summary['config'].get(k)})
    if 'batch' in cohort:
        # Declared deviation for a shared GPU; the unconstrained replay measures its effect.
        evaluation.update(eval_batch=cohort['batch'], inference_gen_batch=cohort['batch'])
    torch.manual_seed(training['seed'])
    random.seed(training['seed'])
    torch.backends.cuda.matmul.allow_tf32 = False
    backend = build_backend(evaluation)
    path = Path(entry['checkpoint']['path'])
    if file_digest(path / 'trainable.pt') != entry['weights_sha256']:
        raise ValueError('checkpoint differs from the published evaluation')
    backend.restore(path)
    manifest = json.loads(Path(training['manifest']).read_text())
    record = {'config': cfg, 'cohort': cohort, 'evaluation_config': {k: v for k, v in evaluation.items() if k != 'base_identity'},
              'checkpoint': entry['checkpoint'], 'weights_sha256': entry['weights_sha256'],
              'archived_predictions': {s: str(p) for s, p in archived.items()}, 'splits': {}}
    batch = evaluation['eval_batch']
    stops = backend.stops
    for split, archive in archived.items() if split is None else [(split, archived[split])]:
        rows = evaluation_pool(load_inputs(manifest, split), summary['config'])
        stored = {r['id']: r for r in read_jsonl(archive)}
        if {r['id'] for r in rows} != set(stored) or len(stored) != len(rows):
            raise ValueError('the evaluation pool differs from the archived predictions')
        by_id, previous, last, info = {r['id']: r for r in rows}, stored, None, {}
        for variant in variants or VARIANTS[task]:
            began = time.monotonic()
            if variant in EXEC_BASE:
                base = {r['id']: r for r in read_jsonl(out / f'{split}.{EXEC_BASE[variant]}.predictions.jsonl')}
                grammar_of = grammars(backend, task, variant, cfg)
                backend.call_grammar = GreedyCallConstraint(backend.tokenizer, stops, grammar_of)
                # Shortcut: a base reply that executes passes every prefix check (Executes), so it is
                # this variant's greedy reply; the sample measures that on real replies.
                answered = [r['id'] for r in rows if base[r['id']]['pred'] is not None]
                sample = sorted(answered, key=digest)[:64]
                todo = [r for r in rows if base[r['id']]['pred'] is None and in_shard(r['id'], shard)]
                # The grammar_exec grammar contains this one, so an executing grammar_exec reply that
                # this grammar accepts is also this variant's greedy reply (same shortcut).
                reused = {}
                if variant == 'grammar_lexical_exec' and last == 'grammar_exec':
                    reused = {r['id']: previous[r['id']] | {'source': f"reused:{previous[r['id']]['source']}"} for r in todo
                              if previous[r['id']]['pred'] is not None and accepts(grammar_of(r), previous[r['id']]['text'])}
                    todo = [r for r in todo if r['id'] not in reused]
                fresh = {r['id']: r for r in decode(backend, todo, task, batch)} | reused
                if shard:
                    write_jsonl(out / f'{split}.{variant}.shard{shard[0]}of{shard[1]}.jsonl', list(fresh.values()))
                predictions = exec_predictions(rows, base, fresh)
                info[variant] = {'decoded': len(todo), 'reused_grammar_exec': len(reused), 'previous_answered': len(answered),
                                 'fallback': sum(p['source'] == 'fallback' for p in predictions),
                                 'shortcut_sample_accepted': sum(accepts(grammar_of(by_id[i]), base[i]['text']) for i in sample),
                                 'shortcut_sample': len(sample)}
                if getattr(grammar_of, 'levels', None):
                    counts = np.bincount(list(grammar_of.levels.values()), minlength=3).tolist()
                    info[variant]['lexical_fallback_levels'] = dict(zip(('both_rules', 'values_only', 'neither'), counts))
                backend.call_grammar = None
            elif variant == 'unconstrained':
                backend.call_grammar = None
                # CLUTRR replays the whole pool; Super-CLEVR a fixed public-ID sample.
                ids = sorted(by_id, key=digest)[:cohort.get('replay_sample', len(rows))]
                fresh = {r['id']: r for r in decode(backend, [by_id[i] for i in ids], task, batch)}
                info[variant] = {'replayed': len(ids), 'same_text': sum(fresh[i]['text'] == stored[i]['text'] for i in ids),
                                 'same_answer': sum(fresh[i]['pred'] == stored[i]['pred'] for i in ids),
                                 'changed_ids': [i for i in ids if fresh[i]['text'] != stored[i]['text']]}
                if task == 'clutrr':
                    predictions = [fresh[r['id']] for r in rows]
                else:
                    predictions = [stored[r['id']] | {'source': 'archived', 'call_status': None} for r in rows]
                write_jsonl(out / f'{split}.unconstrained.replay.jsonl', list(fresh.values()))
            else:
                grammar_of = grammars(backend, task, variant, cfg)
                backend.call_grammar = GreedyCallConstraint(backend.tokenizer, stops, grammar_of)
                passing = {r['id'] for r in rows if accepts(grammar_of(r), previous[r['id']]['text'])}
                todo = rows if task == 'clutrr' else [r for r in rows if r['id'] not in passing]
                fresh = {r['id']: r for r in decode(backend, todo, task, batch)}
                predictions = [fresh.get(r['id']) or previous[r['id']] | {'source': f'kept:{previous[r["id"]].get("source", "archived")}'}
                               for r in rows]
                info[variant] = {'decoded': len(todo), 'previous_accepted': len(passing)}
                if task == 'clutrr':
                    # The shortcut, measured: a stored reply the grammar accepts should come back unchanged.
                    info[variant]['accepted_previous_unchanged'] = sum(fresh[i]['text'] == previous[i]['text'] for i in passing)
                if getattr(grammar_of, 'levels', None):
                    counts = np.bincount(list(grammar_of.levels.values()), minlength=3).tolist()
                    info[variant]['lexical_fallback_levels'] = dict(zip(('both_rules', 'values_only', 'neither'), counts))
                backend.call_grammar = None
            if shard:   # merge_shards writes the predictions
                info[variant]['seconds'] = time.monotonic() - began
                break
            for p in predictions:
                if p.get('call_status') is None:
                    p['call_status'] = call_status(backend, task, by_id[p['id']], p['text'], p['pred'])
            path_ = out / f'{split}.{variant}.predictions.jsonl'
            write_jsonl(path_, predictions)
            write_jsonl(out / f'{split}.{variant}.scored.jsonl',
                        score_frozen(path_, manifest['splits'][split]['answers']['path'], task=task))
            info[variant]['seconds'] = time.monotonic() - began
            previous, last = {p['id']: p for p in predictions}, variant
            dump(out / name.replace('cohort', 'progress'), record | {'splits': record['splits'] | {split: info}})
            print(json.dumps({'cohort': cohort['name'], 'split': split, 'variant': variant} | {
                k: v for k, v in info[variant].items() if k != 'changed_ids'}), flush=True)
        record['splits'][split] = info
    if file_digest(path / 'trainable.pt') != entry['weights_sha256']:
        raise ValueError('checkpoint changed during evaluation')
    dump(out / name, record)


def merge_shards(cfg, cohort, split, variant, k):
    """Assemble an execution-guided variant from its k shard decodes (CPU; no model)."""
    out = Path(cfg['output_dir']) / cohort['name']
    parts = [json.loads((out / f'shard{i}of{k}_{variant}_{split}.json').read_text()) for i in range(k)]
    fresh = {r['id']: r for i in range(k) for r in read_jsonl(out / f'{split}.{variant}.shard{i}of{k}.jsonl')}
    base = {r['id']: r for r in read_jsonl(out / f'{split}.{EXEC_BASE[variant]}.predictions.jsonl')}
    rows = [{'id': i} for i in base]
    predictions = exec_predictions(rows, base, fresh)
    path_ = out / f'{split}.{variant}.predictions.jsonl'
    write_jsonl(path_, predictions)
    manifest = json.loads(Path(parts[0]['evaluation_config']['manifest']).read_text())
    write_jsonl(out / f'{split}.{variant}.scored.jsonl', score_frozen(path_, manifest['splits'][split]['answers']['path'], task='superclevr'))
    infos = [p['splits'][split][variant] for p in parts]
    info = {'decoded': sum(i['decoded'] for i in infos), 'previous_answered': infos[0]['previous_answered'],
            'fallback': sum(p['source'] == 'fallback' for p in predictions),
            'shortcut_sample_accepted': infos[0]['shortcut_sample_accepted'], 'shortcut_sample': infos[0]['shortcut_sample'],
            'seconds': sum(i['seconds'] for i in infos), 'shards': [p['cohort'] for p in parts]}
    dump(out / f'cohort_{variant}_{split}.json', parts[0] | {'splits': {split: {variant: info}}})
    print(json.dumps({'cohort': cohort['name'], 'split': split, 'variant': variant} | info), flush=True)


def pools(task, split):
    """Table 1 pools: CLUTRR ID lengths 2-4 and OOD 5-10 of one test split; Super-CLEVR by split."""
    if task == 'clutrr':
        return {'ID': lambda r: r['length'] < 5, 'OOD': lambda r: r['length'] >= 5}
    return {{'test_small': 'small scenes', 'test_big': 'large scenes'}[split]: lambda r: True}


def metrics(rows, space, unconstrained, cfg):
    """Accuracy, invalid-call rates, one-call multiclass Brier and the paired gaps to SPACE Soft and
    to the unconstrained replies (cluster bootstrap over stories or scenes)."""
    correct = np.array([r['correct'] for r in rows], float)
    invalid = np.array([r['pred'] is None for r in rows], float)
    status = [r['call_status'] for r in rows]
    soft = np.array([space[r['id']]['correct'] for r in rows], float)
    free = np.array([unconstrained[r['id']]['correct'] for r in rows], float)
    groups = [r['group'] for r in rows]
    if any(space[r['id']]['group'] != g for r, g in zip(rows, groups)):
        raise ValueError('SPACE and text rows disagree on clusters')
    gap = cluster_bootstrap_ci(correct, soft, groups, n_boot=cfg['n_boot'], seed=cfg['bootstrap_seed'])
    lift = cluster_bootstrap_ci(correct, free, groups, n_boot=cfg['n_boot'], seed=cfg['bootstrap_seed'])
    return {'n': len(rows), 'acc': correct.mean(), 'invalid': invalid.mean(), 'answered': 1 - invalid.mean(),
            'fallback': np.mean([r.get('source') == 'fallback' for r in rows]),
            'minus_unconstrained': {k: lift[k] for k in ('mean', 'low', 'high', 'n_groups')},
            'unreadable': np.mean([s == 'unreadable' for s in status]),
            'rejected': np.mean([s == 'rejected' for s in status]),
            'no_answer': np.mean([s == 'no_answer' for s in status]),
            'truncated': np.mean([r['truncated'] for r in rows]),
            # A single call is a one-hot answer law; an invalid call is the zero vector.
            'brier_one_call': np.mean([0. if r['correct'] else 1. if r['pred'] is None else 2. for r in rows]),
            'space_soft_acc': soft.mean(), 'minus_space': {k: gap[k] for k in ('mean', 'low', 'high', 'n_groups')}}


def merged_record(directory):
    """One cohort's record; per-split jobs are merged (a whole-cohort job stopped after a split
    leaves that split in `progress.json`)."""
    paths = sorted(directory.glob('progress*.json')) + sorted(directory.glob('cohort*.json'))   # records win
    parts = [json.loads(p.read_text()) for p in paths]
    record = parts[-1] | {'splits': {}}
    for part in parts:
        for split, info in part['splits'].items():
            record['splits'].setdefault(split, {}).update(info)
    return record


def markdown(table):
    """Report tables: accuracy and invalid calls in %, gap to SPACE Soft in points [95% CI]."""
    pct = lambda x: f'{100 * x:.1f}'
    gap = lambda g: f"{100 * g['mean']:+.1f} [{100 * g['low']:+.1f}, {100 * g['high']:+.1f}]"
    lines = ['| cohort | pool | variant | n | acc | invalid | unreadable | rejected | no answer | truncated | fallback | Brier (1 call) '
             '| SPACE Soft | text - Soft | text - unconstrained |', '|' + '---|' * 15]
    for e in table:
        m = e['all']
        lines.append(f"| {e['cohort']} | {e['pool']} | {e['variant']} | {m['n']} | {pct(m['acc'])} | {pct(m['invalid'])} | "
                     f"{pct(m['unreadable'])} | {pct(m['rejected'])} | {pct(m['no_answer'])} | {pct(m['truncated'])} | "
                     f"{pct(m['fallback'])} | {m['brier_one_call']:.3f} | {pct(m['space_soft_acc'])} | {gap(m['minus_space'])} | "
                     f"{gap(m['minus_unconstrained'])} |")
    lines += ['', '| cohort | pool | variant | slice | n | acc | invalid | SPACE Soft | text - Soft |', '|' + '---|' * 9]
    for e in table:
        for name, m in e.get('slices', {}).items():
            lines.append(f"| {e['cohort']} | {e['pool']} | {e['variant']} | {name} | {m['n']} | {pct(m['acc'])} | "
                         f"{pct(m['invalid'])} | {pct(m['space_soft_acc'])} | {gap(m['minus_space'])} |")
    return '\n'.join(lines) + '\n'


def analyze(cfg):
    out = Path(cfg['output_dir'])
    table = []
    for cohort in cfg['cohorts']:
        record = merged_record(out / cohort['name'])
        task = record['evaluation_config']['task']
        for split in record['splits']:
            space = {r['id']: r for r in read_jsonl(cohort['space_soft'][split]) if r['readout'] == 'soft'}
            variants = (('published',) if task == 'clutrr' else ()) + VARIANTS[task] + tuple(
                v for v in EXEC_BASE if v in record['splits'][split])
            unconstrained = {r['id']: r for r in read_jsonl(out / cohort['name'] / f'{split}.unconstrained.scored.jsonl')}
            for variant in variants:
                if variant == 'published':
                    # The paper's own CLUTRR predictions; every CLUTRR variant above is a fresh decode.
                    native = NativeFormat(record['evaluation_config']['backbone'])
                    rows = [r | {'call_status': 'answer' if r['pred'] is not None else
                                 'unreadable' if read_call(native, r['text'], tool_schema('clutrr')) is None else 'rejected'}
                            for r in read_jsonl(record['archived_predictions'][split].replace('.predictions.', '.scored.'))]
                else:
                    rows = read_jsonl(out / cohort['name'] / f'{split}.{variant}.scored.jsonl')
                for pool, keep in pools(task, split).items():
                    selected = [r for r in rows if keep(r)]
                    entry = {'cohort': cohort['name'], 'task': task, 'split': split, 'pool': pool, 'variant': variant,
                             'all': metrics(selected, space, unconstrained, cfg)}
                    if task == 'superclevr':
                        entry['slices'] = {name: metrics([r for r in selected if test(r['template'])], space, unconstrained, cfg)
                                           for name, test in SLICES.items()}
                    table.append(entry)
    dump(out / 'analysis.json', {'config': cfg, 'rows': table})
    (out / 'tables.md').write_text(markdown(table))
    for entry in table:
        m = entry['all']
        print(f"{entry['cohort']:18s} {entry['pool']:13s} {entry['variant']:16s} acc {m['acc']:.3f} invalid {m['invalid']:.3f} "
              f"unread {m['unreadable']:.3f} rej {m['rejected']:.3f} noans {m['no_answer']:.3f} "
              f"-SPACE {100 * m['minus_space']['mean']:+.2f} [{100 * m['minus_space']['low']:+.2f}, {100 * m['minus_space']['high']:+.2f}]")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('config', type=Path)
    parser.add_argument('--cohort')
    parser.add_argument('--split', help='decode one split only (parallel jobs of one cohort)')
    parser.add_argument('--device', help='override the cohort device (recorded)')
    parser.add_argument('--variants', help='comma-separated execution-guided variants, after the base run')
    parser.add_argument('--batch', type=int, help='override the generation batch (recorded)')
    parser.add_argument('--shard', help='i/k: decode shard i of k of one execution-guided variant')
    parser.add_argument('--merge-shards', type=int, help='assemble a sharded variant from its k shards')
    parser.add_argument('--analyze', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    if args.analyze:
        analyze(config)
    else:
        cohort = next(c for c in config['cohorts'] if c['name'] == args.cohort)
        overrides = {k: v for k, v in (('device', args.device), ('batch', args.batch), ('shard', args.shard)) if v}
        if args.merge_shards:
            merge_shards(config, cohort, args.split, args.variants, args.merge_shards)
        else:
            run_cohort(config, cohort | overrides, args.split, args.variants and args.variants.split(','),
                       args.shard and tuple(int(x) for x in args.shard.split('/')))

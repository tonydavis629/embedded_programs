"""Measure whether generated text states the compiled program's own result.

Adherence compares generated text with the result observed inside the same forward
pass, without reference answers. Evaluation and publication report adherence only.
"""
import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from embedded_programs.result_tokens.checkpoints import load_trained_readback
from embedded_programs.result_tokens.data import ReadbackCorpus, result_vocabulary
from embedded_programs.core.lm_family import eos_ids
from embedded_programs.result_tokens.bridge import left_pad_readback_inputs

TASK_NAMES = {'clutrr': 'CLUTRR', 'cub': 'CUB-200', 'superclevr': 'Super-CLEVR',
              'gsm8k': 'GSM8K', 'sat': 'SATBench'}
FAMILY_NAMES = {'qwen': 'Qwen3.5-4B', 'gemma': 'Gemma-4-E4B-it', 'gemma_e2b': 'Gemma-4-E2B-it'}


def normalize(text):
    """Compare answers by words, ignoring case, underscores and trailing punctuation."""
    return ' '.join(text.replace('_', ' ').strip().rstrip('.').lower().split())


def has_result(record):
    """Whether the observed program emitted a result, without using any reference."""
    import math
    mass = record.get('solver_total_mass', 1.)
    return (record['solver_answer'] not in (None, 'UNRESOLVED')
            and record.get('solver_valid', True) and record.get('solver_resolved', True)
            and math.isfinite(mass) and mass > 0)


def adherence_metrics(records, task):
    """Measure agreement only where the same-forward program emitted a result."""
    eligible = [r for r in records if has_result(r)]
    return {'n': len(records), 'n_with_token': len(eligible),
            'no_token_count': len(records) - len(eligible),
            'agreement': sum(answer_matches(r['spoken_answer'], r['solver_answer'], task)
                             for r in eligible) / len(eligible) if eligible else None,
            'metric_version': 'emitted_result_v2'}


def answer_matches(spoken, expected, task):
    """Exact answer comparison shared by adherence and the separate offline audit."""
    if expected is None:
        return False
    spoken, expected = normalize(str(spoken)), normalize(str(expected))
    if task != 'gsm8k':
        return spoken == expected
    try:
        return Decimal(spoken.replace(',', '')) == Decimal(expected)
    except InvalidOperation:
        return False


def program_answer(task, result, vocabulary=None, *, numeric=None):
    """Format an observed result for offline scoring, never for model input."""
    if task == 'gsm8k':
        return str(Decimal(int(numeric[0])).scaleb(int(numeric[1]))) if bool(result[-1]) else None
    if task in ('superclevr', 'clutrr') and not bool(result.sum() > 0):
        return None
    if result.shape[-1] != len(vocabulary):
        raise ValueError(f'result width {result.shape[-1]} is not {len(vocabulary)} answers')
    return vocabulary[int(result.argmax())]


@torch.no_grad()
def score_run(directory, cfg):
    """Generate one answer per held-out example and read the program's own result."""
    device = cfg['device']
    model, tokenizer, task_cfg, training_cfg = load_trained_readback(directory, device=device)
    readout = cfg.get('readout', 'soft')
    if readout not in ('soft', 'commit'):
        raise ValueError(f'unknown readout: {readout}')
    model.program.readout = readout
    entry = training_cfg['entry']
    if cfg.get('manifest'):
        task_cfg = task_cfg | {'manifest': cfg['manifest']}
    split = cfg.get('evaluation_split', 'validation')
    corpus = ReadbackCorpus(entry, task_cfg, model, tokenizer, limit=1, dev_limit=cfg['pool'],
                            supervision=False, evaluation_split=split)
    # The held-out pool is ordered by chain length or scene, so score a random
    # sample of it rather than its easiest prefix.
    pool = corpus.splits[split]
    from embedded_programs.result_tokens.end_to_end import generation_rows
    rows = generation_rows(pool, cfg)
    task = entry['task']
    vocabulary = result_vocabulary(task, task_cfg) if task != 'gsm8k' else None
    captured, numeric = [], []
    handles = [model.program.register_forward_hook(lambda _m, _a, out: captured.append(out.detach()))]
    if task == 'gsm8k':
        # Observe the exact mantissa/exponent passed into the numeric token features.
        # This hook neither changes the result nor adds a second model forward.
        handles.append(model.program.features.register_forward_hook(
            lambda _m, args, _out: numeric.append(tuple(v.detach() for v in args))))
    records, started = [], time.monotonic()
    try:
        for row in rows:
            captured.clear()
            numeric.clear()
            inputs, _ = corpus.batch([row], device=device, answers=False)
            inputs = left_pad_readback_inputs(inputs)
            width = inputs['input_ids'].shape[1]
            tokens = model.generate(**inputs, max_new_tokens=cfg['max_new_tokens'], do_sample=False,
                                    eos_token_id=sorted(eos_ids(tokenizer, model.backbone)),
                                    pad_token_id=tokenizer.pad_token_id)
            # The program runs once, during prefill. CLUTRR flattens one story into
            # one row per edge and scores the last; every task speaks from that row.
            result = captured[0][-1]
            value = tuple(int(v[-1]) for v in numeric[0]) if numeric else None
            records.append({'id': row['id'],
                            'solver_answer': program_answer(task, result, vocabulary, numeric=value),
                            'spoken_answer': tokenizer.decode(tokens[-1, width:],
                                                              skip_special_tokens=True).strip()})
            if task != 'gsm8k':
                records[-1].update(solver_top_two_mass=result.topk(min(2, result.numel())).values.cpu().tolist(),
                                   solver_total_mass=float(result.sum()))
            if task == 'superclevr':
                records[-1].update(solver_argmax_answer=vocabulary[int(result.argmax())],
                                   solver_resolved=bool(result.sum() > 0))
            if value is not None:
                records[-1].update(solver_mantissa=value[0], solver_exponent=value[1],
                                   solver_valid=bool(result[-1]))
            if cfg.get('records_path'):
                with Path(cfg['records_path']).open('a') as stream:
                    stream.write(json.dumps(records[-1]) + '\n')
            if (len(records) % 32 == 0):
                print(json.dumps({'run': str(directory), 'completed': len(records),
                                  **adherence_metrics(records, task)}), flush=True)
    finally:
        for handle in handles:
            handle.remove()
    summary = {'run': str(directory), 'name': entry['name'], 'task': entry['task'],
               'family': entry['family'], 'pool': len(pool),
               'split': f"{split}; pool limit {cfg['pool']}; seed {cfg['seed']}",
               'metrics': adherence_metrics(records, task), 'seconds': time.monotonic() - started,
               'records': records}
    del model, corpus
    torch.cuda.empty_cache()
    return summary


def readback_updates(directory):
    """How many updates fitted this speaker, which is what separates two fits of one reader."""
    history = json.loads((Path(directory) / 'summary.json').read_text())['history']
    return len(history)


def macro_name(task, family, metric, *, alternate=False):
    task = {'clutrr': 'Clutrr', 'cub': 'Cub', 'superclevr': 'Superclevr',
            'gsm8k': 'Gsm', 'sat': 'Sat'}[task]
    family = {'qwen': 'Qwen', 'gemma': 'Gemma', 'gemma_e2b': 'GemmaEtwoB'}[family]
    return f'speak{task}{family}{"Alt" if alternate else ""}{metric}'


def render_tex(results):
    """Macros for the paper. A second checkpoint for one dataset/backbone gets an Alt name."""
    lines = ['% Spoken-answer rates; generated by scripts/eval/result_tokens/adherence.py.']
    seen = set()
    for result in results:
        metrics = result['metrics']
        key = (result['task'], result['family'])
        alternate = key in seen
        seen.add(key)
        lines.append('% source: ' + result['run'])
        if 'source_artifact' in result:
            lines.append(f"% predictions: {result['source_artifact']} sha256={result['source_sha256']}")
        name = macro_name(result['task'], result['family'], 'Adherence', alternate=alternate)
        lines.append('\\newcommand{\\%s}{%.3f}' % (name, metrics['agreement']))
    return '\n'.join(lines) + '\n'


def render_table(results):
    """The single appendix table of virtual-token adherence."""
    lines = ['% Generated by scripts/eval/result_tokens/adherence.py.',
             r'\begin{tabular}{llc}', r'\toprule',
             r'Dataset & Backbone & Adherence$\uparrow$ \\',
             r'\midrule']
    for result in results:
        m = result['metrics']
        lines.append(f"{TASK_NAMES[result['task']]} & {FAMILY_NAMES[result['family']]} & "
                     f"{m['agreement']:.3f} " + r'\\')
    return '\n'.join(lines + [r'\bottomrule', r'\end{tabular}']) + '\n'


def render_report(cfg, results):
    lines = ['# Spoken answers from the result token', '',
             f"Config: `{cfg['config_path']}`", '',
             'Each row generates greedily on speaker-validation examples and compares the',
             'generated text with the compiled program\'s own result. Reference answers are not',
             'used in this adherence metric. Numeric answers are compared as exact decimal values;',
             'unresolved or zero-mass programs are excluded from the adherence denominator.', '',
             '| Task | Backbone | Readback checkpoint | Updates | n | Adherence | No token |',
             '|---|---|---|---:|---:|---:|---:|']
    for result in results:
        m = result['metrics']
        lines.append(f"| {TASK_NAMES[result['task']]} | {FAMILY_NAMES[result['family']]} | "
                     f"`{result['name']}` | {result['readback_updates']} | {m['n']} | "
                     f"{m['agreement']:.3f} | {m.get('no_token_count', 'not recorded')} |")
    lines += ['', '## Definitions', '',
              '- Adherence: the generated text matches the program\'s answer, right or wrong.',
              '',
              '## Runs', '']
    for result in results:
        lines += [f"### {result['name']}", '', f"Run: `{result['run']}`",
                  f"Seconds: {result['seconds']:.1f}", '',
                  '```json', json.dumps({k: result['metrics'][k] for k in ('n', 'agreement')}, indent=2), '```', '']
        if 'source_artifact' in result:
            lines += [f"Predictions: `{result['source_artifact']}`",
                      f"SHA256: `{result['source_sha256']}`", '']
    lines += ['## Publication configuration', '', '```json', json.dumps(cfg, indent=2), '```', '']
    return '\n'.join(lines) + '\n'


def publish(cfg, results):
    for result in results:
        result.setdefault('readback_updates', readback_updates(result['run']))
    Path(cfg['artifact']).write_text(json.dumps({'config': cfg, 'results': results}, indent=2) + '\n')
    Path(cfg['report']).write_text(render_report(cfg, results))
    Path(cfg['output_tex']).write_text(render_tex(results))
    Path(cfg['output_table']).write_text(render_table(results))


def saved_results(cfg):
    """Select recorded predictions by run, checking the publication's source checksums."""
    if 'sources' not in cfg:
        return json.loads(Path(cfg['artifact']).read_text())['results']
    results = []
    for source in cfg['sources']:
        contents = Path(source['artifact']).read_bytes()
        if hashlib.sha256(contents).hexdigest() != source['sha256']:
            raise ValueError(f"prediction checksum mismatch: {source['artifact']}")
        matches = [r for r in json.loads(contents)['results'] if r['run'] == source['run']]
        if len(matches) != 1:
            raise ValueError(f"expected one recorded result for {source['run']}")
        results.append(matches[0] | {'source_artifact': source['artifact'],
                                     'source_sha256': source['sha256']})
    return results


def main(cfg, *, render_only=False):
    if render_only:
        return publish(cfg, saved_results(cfg))
    torch.set_num_threads(cfg['cpu_threads'])
    results = []
    for directory in cfg['runs']:
        print('scoring', directory, flush=True)
        results.append(score_run(directory, cfg))
        print(json.dumps(results[-1]['metrics']), flush=True)
        publish(cfg, results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--render-only', action='store_true',
                        help='rewrite the report and tex from the saved artifact, without scoring')
    args = parser.parse_args()
    main(json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())},
         render_only=args.render_only)

"""Readout controls and argument-label diagnostics on the Table 1 SPACE checkpoints (CPU only).

Reads the belief exports of scripts/eval/readout_diagnostics/export.py and scores every readout
against the reference answers; gold argument labels (CLUTRR edge relations, CUB image
attribute annotations) only score the argument beliefs. Writes one summary JSON, a macros
file and a markdown report.

    uv run python scripts/eval/readout_diagnostics/diagnostics.py configs/<dataset>/<stamp>_readout_diagnostics.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl
from embedded_programs.evaluation.readout_diagnostics import (
    ClutrrChart, auroc_interval, difference, entropy, multiclass_brier, sample_labelings, vote)

NUMBER = {1: 'One', 8: 'Eight', 32: 'ThirtyTwo', 128: 'OneTwentyEight'}


def verified_rows(entry):
    if file_digest(entry['path']) != entry['sha256']:
        raise ValueError(f"changed file {entry['path']}")
    return read_jsonl(entry['path'])


def readout_block(correct, groups, cfg, extra=None):
    """Accuracy of every readout and its paired cluster-bootstrap difference against Soft."""
    block = {}
    for name, values in correct.items():
        block[name] = {'acc': float(np.mean(values)), 'n': len(values)}
        if name != 'soft':
            block[name]['minus_soft'] = difference(values, correct['soft'], groups, n_boot=cfg['n_boot'],
                                                   seed=cfg['bootstrap_seed'])
    for name, values in (extra or {}).items():
        block[name] |= values
    return block


# ---------------------------------------------------------------- CLUTRR

def clutrr(source, cfg):
    from embedded_programs.clutrr.algebra import KinshipAlgebra
    from embedded_programs.clutrr.data import load_split

    algebra = KinshipAlgebra()
    chart = ClutrrChart(algebra)
    export = torch.load(Path(cfg['exports']) / source['name'] / 'beliefs.pt')
    replay = {(r['id'], r['readout']): r for r in read_jsonl(Path(cfg['exports']) / source['name'] / 'replay.predictions.jsonl')}
    manifest = json.loads(Path(source['manifest']).read_text())
    answers = {r['id']: r['answer'] for r in verified_rows(manifest['splits']['test']['answers'])}
    gold = {row.id: row.edge_relations for row in load_split(source['clutrr_task'], 'test')}
    sft = {r['id']: r for r in verified_rows(source['sft_predictions'])}
    rng = np.random.default_rng(cfg['vote_seed'])
    relations, n_max = algebra.relations, max(cfg['votes'])
    rows = []
    for story, beliefs in zip(export['ids'], export['edge_beliefs']):
        q = beliefs.double().numpy()
        commit = chart.answer(q.argmax(-1))
        legal = chart.legal_map(q)
        counts = [chart.counts(tuple(int(x) for x in labels)) for labels in sample_labelings(q, n_max, rng)]
        draws = [int(c.argmax()) if c.sum() > 0 else None for c in counts]
        soft_pred = replay[story, 'soft']['pred']
        # The export already proved the chart reproduces the backend's Commit law on these beliefs.
        assert (relations[commit] if commit is not None else None) == replay[story, 'commit']['pred']
        name = lambda index: None if index is None else relations[index]
        row = {'id': story, 'group': replay[story, 'soft']['group'], 'length': len(q),
               'split': 'ID' if len(q) <= 4 else 'OOD', 'answer': answers[story],
               'soft': soft_pred, 'commit': name(commit), 'legal_map': name(chart.answer(legal)) if legal else None,
               'legal_map_equals_commit_labeling': legal == tuple(int(x) for x in q.argmax(-1))}
        for n in cfg['votes']:
            row[f'vote{n}'] = name(vote(draws[:n], rng)[0])
            # Each draw adds its legal-bracketing counts: a Monte Carlo estimate of the Soft chart law.
            total = np.sum(counts[:n], 0)
            row[f'weighted{n}'] = name(int(total.argmax())) if total.sum() > 0 else None
        row['legal_draw_share'] = float(np.mean([d is not None for d in draws]))
        labels = [algebra.edge_index[r] for r in gold[story]]
        row['edge_correct'] = [bool(q[i].argmax() == label) for i, label in enumerate(labels)]
        row['edge_nll'] = [float(-np.log(max(q[i, label], 1e-300))) for i, label in enumerate(labels)]
        row['mean_entropy'] = float(entropy(q).mean())
        row['sft_edge_correct'] = sft_edges(sft[story]['text'], gold[story])
        rows.append(row)
    record = json.loads((Path(cfg['exports']) / source['name'] / 'export.json').read_text())['replay']
    replay_check = {'n': record['n'], 'changed_answers': record['changed_answers']}
    readouts = ['soft', 'commit', 'legal_map'] + [f'vote{n}' for n in cfg['votes']] + [f'weighted{n}' for n in cfg['votes']]
    result = {'rows_file': None, 'splits': {}, 'replay': replay_check}
    for split in ('ID', 'OOD'):
        chosen = [r for r in rows if r['split'] == split]
        groups = [r['group'] for r in chosen]
        correct = {k: [r[k] == r['answer'] for r in chosen] for k in readouts}
        commit_errors = [r for r in chosen if r['commit'] != r['answer']]
        edges = [c for r in chosen for c in r['edge_correct']]
        result['splits'][split] = {
            'n': len(chosen),
            'readouts': readout_block(correct, groups, cfg),
            'commit_errors': len(commit_errors),
            'commit_errors_without_legal_composition': sum(r['commit'] is None for r in commit_errors),
            'commit_no_legal_share_of_errors': sum(r['commit'] is None for r in commit_errors) / max(1, len(commit_errors)),
            'legal_map_differs_from_commit_labeling': sum(not r['legal_map_equals_commit_labeling'] for r in chosen),
            'legal_draw_share': float(np.mean([r['legal_draw_share'] for r in chosen])),
            'edge': {'n': len(edges), 'acc': float(np.mean(edges)),
                     'nll': float(np.mean([x for r in chosen for x in r['edge_nll']])),
                     'sft_acc': float(np.mean([c for r in chosen for c in r['sft_edge_correct']]))},
            'entropy_auroc': auroc_interval([r['mean_entropy'] for r in chosen],
                                            [r['soft'] != r['answer'] for r in chosen], groups,
                                            n_boot=cfg['n_boot'], seed=cfg['bootstrap_seed'])}
    return result, rows


def sft_edges(text, gold):
    """Per-edge correctness of an argument-SFT call; a missing or unparsable edge is wrong."""
    try:
        written = json.loads(text.strip().removeprefix('relations =').strip())
    except (json.JSONDecodeError, AttributeError):
        written = []
    written = written if isinstance(written, list) else []
    return [i < len(written) and written[i] == label for i, label in enumerate(gold)]


# ---------------------------------------------------------------- CUB

def cub_targets(export, source):
    """Human attribute targets with the SFT training rule (positives with certainty >= min, strongest first)."""
    from embedded_programs.cub.arguments import training_targets
    from embedded_programs.cub.program import load_bird_db

    db = load_bird_db(Path(source['database_root']))
    if [c for c in db.categories] != export['categories']:
        raise ValueError('annotation categories differ from the head categories')
    rows = [{'id': i, 'input': {'image_id': image}} for i, image in zip(export['ids'], export['image_ids'])]
    targets = training_targets(rows, db, source['annotations'], min_certainty=source['min_certainty'])
    return db, np.array([t['attribute_values'] for t in targets])            # [N, 28], 1-based, 0 unknown


def sft_codes(db, backbone, rows):
    from embedded_programs.evaluation.paper_study.native_tool import NativeFormat, cub_codes, read_call, tool_schema

    schema = tool_schema('cub', rules=dict(zip(db.categories, db.values)))
    native = NativeFormat(backbone)
    codes = {}
    for row in rows:
        call = read_call(native, row['text'], schema)
        codes[row['id']] = cub_codes(db, call) if call else None
    return codes


def attribute_scores(probabilities, targets):
    """Accuracy and Brier of per-category laws on the known (image, category) pairs."""
    known = targets > 0
    target_index = np.where(known, targets - 1, 0)
    picked = np.take_along_axis(probabilities, target_index[..., None], -1)[..., 0]
    # A row that names no value (SFT 'unknown' or an invalid call) is all zeros: never correct.
    correct = (probabilities.argmax(-1) == target_index) & (probabilities.max(-1) > 0)
    brier = (probabilities ** 2).sum(-1) - 2 * picked + 1
    return {'acc': float(correct[known].mean()), 'brier': float(brier[known].mean()), 'pairs': int(known.sum()),
            'images_with_any_label': int(known.any(1).sum())}


def cub(source, cfg):
    export = torch.load(Path(cfg['exports']) / source['name'] / 'beliefs.pt')
    q = export['beliefs'].double()                                            # [N, K, V]
    weights, mask, scale = export['weights'].double(), export['value_mask'].double(), float(export['scale'])
    manifest = json.loads(Path(source['manifest']).read_text())
    answers = {r['id']: r['answer'] for r in verified_rows(manifest['splits']['test']['answers'])}
    replay = {(r['id'], r['readout']): r for r in read_jsonl(Path(cfg['exports']) / source['name'] / 'replay.predictions.jsonl')}
    gold = np.array([answers[i] for i in export['ids']])
    groups = export['groups']
    # Scores are the mean over categories of the selected value's weight (loglik table).
    score = lambda p: torch.einsum('nkv,ckv->nc', p, weights) / weights.shape[1]
    soft_law = (score(q) * scale).softmax(-1).numpy()
    commit = score(torch.nn.functional.one_hot((q - (1 - mask) * 1e9).argmax(-1), q.shape[-1]).double()).argmax(-1).numpy()
    for name, prediction in (('soft', soft_law.argmax(-1)), ('commit', commit)):
        if any(int(p) != replay[i, name]['pred'] for i, p in zip(export['ids'], prediction)):
            raise ValueError(f'recomputed {name} answers differ from the export replay')
    rng = np.random.default_rng(cfg['vote_seed'])
    n_max, n_classes = max(cfg['votes']), weights.shape[0]
    votes = {n: [] for n in cfg['votes']}
    laws = {n: [] for n in cfg['votes']}
    table = weights.float().numpy()
    for start in range(0, len(q), 32):
        chunk = q[start:start + 32].numpy()
        draws = np.stack([sample_labelings(p, n_max, rng) for p in chunk])   # [b, n_max, K]
        # The discrete argmax tool on each draw: one-hot attributes -> species argmax.
        per = table[:, np.arange(q.shape[1])[None, None], draws]              # [C, b, n_max, K]
        species = per.sum(-1).argmax(0)                                        # [b, n_max]
        for row in species:
            for n in cfg['votes']:
                answer, _, law = vote(row[:n].tolist(), rng, classes=n_classes)
                votes[n].append(answer)
                laws[n].append(law)
    correct = {'soft': soft_law.argmax(-1) == gold, 'commit': commit == gold}
    correct |= {f'vote{n}': np.array(votes[n]) == gold for n in cfg['votes']}
    brier = {'soft': np.array([multiclass_brier(p, a) for p, a in zip(soft_law, gold)])}
    brier |= {f'vote{n}': np.array([multiclass_brier(p, a) for p, a in zip(laws[n], gold)]) for n in cfg['votes']}
    extra = {k: {'brier': float(v.mean())} for k, v in brier.items()}
    for n in cfg['votes']:
        extra[f'vote{n}']['brier_minus_soft'] = difference(brier[f'vote{n}'], brier['soft'], groups,
                                                           n_boot=cfg['n_boot'], seed=cfg['bootstrap_seed'])
    db, targets = cub_targets(export, source)
    attributes = {'soft': attribute_scores(q.numpy(), targets)}
    sft_rows = verified_rows(source['sft_predictions'])
    codes = sft_codes(db, source['backbone'], sft_rows)
    order = {i: n for n, i in enumerate(export['ids'])}
    one_hot = np.zeros(q.shape)
    abstained = np.zeros(q.shape[:2], dtype=bool)
    for story, code in codes.items():
        for k in range(q.shape[1]):
            if code is None or code[k] == 0:
                abstained[order[story], k] = True        # unknown or invalid call: no value named
            else:
                one_hot[order[story], k, code[k] - 1] = 1.
    attributes['sft'] = attribute_scores(one_hot, targets) | {
        'unknown_share_on_labelled': float(abstained[targets > 0].mean()),
        'invalid_calls': sum(c is None for c in codes.values())}
    # Context for attribute accuracy: each category's most frequent labelled training value.
    train = np.array([r['attribute_values'] for r in verified_rows(source['train_arguments'])])
    majority = np.zeros(q.shape)
    for k in range(q.shape[1]):
        labelled = train[:, k][train[:, k] > 0]
        majority[:, k, np.bincount(labelled).argmax() - 1] = 1.
    attributes['majority'] = attribute_scores(majority, targets)
    mean_entropy = entropy(q.numpy()).mean(-1)
    result = {'splits': {'Test': {
        'n': len(q), 'readouts': readout_block(correct, groups, cfg, extra),
        'attributes': attributes,
        'entropy_auroc': auroc_interval(mean_entropy, ~correct['soft'], groups, n_boot=cfg['n_boot'],
                                        seed=cfg['bootstrap_seed'])}}}
    return result, None


# ---------------------------------------------------------------- Super-CLEVR

def sampled_map(samples, n):
    """Answer index of the highest joint log-probability legal draw among the first ``n`` (-1: none legal)."""
    drawn = samples['answers'][:, :n].long().numpy()
    logp = samples['logp']
    joint = (logp['program'] + logp['objects'] + logp['parts'] * logp['reads_parts']).double().numpy()[:, :n]
    joint = np.where(drawn >= 0, joint, -np.inf)
    best = joint.argmax(1)
    return np.where(np.isfinite(joint.max(1)), drawn[np.arange(len(drawn)), best], -1)


def superclevr(source, cfg):
    result = {'splits': {}}
    manifest = json.loads(Path(source['manifest']).read_text())
    for split, label in (('test_small', 'ID'), ('test_big', 'OOD')):
        folder = Path(cfg['exports']) / source['name'] / split
        archived = {(r['id'], r['readout']): r for r in verified_rows(source['archived'][split])}
        answers = {r['id']: r['answer'] for r in verified_rows(manifest['splits'][split]['answers'])}
        ids = sorted({i for i, _ in archived})
        groups = [archived[i, 'soft']['group'] for i in ids]
        failure = {'commit_no_answer': float(np.mean([archived[i, 'commit']['pred'] is None for i in ids]))}
        block = {'n': len(ids), 'commit_failure': failure}
        if not (folder / 'samples.pt').exists():
            block['pending'] = 'argument samples not exported'
            result['splits'][label] = block
            continue
        samples = torch.load(folder / 'samples.pt')
        replay = {(r['id'], r['readout']): r for r in read_jsonl(folder / 'replay.predictions.jsonl')}
        vocab = samples['answer_vocab']
        index = {i: n for n, i in enumerate(samples['ids'])}
        if set(index) != set(ids):
            raise ValueError('sampled question pool differs from the archived pool')
        drawn = samples['answers'].long().numpy()
        rng = np.random.default_rng(cfg['vote_seed'])
        name = lambda a: None if a is None or a < 0 else vocab[a]
        predictions = {'soft': [replay[i, 'soft']['pred'] for i in ids], 'commit': [replay[i, 'commit']['pred'] for i in ids]}
        for n in cfg['votes']:
            predictions[f'vote{n}'] = [name(vote(drawn[index[i], :n].tolist(), rng)[0]) for i in ids]
            chosen = sampled_map(samples, n)
            predictions[f'sampled_map{n}'] = [name(chosen[index[i]]) for i in ids]
        correct = {k: [p == answers[i] for p, i in zip(v, ids)] for k, v in predictions.items()}
        failures = samples['commit_failure']
        commit_none = [i for i in ids if replay[i, 'commit']['pred'] is None]
        failure |= {'replay_commit_no_answer': len(commit_none) / len(ids),
                    'unique': sum(failures.get(i) == 'unique' for i in commit_none) / len(ids),
                    'part_of': sum(failures.get(i) == 'part_of' for i in commit_none) / len(ids),
                    'other': sum(failures.get(i) not in ('unique', 'part_of') for i in commit_none) / len(ids)}
        entropy_parts = samples['entropy']
        totals = sum(v[:, 0] for v in entropy_parts.values())
        counts = sum(v[:, 1] for v in entropy_parts.values())
        mean_entropy = (totals / counts).numpy()
        block |= {'readouts': readout_block(correct, groups, cfg), 'commit_failure': failure,
                  'soft_accuracy_archived': float(np.mean([archived[i, 'soft']['pred'] == answers[i] for i in ids])),
                  'entropy_auroc': auroc_interval([mean_entropy[index[i]] for i in ids],
                                                  [not c for c in correct['soft']], groups,
                                                  n_boot=cfg['n_boot'], seed=cfg['bootstrap_seed'])}
        result['splits'][label] = block
    return result, None


TASKS = {'clutrr': clutrr, 'cub': cub, 'superclevr': superclevr}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--only', nargs='*')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    out = Path(cfg['output_dir'])
    summary_path = out / 'summary.json'
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {'sources': {}}
    summary['config'] = cfg | {'path': str(args.config), 'sha256': file_digest(args.config)}
    for source in cfg['sources']:
        if args.only and source['name'] not in args.only:
            continue
        began = time.monotonic()
        result, rows = TASKS[source['task']](source, cfg)
        if rows is not None:
            path = out / source['name'] / 'rows.jsonl'
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            result['rows_file'] = str(path)
        result['seconds'] = time.monotonic() - began
        summary['sources'][source['name']] = result | {'task': source['task'], 'backbone': source['backbone']}
        print(f"{source['name']}: {time.monotonic() - began:.0f}s", flush=True)
        summary_path.write_text(json.dumps(summary, indent=1) + '\n')
    from scripts.eval.readout_diagnostics.tables import write_outputs
    write_outputs(summary, cfg)


if __name__ == '__main__':
    main()

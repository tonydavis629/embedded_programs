"""Correct CLUTRR C2 using Pr[an edge assignment has any legal derivation]."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np

from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from embedded_programs.clutrr.algebra import KinshipAlgebra
from embedded_programs.clutrr.legal_event import _LEGAL, legal_event_probability
from scripts.controls.failure_mass import interval, score_rows


def probability_rows(cfg, family):
    out = Path(cfg['output_dir'])
    directory = Path(cfg['belief_exports'][family])
    summary_path = directory / 'summary.json'
    summary = json.loads(summary_path.read_text())
    descriptor = summary['beliefs']
    if file_digest(descriptor['path']) != descriptor['sha256']:
        raise ValueError('frozen belief export changed')
    rows = read_jsonl(descriptor['path'])
    if len(rows) != 512:
        raise ValueError('expected 512 belief rows')
    partial = out / f'{family}.legal_probabilities.partial.jsonl'
    existing = read_jsonl(partial) if partial.exists() else []
    if [r['id'] for r in existing] != [r['id'] for r in rows[:len(existing)]]:
        raise ValueError('partial probability rows have a different ID prefix')
    with partial.open('a') as handle:
        for i in range(len(existing), len(rows)):
            row = rows[i]
            q = np.asarray(row['edge_beliefs'], dtype=float)
            soft = legal_event_probability(q, tolerance=cfg['probability_tolerance'],
                                           max_assignments=cfg['max_assignments_per_question'],
                                           answer_law=True)
            commit = int(_LEGAL.legal(tuple(int(v) for v in q.argmax(-1))))
            result = {'id': row['id'], 'group': row['group'], 'length': row['length'],
                      'soft': soft, 'commit_legal_event': commit}
            handle.write(json.dumps(result) + '\n')
            if i % 16 == 15:
                handle.flush()
                print(json.dumps({'backbone': family, 'scored_questions': i + 1,
                                  'last_assignment_count': soft['assignments']}), flush=True)
    complete = read_jsonl(partial)
    if len(complete) != 512:
        raise ValueError('incomplete probability evaluation')
    scored = write_jsonl(out / f'{family}.legal_probabilities.jsonl', complete)
    return complete, {'beliefs': descriptor, 'probabilities': scored,
                      'belief_summary': {'path': str(summary_path), 'sha256': file_digest(summary_path)}}


def run(config_path):
    cfg = json.loads(Path(config_path).read_text())
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    selections = {}
    for n in (128, 512):
        path = Path(cfg[f'selected_{n}'])
        selections[n] = [str(r['id']) for r in read_jsonl(path)]
        if len(selections[n]) != n:
            raise ValueError('wrong question selection size')
    if not set(selections[128]) <= set(selections[512]):
        raise ValueError('128 questions are not inside 512')
    records, audits = [], []
    for family in ('qwen', 'gemma'):
        probabilities, source = probability_rows(cfg, family)
        probability_map = {str(r['id']): r for r in probabilities}
        if set(probability_map) != set(selections[512]):
            raise ValueError('belief export covers a different public question set')
        scored_path = (ROOT / f'records/calibration/vote_and_temperature/'
                       f'c2_clutrr_{family}_export/scored.jsonl')
        conditional = read_jsonl(scored_path)
        if any((row['legal_mass'] > 0.) != bool(probability_map[str(row['id'])]['commit_legal_event'])
               for row in conditional if row['readout'] == 'commit'):
            raise ValueError('one-hot legality changed between the frozen replay and edge-belief export')
        source_summary = json.loads(Path(source['belief_summary']['path']).read_text())
        native_summary = json.loads(Path(source_summary['source_summary']).read_text())
        manifest = json.loads(Path(native_summary['training_config']['manifest']).read_text())
        answers = manifest['splits']['test']['answers']
        if file_digest(answers['path']) != answers['sha256']:
            raise ValueError('test scoring source changed')
        support = list(KinshipAlgebra().relations)
        predictions = []
        for row in conditional:
            probability = probability_map[str(row['id'])]
            mass = ((probability['soft']['estimate'] if probability['soft']['answer_law'] is not None
                     else probability['soft']['lower']) if row['readout'] == 'soft'
                    else probability['commit_legal_event'])
            probs = (probability['soft']['answer_law'] if row['readout'] == 'soft'
                     else row['probs'])
            probs = probs if probs is not None else [0.] * len(support)
            index = int(np.argmax(probs))
            pred = support[index] if probs[index] > 0. else None
            predictions.append({'id': row['id'], 'group': row['group'],
                'length': row['length'], 'readout': row['readout'],
                'pred': pred, 'conf': probs[index] if pred is not None else 0.,
                'probs': probs, 'legal_mass': mass})
        prediction_path = out / f'{family}.corrected_predictions.jsonl'
        prediction_desc = write_jsonl(prediction_path, predictions)
        adjusted = score_frozen(prediction_path, answers['path'], task='clutrr',
                                answer_support=support)
        scored_desc = write_jsonl(out / f'{family}.corrected_scored.jsonl', adjusted)
        source |= {'conditional_scored': {'path': str(scored_path), 'sha256': file_digest(scored_path)},
                   'corrected_predictions': prediction_desc, 'corrected_scored': scored_desc,
                   'answers_sha256': answers['sha256'],
                   'numerical_probability_tolerance': cfg['probability_tolerance'],
                   'answer_law_convention': 'For each legal edge assignment, sample uniformly among its legal derivations; then condition the factored edge law on at least one legal derivation.'}
        for mode in ('soft', 'commit'):
            for n in (128, 512):
                result = score_rows('clutrr', family, mode, adjusted,
                                    selections[n], cfg, source)
                row_map = {str(r['id']): r for r in adjusted if r['readout'] == mode}
                chosen = [row_map[k] for k in selections[n]]
                result['failure_mass_interval'] = interval(
                    [1. - r['legal_mass'] for r in chosen],
                    [r['group'] for r in chosen], cfg)
                records.append(result)
        soft = [r['soft'] for r in probabilities]
        audits.append({'backbone': family, 'n': len(soft),
            'mean_legal_event_lower': float(np.mean([r['lower'] for r in soft])),
            'mean_legal_event_upper': float(np.mean([r['upper'] for r in soft])),
            'max_unresolved_mass': max(r['remaining_mass_bound'] for r in soft),
            'assignments_median': statistics.median(r['assignments'] for r in soft),
            'assignments_max': max(r['assignments'] for r in soft),
            'max_answer_law_total_variation_bound': max(
                r['answer_law_total_variation_bound'] for r in soft),
            'mode_assignment_illegal_count': sum(not r['mode_assignment_legal'] for r in soft),
            'commit_illegal_count': sum(not r['commit_legal_event'] for r in probabilities)})
    report = {'config': str(config_path), 'config_sha256': file_digest(config_path),
              'gold_control': str(out / 'gold_control.json'),
              'gold_control_sha256': file_digest(out / 'gold_control.json'),
              'records': records, 'audits': audits,
              'supersedes': 'CLUTRR rows only in 20260923_224500_calibration_controls_c2_fulltop/c2.json',
              'superclevr_status': 'unaffected'}
    (out / 'c2_corrected.json').write_text(json.dumps(report, indent=2) + '\n')
    with (out / 'c2_corrected.csv').open('w') as handle:
        writer = csv.writer(handle)
        writer.writerow(['backbone', 'readout', 'n', 'brier', 'brier_low', 'brier_high',
                         'mcb', 'mcb_low', 'mcb_high', 'mean_failure_mass',
                         'failure_low', 'failure_high',
                         'delta_brier', 'delta_low', 'delta_high'])
        for r in records:
            b,m,f=r['brier'],r['corp']['mcb'],r['failure_mass_interval']
            d=r['unconditional_minus_conditional']['brier']
            writer.writerow([r['backbone'],r['readout'],r['n'],b['mean'],b['low'],b['high'],
                m['mean'],m['low'],m['high'],r['mean_failure_mass'],f['low'],f['high'],
                d['mean'],d['low'],d['high']])
    print(json.dumps({'records': len(records), 'audits': audits}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, required=True)
    run(parser.parse_args().config)

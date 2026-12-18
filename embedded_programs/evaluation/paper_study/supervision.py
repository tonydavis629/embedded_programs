"""The label boundary: training rewards and scoring already frozen predictions only."""
from __future__ import annotations

import json
from pathlib import Path

from embedded_programs.evaluation.paper_study.data import read_jsonl


def answer_correct(task: str, prediction, target) -> bool:
    if prediction is None:
        return False
    if task == "gsm8k":
        from embedded_programs.evaluation.answers import arith_correct
        return arith_correct(prediction, target)
    return prediction == target


def analysis_annotations(task, target):
    """Coarse reference strata for data auditing/scored exports, never predictor inputs."""
    if task != 'superclevr':
        return {}
    text = str(target)
    band = ('0-3' if int(text) <= 3 else '4+') if text.isdecimal() else 'not_count'
    return {'analysis_count_range': band}


def same_answer_class(task, prediction, target):
    """Categorical NLL uses exact numeric classes, not accuracy's tolerance bands."""
    if task == 'gsm8k':
        from embedded_programs.evaluation.answers import decimal_number
        value = decimal_number(prediction)
        return value is not None and value == decimal_number(target)
    return answer_correct(task, prediction, target)


def score_frozen(prediction_path, answer_path, *, task, answer_support=None):
    """Score frozen outputs inside the label boundary; never export reference answers.

    Optional public answer support gives the order of saved ``probs``. Export its
    mass on the observed answer as a sufficient statistic for downstream log loss.
    Missing distributions stay missing; an empty saved law assigns zero mass.
    """
    predictions = read_jsonl(prediction_path)
    if any(any(key in r for key in ('analysis_count_range', 'observed_probability', 'observed_count'))
           for r in predictions):
        raise ValueError('analysis-only scoring fields cannot be supplied in a prediction')
    answers = {r["id"]: r["answer"] for r in read_jsonl(answer_path)}
    if not {r["id"] for r in predictions} <= answers.keys():
        raise ValueError("prediction IDs not present in the declared scoring pool")
    scored = []
    for row in predictions:
        target = answers[row['id']]
        record = {**row, 'correct': answer_correct(task, row['pred'], target),
                  **analysis_annotations(task, target)}
        support = row.get('answer_support', answer_support)
        if support is not None and 'probs' in row:
            record['observed_probability'] = sum(p for answer, p in
                zip(support, row['probs'], strict=True) if same_answer_class(task, answer, target))
        if support is not None and 'answer_counts' in row:
            record['observed_count'] = sum(n for answer, n in
                zip(support, row['answer_counts'], strict=True) if same_answer_class(task, answer, target))
        scored.append(record)
    return scored


def adjudicate_legacy_pair(rows, groups):
    """Isolated one-time scoring of archived, already frozen CUB predictions.

    These archives bundled labels with predictions. Export only predictions, correctness
    and public group IDs; downstream paired metrics never receive the reference values.
    Their historical outputs are class IDs, so equality is exact.
    """
    if len(rows) != len(groups):
        raise ValueError('legacy predictions and public grouping pool differ')
    clean = []
    for i, (row, group) in enumerate(zip(rows, groups)):
        for old, mode in (('weighted', 'soft'), ('commit', 'commit')):
            correct = row[old]['pred'] == row['gold'] if 'gold' in row else row[old + '_correct']
            if old + '_correct' in row and correct != row[old + '_correct']:
                raise ValueError('archived correctness disagrees with its scoring record')
            clean.append({'id': str(row.get('id', i)), 'group': str(group), 'readout': mode,
                          'pred': row[old]['pred'], 'conf': row[old]['conf'], 'correct': bool(correct)})
    return clean

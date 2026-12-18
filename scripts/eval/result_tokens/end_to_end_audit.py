"""Offline reference audit of already frozen generated text; never runs a model."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from embedded_programs.result_tokens.end_to_end import paired_metrics
from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.result_tokens.data import number_text, read_jsonl
from scripts.eval.result_tokens.adherence import answer_matches


def reference_text(task, answer, vocabulary):
    """Render references only after generation, with the dataset's public answer names."""
    if answer is None:
        return None
    if task == 'sat':
        return 'SAT' if answer else 'UNSAT'
    if task == 'cub':
        return vocabulary[int(answer)]
    if task == 'gsm8k':
        return number_text(answer)
    return str(answer)



def program_matches_published(task, solver_answer, prediction, vocabulary):
    """Matching failure states establish replay agreement, never answer correctness."""
    expected = reference_text(task, prediction, vocabulary)
    actual = None if solver_answer == 'UNRESOLVED' else solver_answer
    return (actual is None and expected is None) or answer_matches(actual, expected, task)


def audit_frozen(cfg, generation, vocabulary=None):
    """Read separate answer keys only after validating the frozen generation checksum."""
    path = Path(generation['path'])
    if file_digest(path) != generation['sha256']:
        raise ValueError('frozen generation checksum mismatch')
    records = read_jsonl(path)
    manifest = json.loads(Path(cfg['manifest']).read_text())
    spec = manifest['splits'][cfg['evaluation_split']]
    if file_digest(spec['inputs']['path']) != spec['inputs']['sha256']:
        raise ValueError('public pool checksum mismatch')
    if file_digest(spec['answers']['path']) != spec['answers']['sha256']:
        raise ValueError('reference audit checksum mismatch')
    labels = {r['id']: r['answer'] for r in read_jsonl(spec['answers']['path'])}
    public = {r['id']: r for r in read_jsonl(spec['inputs']['path'])}
    correct, program_correct, adherent = [], [], []
    for row in records:
        row['group'] = public[row['id']].get('metadata', {}).get('group', row['id'])
        expected = reference_text(cfg['task'], labels[row['id']], vocabulary)
        correct.append(answer_matches(row['spoken_answer'], expected, cfg['task']))
        program_correct.append(answer_matches(row['solver_answer'], expected, cfg['task']))
        adherent.append(answer_matches(row['spoken_answer'], row['solver_answer'], cfg['task']))
    result = paired_metrics(records, cfg['task'], cfg['published_accuracy'], correct,
                           replicates=cfg.get('bootstrap_replicates', 2000), seed=cfg['bootstrap_seed'])
    if cfg.get('program_accuracy_ci'):
        # Reuse the same public-group resamples for the same-forward program score.
        result['program_accuracy'] = paired_metrics(records, cfg['task'], cfg['published_accuracy'],
            program_correct, replicates=cfg.get('bootstrap_replicates', 2000),
            seed=cfg['bootstrap_seed'])['direct_accuracy']
    result['frozen_generations'] = generation
    result['reference_artifact'] = spec['answers']
    n_correct = sum(program_correct)
    result['reference_diagnostics'] = {
        'subset_program_accuracy': n_correct / len(records),
        'speaker_corrects_program_error': sum(c and not p for c, p in zip(correct, program_correct)),
        'speaker_harms_correct_program': sum(p and not c for c, p in zip(correct, program_correct)),
        'adherence_when_program_correct': sum(a and p for a, p in zip(adherent, program_correct))/n_correct if n_correct else None,
        'adherence_when_program_wrong': sum(a and not p for a, p in zip(adherent, program_correct))/(len(records)-n_correct)
                                      if n_correct < len(records) else None}
    if cfg.get('published_predictions'):
        artifact = cfg['published_predictions']
        if file_digest(artifact['path']) != artifact['sha256']:
            raise ValueError('published predictions checksum mismatch')
        previous = {r['id']: r for r in read_jsonl(artifact['path']) if r.get('readout') == cfg.get('readout', 'soft')}
        matches = [program_matches_published(cfg['task'], row['solver_answer'],
                    previous[row['id']]['pred'], vocabulary)
                   for row in records]
        result['program_agreement_with_published'] = sum(matches) / len(matches)
        result['program_disagreement_ids'] = [r['id'] for r, match in zip(records, matches) if not match]
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    request = json.loads(args.config.read_text())
    result = audit_frozen(request['evaluation'], request['generations'], request.get('vocabulary'))
    output = Path(request['output'])
    temporary = output.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(result, indent=2)+'\n')
    temporary.replace(output)

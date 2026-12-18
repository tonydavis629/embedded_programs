"""Audit user-requested shorter prefixes while preserving the training trajectory."""
import json
import math
from pathlib import Path

from embedded_programs.evaluation.paper_study.data import file_digest


# Fields that change only how the same update is computed, never what it computes:
# the optimizer sees the same examples and the same rollouts either way.
THROUGHPUT_FIELDS = {'gen_batch', 'micro_batch'}

EXPOSURE_FIELDS = {'training_allocation_presentations', 'equal_data_target',
                   'comparison_presentations', 'selected_presentations'}
NOTE_FIELDS = {'selection_note', 'checkpoint_selection', 'equal_data_design'}


def verify_resume_config(cfg, previous, *, completed):
    """Only an explicit, source-verified reduction may revise the stopping budget.

    Constant-rate prefixes can be shortened without changing prior updates. Time
    or update schedules are excluded because a new endpoint can change the curve.
    Every other training setting remains subject to the normal equality check.
    """
    runtime = {'resume', 'device', 'config_path'}
    if not cfg.get('time_schedule', False) and not previous.get('time_schedule', False):
        runtime.update(('snapshot_steps', 'stop_after_presentations', 'clock_marks', 'clock_marks_file'))
    throughput = cfg.get('throughput_revision')
    carried = THROUGHPUT_FIELDS | {'throughput_revision', 'gen_batch_fallbacks'}
    changed = {f for f in THROUGHPUT_FIELDS if cfg.get(f) != previous.get(f)}
    if changed:
        if not throughput or not throughput.get('authorization'):
            raise ValueError('throughput revision requires recorded authorization')
        source = throughput['source_config']
        if file_digest(source['path']) != source['sha256']:
            raise ValueError('throughput revision source config changed')
        recorded = json.loads(Path(source['path']).read_text())
        normalize = lambda c: {k: v for k, v in c.items() if k not in runtime | carried}
        if normalize(recorded) != normalize(previous):
            raise ValueError('throughput revision source differs from the paused run')
        # Each changed field is declared from -> to, so the record alone explains the new speed.
        declared = throughput.get('fields') or {}
        if set(declared) != changed:
            raise ValueError('throughput revision must declare exactly the fields it changes')
        for field in changed:
            if (declared[field].get('from') != previous.get(field) or declared[field].get('to') != cfg.get(field)
                    or cfg[field] <= previous[field]):
                raise ValueError(f'throughput revision must record an increase for {field}')
        fallbacks = cfg.get('gen_batch_fallbacks', [])
        if fallbacks != sorted(set(fallbacks), reverse=True) or any(
                not isinstance(b, int) or not 0 < b < cfg['gen_batch'] for b in fallbacks):
            raise ValueError('generation batch fallbacks must be smaller and descending')
        runtime |= carried
    elif throughput != previous.get('throughput_revision'):
        raise ValueError('throughput revision did not change any throughput field')
    revision = cfg.get('budget_revision')
    changed = revision != previous.get('budget_revision')
    if changed:
        if not revision or not revision.get('authorization'):
            raise ValueError('budget revision requires recorded authorization')
        source = revision['source_config']
        if file_digest(source['path']) != source['sha256']:
            raise ValueError('budget revision source config changed')
        recorded = json.loads(Path(source['path']).read_text())
        normalize = lambda c: {k: v for k, v in c.items() if k not in runtime}
        if normalize(recorded) != normalize(previous):
            raise ValueError('budget revision source differs from the paused run')
        if any(c.get('time_schedule') or c.get('update_schedule') for c in (cfg, previous)):
            raise ValueError('budget reduction requires a fixed learning-rate trajectory')
        target = revision['target_presentations']
        old_target = min(max(previous['data_marks']), previous['max_steps'] * previous['batch_size'])
        if not isinstance(target, int) or not completed < target < old_target:
            raise ValueError('new budget must shorten the unfinished training prefix')
        if cfg['data_marks'] != [target] or cfg['max_steps'] != math.ceil(target / previous['batch_size']):
            raise ValueError('revised marks and update count do not match the requested prefix')
        if any(cfg.get(k) != target for k in EXPOSURE_FIELDS if k in previous or k in cfg):
            raise ValueError('revised exposure metadata does not match the requested prefix')
        runtime |= {'budget_revision', 'max_steps', 'data_marks'} | EXPOSURE_FIELDS | NOTE_FIELDS
    comparable = lambda c: {k: v for k, v in c.items() if k not in runtime}
    if comparable(cfg) != comparable(previous):
        raise ValueError('resume configuration changed the frozen protocol')

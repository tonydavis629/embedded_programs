"""Choose data and compute curve checkpoints using training records and development only."""
import json
import math
from pathlib import Path

from embedded_programs.evaluation.paper_study.data import digest, file_digest


def compare_replay(before, after):
    """Compare an earlier frozen evaluation with replay; reference labels are unnecessary."""
    def indexed(rows):
        result = {(r['id'], r['readout']): r for r in rows}
        if len(result) != len(rows):
            raise ValueError('replay coverage contains duplicate predictions')
        return result
    old, new = indexed(before), indexed(after)
    if old.keys() != new.keys() or not old:
        raise ValueError('replay coverage differs from the earlier evaluation')
    return {'n': len(old), 'changed_answers': sum(old[k]['pred'] != new[k]['pred'] for k in old),
            'max_absolute_confidence_change': max(abs(old[k]['conf'] - new[k]['conf']) for k in old)}


def cross_host_allowance(replay, tolerance, host_identity, changed_training_sources, environment_reason=None):
    """Accept a replay that is not bit-exact only for a declared transfer between machines.

    Two cards reach different last bits from the same weights and inputs, so a checkpoint
    trained on one machine cannot reproduce its own development pass exactly on another.
    The tolerance is declared in the evaluation config before any test scoring and applies
    only when the base identity receipt shows another host's fingerprint of the same content.
    Training source files that changed since the run are recorded with the result, not refused:
    this tree is shared and is edited while evaluations run.
    On the same host the tolerance applies only when the config names the training-environment
    difference that explains the drift (`replay_tolerance_reason`, e.g. training hid causal_conv1d
    and evaluation has it); the reason is recorded with the measured drift.
    """
    if replay['changed_answers'] == 0 and replay['max_absolute_confidence_change'] <= 1e-3:
        return {'replay_reproduction': 'exact'}
    if not tolerance:
        raise ValueError('development predictions changed during replay; inspect evaluator/source differences')
    if environment_reason is not None and not (isinstance(environment_reason, str) and environment_reason.strip()):
        raise ValueError('replay_tolerance_reason must name the training-environment difference')
    if host_identity is None and environment_reason is None:
        raise ValueError('a cross-host replay tolerance covers only a transfer between hosts')
    changed = replay['changed_answers'] / replay['n']
    if (changed > tolerance['max_changed_fraction']
            or replay['max_absolute_confidence_change'] > tolerance['max_absolute_confidence_change']):
        raise ValueError('development replay drift exceeds the declared cross-host tolerance')
    if host_identity is None:
        return {'replay_reproduction': 'within_declared_tolerance_for_training_environment', 'tolerance': tolerance,
                'changed_fraction': changed, 'replay_tolerance_reason': environment_reason,
                'changed_training_source_files': changed_training_sources}
    return {'replay_reproduction': 'within_declared_cross_host_tolerance', 'tolerance': tolerance,
            'changed_fraction': changed, 'host_base_identity': host_identity,
            'changed_training_source_files': changed_training_sources}


def load_study(directories, *, allow_unfinished=False, resolve=Path, record_name=None):
    """Verify public pools; exact data evaluations may use an unfinished final run.

    A paused long run still has immutable earlier data checkpoints. Compute curves
    retain their requirement for a finished summary and all development selections.
    Training labels are never opened by either mode.
    """
    records = []
    for directory in directories:
        directory = Path(directory).resolve()
        source_path = directory / (record_name or 'summary.json')
        if allow_unfinished and not resolve(source_path).exists():
            source_path = directory / 'run.json'
        summary = json.loads(resolve(source_path).read_text())
        cfg = summary['config']
        if cfg['phase'] != 'final':
            raise ValueError('budget curves require final runs, not pilots')
        manifest = json.loads(resolve(cfg['manifest']).read_text())
        if summary.get('manifest_hash', digest(manifest)) != digest(manifest):
            raise ValueError('training manifest changed after the run')
        for entry in manifest['splits'].values():
            if file_digest(resolve(entry['inputs']['path'])) != entry['inputs']['sha256']:
                raise ValueError('public pool changed after training')
        records.append({'directory': str(directory), 'config': cfg, 'summary': summary, 'manifest': manifest,
            'record_path': str(source_path), 'record_sha256': file_digest(resolve(source_path)),
            'pool': {s: {'inputs': v['inputs']['sha256'], 'answers': v['answers']['sha256'], 'n': v['n']}
                     for s, v in manifest['splits'].items()},
            'accounting': json.loads(resolve(directory / 'accounting.json').read_text())})
    return records


def discarded_presentations(cfg):
    """Count recorded training checks and failed attempts outside the retained stream."""
    return sum((p['completed_presentations'] if 'completed_presentations' in p else p['presentations'])
               + p.get('partial_batch_presentations', 0) for p in cfg.get('prior_attempts', []))


def fixed_data_schedule(record, presentations):
    """Select an exact saved data checkpoint, independent of scores or compute caps.

    This evaluates one fitted model. A later cohort comparison must independently
    verify that the other methods use the same data and presentation count.
    """
    matching = [c for c in record['accounting']['checkpoints'] if c['examples'] == presentations]
    if len(matching) != 1:
        raise ValueError('requested exact data checkpoint is missing or ambiguous')
    cfg = record['config']
    prior = discarded_presentations(cfg)
    return {'views': [{'name': f'data_{presentations}', 'kind': 'data', 'presentations': presentations,
        'selection': 'exact training-stream count; no development/test score selection',
        'checkpoint': matching[0], 'attempt_inclusive_presentations': presentations + prior}],
        'common_data_marks': [presentations], 'discarded_attempt_presentations': {cfg['method']: prior},
        'comparison_runs': [record['directory']], 'attempt_inclusive_data_matched': None,
        'data_scope': 'one frozen fitted model; equal-data cohort matching is checked at aggregation',
        'data_caveat': 'Retained-stream exposure excludes separately reported discarded attempts and pilots.'}


def clock_mark_schedule(record, seconds):
    """The checkpoint a training run saved at its declared `clock_marks` entry: the first
    completed update whose cumulative training clock crossed `seconds`. No score selection."""
    mark = f'clock_{seconds:g}s'
    matching = [c for c in record['accounting']['checkpoints'] if mark in c.get('marks', [])]
    if len(matching) != 1:
        raise ValueError('requested clock mark checkpoint is missing or ambiguous')
    plan = fixed_data_schedule(record, matching[0]['examples'])
    return plan | {'views': [{'name': mark, 'kind': 'training_clock', 'ceiling_seconds': seconds,
        'checkpoint': matching[0], 'presentations': matching[0]['examples'],
        'selection': 'first completed update crossing the declared training-clock mark; no score selection'}]}


def smallest_full_budget(observations):
    """Use the cheapest full run; unfinished runs cannot win after passing its cost."""
    finished = {method: row['full_seconds'] for method, row in observations.items()
                if row['full_seconds'] is not None}
    if not finished:
        return {'certified': False, 'pending_methods': list(observations)}
    anchor = min(finished, key=finished.get)
    target = finished[anchor]
    pending = [m for m, r in observations.items()
               if r['full_seconds'] is None and r['elapsed_seconds'] < target]
    return {'cutoff_seconds': target, 'anchor_method': anchor, 'full_costs_seconds': finished,
            'fractions_of_full_cost': {m: target / seconds for m, seconds in finished.items()},
            'pending_methods': pending, 'certified': not pending}


def crossing_checkpoint(directory, checkpoints, cutoff):
    """The first completed update at the cutoff, with its measured overshoot."""
    history = Path(directory) / 'history.jsonl'
    if not history.exists():
        return None, False
    # A running writer may not have finished the last JSON line yet.
    lines = history.read_text().splitlines(keepends=True)
    for line in lines:
        if not line.endswith('\n'):
            continue
        row = json.loads(line)
        total = row['budget']['seconds'] + row['budget']['initial_seconds']
        if total >= cutoff:
            c = next((c for c in checkpoints if c['step'] == row['step']), None)
            if c:
                c = c | {'budget_seconds': c['seconds'], 'cutoff_seconds': cutoff,
                         'cutoff_overshoot_seconds': c['seconds'] - cutoff,
                         'last_step_seconds': row['seconds']}
            return c, True
    return None, False


def fixed_training_clock_schedule(record, spec):
    """Use main's minimum-full-cost and first-crossing rules on local records.

    This is an approximate training-clock comparison: actual one-update
    overshoot and GPU type remain explicit, never hardware-normalized FLOPs.
    """
    cfg = record['config']
    if any(spec[k] != cfg[k] for k in ('task', 'backbone')):
        raise ValueError('training-clock dataset/backbone mismatch')
    target = spec['data_presentations']
    if cfg['data_marks'] != [target]:
        raise ValueError('training-clock iso-data exposure mismatch')
    costs = dict(spec['full_cost_seconds'])
    method = cfg['method']
    if set(costs) != {'SPACE', 'SFT', 'GRPO'} or any(costs[m] is None for m in costs if m != method):
        raise ValueError('other methods need completed full iso-data costs')
    actual = record['summary']['budget']
    local_cost = actual['initial_seconds'] + actual['seconds']
    finished = actual['examples'] == target
    costs[method] = local_cost if finished else None
    if any(not math.isfinite(c) or c <= 0 for c in costs.values() if c is not None):
        raise ValueError('full costs must be finite positive seconds')
    observations = {m: {'full_seconds': c, 'elapsed_seconds': local_cost if m == method else c}
                    for m, c in costs.items()}
    budget = smallest_full_budget(observations)
    if not budget['certified']:
        raise ValueError('unfinished method lower bound cannot yet freeze the common budget')
    ceiling = budget['cutoff_seconds']
    checkpoint, _ = crossing_checkpoint(record['directory'], record['accounting']['checkpoints'], ceiling)
    if checkpoint is None:
        raise ValueError('exact first-crossing checkpoint is missing; never substitute later weights')
    # Keep the original accounting entry and exact-data view so main's verified
    # result importer can read the same evaluation without relabeling weights.
    data_plan = fixed_data_schedule(record, checkpoint['examples'])
    original = data_plan['views'][0]['checkpoint']
    return data_plan | {'views': [{'name': 'training_clock_min_full', 'kind': 'training_clock',
        'ceiling_seconds': ceiling, 'checkpoint': original,
        'selection': 'First completed update crossing minimum full iso-data cost; no score selection.',
        'cutoff_overshoot_seconds': checkpoint['cutoff_overshoot_seconds'],
        'last_step_seconds': checkpoint['last_step_seconds'],
        'budget_fraction_of_full_run': ceiling / local_cost if finished else None}] + data_plan['views'],
        'compute_unit': 'training_clock_seconds', 'hardware_normalized': False,
        'comparison_runs': [record['directory']],
        'full_cost_seconds': costs, 'full_run_budget': budget,
        'local_measured_cost_lower_bound': local_cost,
        'local_full_iso_data_finished': finished, 'budget_specification': spec,
        'execution_host': cfg.get('execution_host'),
        'cost_scope': 'CUDA-synchronized training including GRPO rollouts plus initialization/upstream work. Evaluation and checkpoint writing are separate.',
        'checkpoint_scope': 'First-crossing saved update from main; actual overshoot is reported, so matching is approximate.'}


def evaluation_schedule(records, target):
    """Freeze each compute prefix's development winner and exact common data checkpoints.

    Failed-attempt exposures are additional to the weights' own example stream. Expose
    both counts; matching the latter must never be advertised as matching all attempts.
    No test predictions, scores, or answer files are inputs to this function.
    """
    methods = [r['config']['method'] for r in records]
    if sorted(methods) != ['GRPO', 'SFT', 'SPACE']:
        raise ValueError('each comparison requires exactly SPACE, GRPO and argument SFT')
    # These historical curves use seconds, not arithmetic. They cannot compare
    hardware = []
    for record in records:
        config = record['config']
        devices = config.get('execution_host', {}).get('devices', [])
        device = config.get('device', 'cuda:0')
        index = int(device.split(':')[-1]) if device.startswith('cuda:') else 0
        hardware.append(next((d['name'] for d in devices if d['gpu'] == index), None))
    if len(set(hardware)) > 1:
        raise ValueError('wall-time budgets cannot match different or partially unknown hardware; use audited arithmetic budgets')
    reference = records[0]
    for record in records:
        if record['pool'] != reference['pool']:
            raise ValueError('comparison public/answer pool mismatch')
        for key in ('task', 'backbone', 'seed', 'cap_seconds', 'data_marks', 'validation_limit'):
            if record['config'][key] != reference['config'][key]:
                raise ValueError(f'comparison protocol mismatch: {key}')
    selected = next(r for r in records if r['directory'] == target)
    cfg = selected['config']
    prior = {r['config']['method']: discarded_presentations(r['config']) for r in records}
    common = set(cfg['data_marks'])
    for record in records:
        common &= {c['examples'] for c in record['accounting']['checkpoints'] if c['seconds'] <= cfg['cap_seconds']}
    checkpoints = {c['path']: c for c in selected['accounting']['checkpoints']}
    selection = selected['accounting']['selection']
    if [s['mark'] for s in selection] != [f'compute_{p}' for p in (25, 50, 75, 100)]:
        raise ValueError('all four development selection points must have finished')
    views, prefix = [], []
    for entry, percent in zip(selection, (25, 50, 75, 100)):
        ceiling = cfg['cap_seconds'] * percent / 100
        checkpoint = checkpoints[entry['path']]
        if entry['seconds'] > ceiling or checkpoint['seconds'] > ceiling:
            raise ValueError('development checkpoint exceeds its compute ceiling')
        prefix.append(entry)
        winner = max(prefix, key=lambda s: s['validation_acc'])  # First wins an exact tie, as in training.
        views.append({'name': f'compute_{percent}', 'kind': 'compute', 'ceiling_seconds': ceiling,
            'selection': 'best development accuracy among prescribed checkpoints available by this ceiling',
            'checkpoint': checkpoints[winner['path']], 'development_accuracy': winner['validation_acc']})
    for n in sorted(common):
        matching = [c for c in checkpoints.values() if c['examples'] == n and c['seconds'] <= cfg['cap_seconds']]
        if len(matching) != 1:
            raise ValueError('ambiguous weights at an exact data checkpoint')
        views.append({'name': f'data_{n}', 'kind': 'data', 'presentations': n,
                      'selection': 'exact training-stream presentation count; no accuracy selection', 'checkpoint': matching[0]})
    for view in views:
        view['attempt_inclusive_presentations'] = view['checkpoint']['examples'] + prior[cfg['method']]
    return {'views': views, 'common_data_marks': sorted(common), 'discarded_attempt_presentations': prior,
        'compute_unit': 'wall_seconds', 'iso_compute_matched': False,
        'compute_scope': 'Historical wall-time curves only; no audited arithmetic compute matching.',
        'attempt_inclusive_data_matched': len(set(prior.values())) == 1,
        'comparison_runs': [r['directory'] for r in records],
        'data_scope': 'common completed question-presentation checkpoints within this backbone and training seed',
        'final_seed_aggregation': 'restrict again to the common completed data marks across every reported training seed',
        'data_caveat': 'Equal checkpoint-stream exposure does not erase discarded-attempt exposures or equalize GRPO rollouts.'}


def stratified_sample(rows, *, n, stratify=None):
    """A fixed sample of public inputs, proportional per public metadata stratum (or one stratum).

    Order inside a stratum is the hash of the public ID, so the sample never depends on
    answers or predictions. Rounding remainders go to the largest fractional shares.
    """
    strata = {}
    for row in sorted(rows, key=lambda r: digest(r['id'])):
        strata.setdefault(row['metadata'][stratify] if stratify else None, []).append(row)
    if n >= len(rows):
        return list(rows)
    shares = {key: n * len(group) / len(rows) for key, group in strata.items()}
    counts = {key: int(share) for key, share in shares.items()}
    for key in sorted(shares, key=lambda k: (counts[k] - shares[k], str(k)))[:n - sum(counts.values())]:
        counts[key] += 1
    return [row for key, group in strata.items() for row in group[:counts[key]]]


def evaluation_pool(rows, cfg):
    """Select a public-ID sample first, then disjoint digest shards of that fixed pool."""
    if 'test_sample' in cfg:
        rows = stratified_sample(rows, **cfg['test_sample'])
    if 'shard' in cfg:
        index, count = cfg['shard']
        if type(index) is not int or type(count) is not int or not 0 <= index < count:
            raise ValueError('shard must be [index, count] with 0 <= index < count')
        rows = [r for r in rows if int(digest(r['id']), 16) % count == index]
    return sorted(rows, key=lambda r: digest(r['id']))

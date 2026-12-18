"""Verify completed comparison exports using public inputs and frozen outcomes only."""
import json
import math
from pathlib import Path

from embedded_programs.evaluation.checkpoints import evaluation_schedule, load_study
from embedded_programs.evaluation.confidence_calibration import apply_calibrator, fit_calibrator
from embedded_programs.evaluation.paper_study.data import digest, file_digest, load_inputs, read_jsonl
from embedded_programs.evaluation.paper_study.protocol import supervision_record


METHODS = ('SPACE', 'GRPO', 'SFT')
COMPUTE_VIEWS = tuple(f'compute_{p}' for p in (25, 50, 75, 100))


def load_cohort(directories, seeds):
    """One task/backbone, exactly every declared method/seed, no best-seed selection."""
    if sorted(seeds) != [0, 1, 2]:
        raise ValueError('final paper comparison requires declared seeds 0, 1, 2')
    records = {}
    for directory in directories:
        path = Path(directory) / 'summary.json'
        result = json.loads(path.read_text())
        if result['status'] != 'complete' or result['training_updates'] != 0:
            raise ValueError('comparison requires completed frozen evaluations with zero training updates')
        cfg = result['training_config']
        key = (cfg['seed'], cfg['method'])
        if key in records:
            raise ValueError(f'duplicate method/seed evaluation: {key}')
        records[key] = {'result': result, 'path': str(path.resolve()), 'sha256': file_digest(path)}
    if set(records) != {(s, m) for s in seeds for m in METHODS}:
        raise ValueError('incomplete seed/method coverage; all three methods and seeds are required')
    training_dirs = [str(Path(r['result']['config']['run_dir']).resolve()) for r in records.values()]
    training = {r['directory']: r for r in load_study(training_dirs)}
    reference = next(iter(training.values()))
    evaluation_reference = next(iter(records.values()))['result']['config']
    protocol = ('task', 'backbone', 'cap_seconds', 'data_marks', 'validation_limit', 'lora_rank', 'protocol_version')
    for record in records.values():
        result = record['result']
        source = training[str(Path(result['config']['run_dir']).resolve())]
        cfg = source['config']
        if result['training_config'] != cfg:
            raise ValueError('evaluation training config differs from original run')
        if source['pool'] != reference['pool']:
            raise ValueError('frozen pools differ across fitted seeds')
        for key in protocol:
            if cfg[key] != reference['config'][key]:
                raise ValueError(f'cross-seed comparison protocol mismatch: {key}')
        for key in ('calibration_ridge', 'inference_profile'):
            if result['config'].get(key) != evaluation_reference.get(key):
                raise ValueError(f'cross-seed evaluation protocol mismatch: {key}')
        supervision = supervision_record(cfg)
        if result['supervision'] != supervision:
            raise ValueError('recorded supervision differs from the training declaration')
        if cfg['method'] in ('SPACE', 'GRPO') and (supervision['program_supervised'] or not supervision['answer_supervised']):
            raise ValueError('new matched SPACE/GRPO comparisons require answer-only supervision')
        if file_digest(Path(source['directory']) / 'summary.json') != result['training_summary_sha256']:
            raise ValueError('training summary hash changed after evaluation')
        same_seed = [r for r in training.values() if r['config']['seed'] == cfg['seed']]
        expected_dirs = {r['directory'] for r in same_seed}
        if set(result['comparison_record_sha256']) != expected_dirs:
            raise ValueError('comparison accounting coverage differs from declared methods')
        for directory, hashes in result['comparison_record_sha256'].items():
            for name in ('summary.json', 'accounting.json'):
                if file_digest(Path(directory) / name) != hashes[name]:
                    raise ValueError('comparison accounting hash changed after evaluation')
        # Reconstruct development-only choices, preserving the original comparison order.
        study = [training[str(Path(p).resolve())] for p in result['config']['comparison_runs']]
        schedule = evaluation_schedule(study, source['directory'])
        if schedule != result['schedule']:
            raise ValueError('evaluation schedule differs from development-only training accounting')
        views = {}
        expected = {v['name']: v for v in schedule['views']}
        for entry in result['evaluations']:
            for view in entry['views']:
                if view in views or view not in expected or entry['checkpoint'] != expected[view]['checkpoint']:
                    raise ValueError('evaluated checkpoint/view coverage differs from the frozen schedule')
                views[view] = entry
        if set(views) != set(expected):
            raise ValueError('incomplete evaluated checkpoint coverage')
        record.update(source=source, views=views)
    common = set.intersection(*(set(r['result']['schedule']['common_data_marks']) for r in records.values()))
    return records, sorted(common)


class FrozenOutputs:
    """Verify every exported row against its public pool before any slicing or averaging.

    Answer keys are never read. The scored artifact is the correctness authority; its
    prediction fields must agree exactly with the separately frozen input-only export.
    Calibration is independently replayed from development correctness, not test labels.
    """

    def __init__(self, manifest, validation_limit, *, resolve=Path):
        self.resolve = resolve
        self.task, self.count_ranges = manifest['task'], {}
        self.tests = {s: load_inputs(manifest, s) for s in manifest['splits'] if s.startswith('test')}
        self.development = sorted(load_inputs(manifest, 'validation'), key=lambda r: digest(r['id']))[:validation_limit]
        self.cache = {}

    def read(self, descriptor):
        key = (descriptor['path'], descriptor['sha256'])
        if key not in self.cache:
            if file_digest(self.resolve(descriptor['path'])) != descriptor['sha256']:
                raise ValueError('frozen output hash changed')
            self.cache[key] = read_jsonl(self.resolve(descriptor['path']))
        return self.cache[key]

    @staticmethod
    def indexed(rows, public, modes, *, scored):
        pool = {r['id']: r for r in public}
        expected = {(i, mode) for i in pool for mode in modes}
        indexed = {(r['id'], r['readout']): r for r in rows}
        if len(indexed) != len(rows) or set(indexed) != expected:
            raise ValueError('frozen prediction coverage differs from full public pool')
        for (identifier, _), row in indexed.items():
            if any(row.get(k) != v for k, v in pool[identifier]['metadata'].items()):
                raise ValueError('frozen prediction metadata differs from the public pool')
            # Summing normalized float64 formula weights can overshoot one by
            # a few ulps. Verify within roundoff without changing frozen values.
            tolerance = 8 * math.ulp(1.0)
            if not math.isfinite(row['conf']) or not -tolerance <= row['conf'] <= 1 + tolerance:
                raise ValueError('frozen confidence is not a probability')
            if scored and (type(row['correct']) is not bool or (row['pred'] is None and row['correct'])):
                raise ValueError('invalid frozen correctness; failed outputs must remain incorrect')
        return indexed

    def checkpoint(self, record, entry, *, completed_splits=None):
        """Verify full coverage, or explicitly named complete splits of an active run."""
        modes = ('soft', 'commit') if record['source']['config']['method'] == 'SPACE' else ('text',)
        expected = set(self.tests) if completed_splits is None else set(completed_splits)
        if not expected or not expected <= set(self.tests):
            raise ValueError('completed test splits must be declared in the manifest')
        if set(entry['splits']) != expected:
            raise ValueError('evaluated test split coverage differs from manifest')
        dev = self.read(entry['development_scored'])
        self.indexed(dev, self.development, modes, scored=True)
        fitted = {}
        for mode in modes:
            fitted[mode] = fit_calibrator([r for r in dev if r['readout'] == mode], split='validation',
                ridge=record['result']['config']['calibration_ridge'])
            saved = entry['calibrators'][mode]
            for key, value in fitted[mode].items():
                equal = math.isclose(value, saved[key], rel_tol=1e-8, abs_tol=1e-10) if isinstance(value, float) else value == saved[key]
                if not equal:
                    raise ValueError('calibrator does not replay from recorded development outcomes')
        # The development pool is already verified above and fits the calibrators, so it is
        # published raw only: a calibrated reading of it would be in-sample.
        outputs = {'development': {'raw': list(self.indexed(dev, self.development, modes, scored=True).values())}}
        for split, public in self.tests.items():
            if split not in expected:
                continue
            info = entry['splits'][split]
            frozen = self.indexed(self.read(info['predictions']), public, modes, scored=False)
            raw = self.indexed(self.read(info['raw_scored']), public, modes, scored=True)
            calibrated = self.indexed(self.read(info['calibrated_scored']), public, modes, scored=True)
            for key, prediction in frozen.items():
                scored_fields = {'correct': raw[key]['correct']}
                if self.task == 'superclevr':
                    band = raw[key].get('analysis_count_range')
                    bands = self.count_ranges.setdefault(split, {})
                    if band not in {'0-3', '4+', 'not_count'} or bands.get(key[0], band) != band:
                        raise ValueError('count-range annotations disagree across readouts/checkpoints/seeds')
                    bands[key[0]] = band
                    scored_fields['analysis_count_range'] = band
                if any(k in prediction for k in scored_fields) or raw[key] != prediction | scored_fields:
                    raise ValueError('scored predictions changed after freezing')
            replay = [r for mode in modes for r in apply_calibrator(
                [r for r in raw.values() if r['readout'] == mode], fitted[mode])]
            for row in replay:
                actual = calibrated[row['id'], row['readout']]
                if (not math.isclose(actual['conf'], row['conf'], rel_tol=1e-8, abs_tol=1e-10)
                        or {k: v for k, v in actual.items() if k != 'conf'} != {k: v for k, v in row.items() if k != 'conf'}):
                    raise ValueError('calibrated output changed a prediction or fails development-only replay')
            outputs[split] = {'raw': list(raw.values()), 'calibrated': list(calibrated.values())}
        return outputs


def verified_outputs(result):
    """Adapt cached-head output to the shared frozen-evaluation verifier."""
    training = result['config']
    checkpoint = result['best_checkpoint']
    if result['status'] != 'complete' or file_digest(checkpoint['path']) != checkpoint['sha256']:
        raise ValueError('completed checkpoint differs from declared hash')
    if file_digest(training['manifest']) != result['manifest_sha256']:
        raise ValueError('manifest changed')
    manifest = json.loads(Path(training['manifest']).read_text())
    reader = FrozenOutputs(manifest, manifest['splits']['validation']['n'])
    # Adapt the cached-head export to the canonical frozen-evaluation verifier.
    # It verifies full coverage, unchanged predictions and development-only fits.
    entry = {'development_scored': result['best_development']['scored'],
        'calibrators': result['calibrators'], 'splits': {'test': {
            'predictions': result['test']['predictions'],
            'raw_scored': result['test']['scored'],
            'calibrated_scored': result['calibrated_test']}}}
    record = {'source': {'config': {'method': 'SPACE'}}, 'result': {
        'config': {'calibration_ridge': training['calibration_ridge']}}}
    return reader.checkpoint(record, entry), [Path(p) for p, _ in reader.cache]

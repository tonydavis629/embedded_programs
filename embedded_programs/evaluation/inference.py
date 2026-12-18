"""Measure deployed readouts on fixed public inputs, without opening answer keys."""
from contextlib import contextmanager
from pathlib import Path
import time

import numpy as np
import torch

from embedded_programs.evaluation.checkpoints import compare_replay
from embedded_programs.evaluation.paper_study.data import digest, write_jsonl


class InferenceTimer:
    """Synchronized component timings; ordinary predictions leave timing disabled."""
    def __init__(self, device, enabled):
        self.device, self.enabled = torch.device(device), enabled
        self.phases = {}

    def clock(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)
        return time.perf_counter()

    @contextmanager
    def phase(self, name):
        if not self.enabled:
            yield
            return
        began = self.clock()
        yield
        self.phases[name] = self.phases.get(name, 0.) + self.clock() - began

    def finish(self, predictions, counts):
        return (predictions, {'phases': self.phases, 'counts': counts}) if self.enabled else predictions


def profile_readouts(backend, rows, reference, *, cfg, directory):
    """Profile a fixed checkpoint at common batch sizes; preserve every selected case.

    Selection uses public IDs only. Batch-size-dependent numerical changes are recorded
    against the frozen evaluation, never silently treated as identical deployed behavior.
    No accuracy, calibration fit, or checkpoint selection occurs here.
    """
    rows = sorted(rows, key=lambda r: digest(r['id']))[:cfg['questions']]
    ids = {r['id'] for r in rows}
    modes = sorted({r['readout'] for r in reference})
    device = torch.device(backend.device)
    result = {'config': cfg, 'ids': [r['id'] for r in rows], 'readouts': {},
        'scope': 'Warm prediction calls from public inputs through returned answer/confidence. Component timings synchronize the GPU. Initialization and file export are separate; confidence scoring is identified explicitly.'}
    for mode in modes:
        result['readouts'][mode] = {}
        expected = [r for r in reference if r['id'] in ids and r['readout'] == mode]
        for size in cfg['batch_sizes']:
            began = time.perf_counter()
            backend.predict(rows[:cfg['warmup_questions']], readout=mode, profile=True)
            warmup = time.perf_counter() - began
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            predictions, batches, phases, counts = [], [], {}, {}
            for offset in range(0, len(rows), size):
                chunk = rows[offset:offset + size]
                began = time.perf_counter()
                values, measured = backend.predict(chunk, readout=mode, profile=True)
                elapsed = time.perf_counter() - began
                predictions.extend(values)
                for name, value in measured['phases'].items():
                    phases[name] = phases.get(name, 0.) + value
                for name, value in measured['counts'].items():
                    counts[name] = counts.get(name, 0) + value
                batches.append({'ids': [r['id'] for r in chunk], 'n': len(chunk),
                                'seconds': elapsed, **measured})
            replay = compare_replay(expected, predictions)
            seconds = sum(b['seconds'] for b in batches)
            entry = {'n': len(rows), 'requested_batch_size': size, 'warmup_seconds': warmup,
                'prediction_seconds': seconds, 'questions_per_second': len(rows) / seconds,
                'batch_latency_seconds': dict(zip(('p50', 'p95'), np.percentile([b['seconds'] for b in batches], [50, 95]).tolist())),
                'phases': phases, 'counts': counts, 'batches': batches,
                'unanswered': sum(r['pred'] is None for r in predictions), 'replay': replay,
                'replay_matches': replay['changed_answers'] == 0 and replay['max_absolute_confidence_change'] <= cfg['confidence_tolerance'],
                'predictions': write_jsonl(Path(directory) / f'{mode}.batch{size}.predictions.jsonl', predictions),
                'peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
                'peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None}
            result['readouts'][mode][str(size)] = entry
            print(f"profile {mode} batch={size}: {len(rows)} questions, {seconds:.2f}s, replay={entry['replay_matches']}", flush=True)
    result['memory_scope'] = 'Allocated memory peaks include resident model weights. Reserved memory may include cache allocations retained from previous evaluations.'
    return result

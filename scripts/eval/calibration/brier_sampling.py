"""Run a shared queue of fixed-budget Brier sampling jobs, one worker per GPU."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import signal
import socket
import shutil
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch

from embedded_programs.evaluation.paper_study.answer_marginal import sample_counts
from embedded_programs.evaluation.paper_study.backends import build_backend
from embedded_programs.evaluation.paper_study.data import digest, file_digest, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from embedded_programs.evaluation.paper_study.sequence_probability import sample_to_count
from scripts.eval.calibration.brier_claims import ClaimHeartbeat


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def verified_load_identity(training, local_identity):
    """Verify the local base, comparing training content when it was recorded."""
    if not local_identity:
        return None
    from embedded_programs.evaluation.paper_study.base_identity import require_same_content, verify_config
    if training.get('base_identity'):
        require_same_content(training['base_identity'], local_identity)
    return verify_config(training | {'base_identity': local_identity})


def run_job(job, cfg, device):
    """Freeze samples before isolated scoring; resume the exact saved RNG stream."""
    output = Path(job['output_dir'])
    inputs = read_jsonl(job['inputs']['path'])
    if file_digest(job['inputs']['path']) != job['inputs']['sha256']:
        raise ValueError('selected public inputs changed')
    fresh_base = job.get('initialization') == 'fresh_zero_lora'
    if not fresh_base:
        weights = Path(job['checkpoint']['path']) / 'trainable.pt'
        if file_digest(weights) != job['weights_sha256']:
            raise ValueError('checkpoint weights changed')
    began = time.monotonic()
    training = dict(job['training_config'], device=device)
    local_identity = cfg.get('verified_local_base_identities', {}).get(job['backbone'])
    verified_base = verified_load_identity(training, local_identity)
    backend = build_backend(training)
    if fresh_base:
        if any(p.count_nonzero().item() for n, p in backend.model.named_parameters() if 'lora_B' in n):
            raise ValueError('zero-shot model has nonzero LoRA updates')
    else:
        backend.restore(job['checkpoint']['path'])
    backend.model.eval()
    backend.model.requires_grad_(False)
    prepare = getattr(backend, 'batcher', None)
    prompts = inputs if prepare is not None else backend.prompts(inputs)
    seed = cfg['seed'] + int(digest(job['key'])[:8], 16)
    torch.manual_seed(seed)
    calls = [[] for _ in inputs]
    state_path = output / 'sampling_state.pt'
    prior_seconds = 0.
    if state_path.exists():
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        if state['job_sha256'] != digest(job):
            raise ValueError('resume job differs from saved samples')
        calls = state['calls']
        prior_seconds = state['seconds']
        if not state.get('reseed_after_prefix'):
            torch.set_rng_state(state['cpu_rng'])
            torch.cuda.set_rng_state(state['cuda_rng'], device=device)
    rng = {'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state(device)}

    def checkpoint(saved):
        rng.update(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device))
        temporary = state_path.with_suffix('.tmp')
        torch.save({'job_sha256': digest(job), 'calls': saved, 'cpu_rng': rng['cpu'],
                    'cuda_rng': rng['cuda'], 'seconds': prior_seconds + time.monotonic() - began}, temporary)
        temporary.replace(state_path)

    batch = cfg.get('generation_batches', {}).get(job['key'], job['generation_batch'])
    probe = cfg.get('probe_mode', False)
    n_probe = min(len(inputs), max(8, batch // 2))
    indices = [i * len(inputs) // n_probe for i in range(n_probe)] if probe else None
    before = [len(c) for c in calls]
    sampling_start = time.monotonic()
    attempted_batches = []
    while True:
        attempted_batches.append(batch)
        try:
            sample_to_count(backend, inputs, prompts, calls, count=2 if probe else cfg['samples_per_question'],
                batch=batch, output=output / 'calls.partial.jsonl', method=job['key'],
                record_logprobs=False, prepare_batch=prepare, checkpoint=checkpoint,
                deadline=cfg['deadline_unix'], question_indices=indices)
            break
        except torch.cuda.OutOfMemoryError:
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            gc.collect()
            torch.cuda.empty_cache()
            torch.set_rng_state(rng['cpu'])
            torch.cuda.set_rng_state(rng['cuda'], device=device)
            print(f"{job['key']}: retry remaining samples at batch {batch} after OOM", flush=True)
    if probe:
        new = [c for saved, start in zip(calls, before) for c in saved[start:]]
        dump(output / 'probe.json', {'key': job['key'], 'job_sha256': digest(job),
            'new_samples': len(new), 'generated_tokens': sum(len(c['tokens']) for c in new),
            'sampling_seconds': time.monotonic() - sampling_start,
            'total_seconds': time.monotonic() - began, 'question_indices': indices,
            'saved_counts': [len(c) for c in calls],
            'attempted_batches': attempted_batches, 'device': device,
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(device),
            'samples_preserved': str(state_path), 'torch': torch.__version__})
        print(f"Profiled {job['key']}: {len(new)} reusable samples in {time.monotonic() - sampling_start:.1f}s", flush=True)
        del backend
        gc.collect()
        torch.cuda.empty_cache()
        return
    if any(len(c) < cfg['samples_per_question'] for c in calls):
        raise ValueError('fixed sample budget is incomplete')
    record = {'job': job, 'status': 'complete', 'samples_per_question': cfg['samples_per_question'],
              'seed': seed, 'seconds': prior_seconds + time.monotonic() - began,
              'prompt_sha256': digest(prompts), 'attempted_batches': attempted_batches,
              'environment': {'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(device),
                              'verified_base_identity': verified_base,
                              'generation_config': backend.model.generation_config.to_dict()},
              'calls': write_jsonl(output / 'calls.jsonl',
                  [{'id': row['id'], 'calls': c} for row, c in zip(inputs, calls, strict=True)])}
    del backend
    gc.collect()
    torch.cuda.empty_cache()
    forecasts = [{'id': row['id'], **row['metadata'],
                  **sample_counts([c['pred'] for c in draws[:cfg['samples_per_question']]])}
                 for row, draws in zip(inputs, calls, strict=True)]
    record['predictions'] = write_jsonl(output / 'counts.predictions.jsonl', forecasts)
    scored = score_frozen(record['predictions']['path'], job['answers'], task=job['task'])
    record['scored'] = write_jsonl(output / 'counts.scored.jsonl', scored)
    dump(output / 'summary.json', record)
    print(f"Completed {job['key']} in {record['seconds']:.1f}s", flush=True)


def run_checkpoint_job(job, device):
    """Use the canonical evaluator for newly restored SPACE accuracy/distribution points."""
    output = Path(job['output_dir']); evaluation = dict(job['evaluation_config'], device=device)
    directory = Path(evaluation['output_dir']); summary = directory / 'summary.json'
    if not summary.exists():
        if (directory / 'run.json').exists():
            archived = directory.with_name(directory.name + f'.failed.{time.time_ns()}')
            directory.rename(archived)
            # The canonical engine validates pool/batch identity before resuming these
            # frozen public predictions; no references or partially scored rows are reused.
            for partial in archived.glob('step_*/*.predictions.partial.jsonl'):
                destination = directory / partial.relative_to(archived)
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(partial, destination)
        config = Path(job['evaluation_config_path'])
        runtime_config = config.with_name(config.stem + f'.{device.replace(":", "")}.json')
        dump(runtime_config, evaluation)
        child = subprocess.Popen([sys.executable, str(ROOT / 'scripts/eval/evaluate.py'),
                                  str(runtime_config)], cwd=ROOT)
        try:
            code = child.wait()
        except BaseException:
            child.send_signal(signal.SIGINT); child.wait()
            raise
        if code:
            failure = directory / 'failure.json'
            detail = json.loads(failure.read_text())['error'] if failure.exists() else f'exit {code}'
            raise RuntimeError(f'Canonical checkpoint evaluation failed: {detail}')
    state = json.loads(summary.read_text())
    dump(output / 'summary.json', {'kind': 'native_checkpoint', 'status': 'complete',
        'evaluation_summary': str(summary), 'seconds': state['wall_seconds'], 'job': job})
    print(f"Completed full OOD accuracy/distributions: {job['key']}", flush=True)


def claim_next_job(cfg, device):
    """Claim one unfinished checkpoint from the current shared queue."""
    jobs = cfg['jobs'] + cfg.get('curve_jobs', []) + cfg.get('supplementary_jobs', [])
    if not cfg.get('probe_mode'):
        priority = {key: i for i, key in enumerate(cfg.get('job_priority', []))}
        jobs.sort(key=lambda j: priority.get(j['key'], -1))  # Newly arriving checkpoints go first.
    for job in jobs:
        output = Path(job['output_dir'])
        output.mkdir(parents=True, exist_ok=True)
        if (output / 'summary.json').exists() or (output / 'failure.json').exists():
            continue
        if cfg.get('probe_mode') and (output / 'probe.json').exists():
            continue
        claim = output / 'worker.json'
        try:
            with claim.open('x') as handle:
                started = time.time()
                json.dump({'pid': os.getpid(), 'host': socket.gethostname(), 'device': device,
                           'started': started, 'heartbeat': started}, handle)
        except FileExistsError:
            continue
        return job
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--device', required=True)
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    torch.set_num_threads(cfg['cpu_threads'])
    while True:
        # Restored checkpoints and queue priorities take effect between jobs.
        cfg = json.loads(Path(args.config).read_text())
        if time.time() >= cfg['deadline_unix']:
            break
        job = claim_next_job(cfg, args.device)
        if job is None:
            break
        output = Path(job['output_dir'])
        print(f"Starting {job['key']} on {args.device}", flush=True)
        with ClaimHeartbeat(output / 'worker.json'):
            try:
                if job.get('kind') == 'native_checkpoint':
                    run_checkpoint_job(job, args.device)
                else:
                    run_job(job, cfg, args.device)
            except Exception as error:
                dump(output / 'failure.json', {'error': str(error), 'traceback': traceback.format_exc(),
                                              'time': time.time(), 'device': args.device})
                traceback.print_exc()
                if 'CUDA' in str(error):
                    # An illegal kernel access poisons this CUDA context. Continuing would
                    # incorrectly mark subsequent checkpoints as failures during model loading.
                    raise SystemExit(1) from error
                gc.collect()
                torch.cuda.empty_cache()
    print('Worker finished its available queue', flush=True)


if __name__ == '__main__':
    main()

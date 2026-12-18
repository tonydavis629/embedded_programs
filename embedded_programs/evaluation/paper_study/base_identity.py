"""Fingerprint local load files once, then verify their identity around model loading."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time

from embedded_programs.evaluation.paper_study.data import digest, file_digest


def model_files(directory):
    """Include weights, tokenizer vocabulary/merges, templates, processors and local code."""
    return sorted(p for p in Path(directory).resolve().iterdir() if p.is_file() and
                  (p.suffix in {'.safetensors', '.bin', '.json', '.model', '.jinja', '.txt', '.py'}
                   or p.name == '.hf_revision'))


def file_state(path):
    stat = path.stat()
    return {'size': stat.st_size, 'mtime_ns': stat.st_mtime_ns, 'ctime_ns': stat.st_ctime_ns,
            'inode': stat.st_ino, 'device': stat.st_dev, 'resolved_path': str(path.resolve())}


def snapshot(directory):
    """Hash actual bytes; refuse a snapshot if any load file changes during observation."""
    started = time.monotonic()
    directory = Path(directory).resolve()
    paths = model_files(directory)
    files = {p.name: file_state(p) for p in paths}
    for path in paths:
        files[path.name]['sha256'] = file_digest(path)
    if [p.name for p in model_files(directory)] != [p.name for p in paths] or any(
            file_state(p) != {k: v for k, v in files[p.name].items() if k != 'sha256'} for p in paths):
        raise ValueError('base model files changed during fingerprinting')
    return {'root': str(directory), 'files': files,
        'content_sha256': digest({p: v['sha256'] for p, v in files.items()}),
        'observed_at': datetime.now(timezone.utc).isoformat(), 'seconds': time.monotonic() - started,
        'scope': 'Local load files, including weights/tokenization/templates; excludes documentation. No task checkpoints or labels.'}


def verify(descriptor, model_path):
    """Check the hashed snapshot and unchanged file metadata without rehashing gigabytes.

    This relies on the local filesystem's inode/change-time accounting between the
    recorded content hash and the load. It does not claim to hash live GPU tensors.
    """
    if file_digest(descriptor['path']) != descriptor['sha256']:
        raise ValueError('base identity manifest hash changed')
    record = json.loads(Path(descriptor['path']).read_text())
    root = Path(model_path).resolve()
    if str(root) != record['root']:
        raise ValueError('base identity does not describe the actual model load source')
    paths = model_files(root)
    if {p.name for p in paths} != set(record['files']) or any(
            file_state(p) != {k: v for k, v in record['files'][p.name].items() if k != 'sha256'} for p in paths):
        raise ValueError('base model files changed since the content fingerprint')
    if digest({p: v['sha256'] for p, v in record['files'].items()}) != record['content_sha256']:
        raise ValueError('base content fingerprint is inconsistent')
    return {'status': 'verified', 'root': str(root), 'content_sha256': record['content_sha256'],
        'manifest': descriptor, 'observed_at': record['observed_at'],
        'checked_at': datetime.now(timezone.utc).isoformat(),
        'verification': 'snapshot SHA256 plus unchanged file set, resolved targets, sizes, inodes, mtime and ctime'}


def require_same_content(training, evaluation):
    """Accept another host's fingerprint of the training base only when the hashed content is equal.

    A remount can change file metadata (device number), which `verify` checks, so each host keeps
    its own fingerprint file. Returns None for the same descriptor, else a receipt of both.
    """
    if training == evaluation:
        return None
    records = []
    for descriptor in (training, evaluation):
        if file_digest(descriptor['path']) != descriptor['sha256']:
            raise ValueError('base identity manifest hash changed')
        records.append(json.loads(Path(descriptor['path']).read_text()))
    if records[0]['content_sha256'] != records[1]['content_sha256']:
        raise ValueError('evaluation base identity differs from training')
    return {'training': training, 'evaluation': evaluation, 'content_sha256': records[0]['content_sha256'],
            'scope': 'Host fingerprint of the same content; only file metadata such as the device differs.'}

def verify_config(cfg):
    if not cfg.get('base_identity'):
        return {'status': 'not_recorded'}
    from embedded_programs.core.lm_family import MODEL_PATHS
    return verify(cfg['base_identity'], MODEL_PATHS[cfg['backbone']])


def comparison_identity(records):
    """Compare recorded load identities without relabeling retrospective evidence."""
    missing_initialization, missing_evaluation, identities = [], [], set()
    for name, training, evaluation in records:
        for record, stage, missing in ((training, 'initialization', missing_initialization),
                                       (evaluation, 'evaluation', missing_evaluation)):
            if record.get('status') == 'verified' and record.get('stage') == stage:
                identities.add(record['content_sha256'])
            else:
                missing.append(name)
    if len(identities) > 1:
        raise ValueError('comparison used different base checkpoint contents')
    return {'all_loads_verified': not missing_initialization and not missing_evaluation,
        'known_content_sha256': sorted(identities), 'missing_initialization': missing_initialization,
        'missing_evaluation': missing_evaluation,
        'scope': 'Startup and evaluation records; an after-start audit is not a replacement startup fingerprint.'}

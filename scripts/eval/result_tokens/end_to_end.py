"""Generate test answers from a pinned validation-selected speaker, then audit offline."""
import argparse
import json
from pathlib import Path
import sys
import subprocess
from datetime import datetime, timezone

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.result_tokens.data import result_vocabulary
from scripts.eval.result_tokens.adherence import score_run


def dump(path, value):
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2)+'\n')
    temporary.replace(path)


def main(cfg):
    torch.set_num_threads(cfg['cpu_threads'])
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    source_path = out/'generation_source.json'
    if not source_path.exists() and not (out/'generation_receipt.json').exists():
        # Peers share the checkout. Capture code before generation, since audit
        # time can be hours later and unrelated optional-evaluation code may change.
        sources = [Path(__file__), Path('scripts/eval/result_tokens/adherence.py'),
                   Path('embedded_programs/result_tokens/end_to_end.py'),
                   Path('embedded_programs/result_tokens/checkpoints.py'),
                   Path('embedded_programs/result_tokens/tasks.py'),
                   Path('embedded_programs/result_tokens/bridge.py'),
                   Path('embedded_programs/result_tokens/data.py')]
        dump(source_path, {'captured_at_utc':datetime.now(timezone.utc).isoformat(),
                          'sha256':{str(p):file_digest(p) for p in sources}})
    selection = cfg['selection']
    run = Path(selection['run'])
    for path, expected in [(run/'readback.pt', selection['speaker_sha256']),
                           (Path(selection['validation_artifact']), selection['validation_sha256']),
                           (Path(cfg['reader_artifact']['path']), cfg['reader_artifact']['sha256'])]:
        if file_digest(path) != expected:
            raise ValueError(f'pinned artifact changed: {path}')
    from embedded_programs.evaluation.paper_study.base_identity import verify
    from embedded_programs.core.lm_family import MODEL_PATHS
    base_identity = verify(cfg['base_identity'], cfg.get('base_path', MODEL_PATHS[cfg['backbone']]))
    if base_identity['content_sha256'] != cfg['base_content_sha256']:
        raise ValueError('evaluation base differs from the published base content')
    training = json.loads((run/'summary.json').read_text())
    entry = training['config']['entry']
    actual_reader = entry.get('checkpoint') or entry['feature_checkpoint']
    if file_digest(actual_reader) != cfg['reader_artifact']['sha256']:
        raise ValueError('speaker reader differs from published checkpoint')
    sample = cfg['sample_artifact']
    if file_digest(sample['path']) != sample['sha256']:
        raise ValueError('predeclared test sample changed')
    expected_ids = json.loads(Path(sample['path']).read_text())['ids']
    public_manifest = json.loads(Path(cfg['manifest']).read_text())
    spec = public_manifest['splits'][cfg['evaluation_split']]['inputs']
    if file_digest(spec['path']) != spec['sha256']:
        raise ValueError('public evaluation pool changed')
    stream = out/'generations.jsonl'
    frozen_path = out/'generation_receipt.json'
    # A completed immutable receipt permits rerunning just the offline audit.
    if not frozen_path.exists():
        if stream.exists():
            raise ValueError('partial generation exists; use a fresh output directory')
        result = score_run(run, cfg | {'records_path':str(stream)})
        if [r['id'] for r in result['records']] != expected_ids:
            raise ValueError('generation did not cover the predeclared public sample')
        frozen = {'path':str(stream), 'sha256':file_digest(stream)}
        dump(frozen_path, {'artifact':frozen, 'selection':selection, 'metrics':result['metrics'],
                          'seconds':result['seconds'], 'completed_at_utc':datetime.now(timezone.utc).isoformat()})
    receipt = json.loads(frozen_path.read_text())
    vocabulary = None
    if cfg['task'] == 'cub':
        checkpoint = torch.load(actual_reader, map_location='cpu', weights_only=False)
        vocabulary = result_vocabulary('cub', checkpoint['args'] | entry.get('task_paths', {}))
    # Reference keys are opened only in a separate CPU process after the receipt is frozen.
    audit_config = out/'audit_config.json'
    dump(audit_config, {'evaluation':cfg, 'generations':receipt['artifact'],
                       'vocabulary':vocabulary, 'output':str(out/'audit.json')})
    subprocess.run([sys.executable, str(Path(__file__).with_name('paper_end_to_end_audit.py')),
                    str(audit_config)], check=True)
    metrics = json.loads((out/'audit.json').read_text())
    summary = {'status':'complete', 'config':cfg, 'selection':selection, 'metrics':metrics,
               'generation_seconds':receipt['seconds'],
               'language_development':training['final_general_validation'],
               'language_protocol':training['data_config'],
               'reader_artifact':cfg['reader_artifact'], 'base_identity':base_identity,
               'generation_source':{'path':str(source_path), 'sha256':file_digest(source_path)} if source_path.exists() else None,
               'source_snapshot_note':'source_sha256 records files at audit time; generation_source, when present, was captured before generation.',
               'source_sha256': {str(p):file_digest(p) for p in [Path(__file__),
                   Path('scripts/eval/result_tokens/adherence.py'), Path('scripts/eval/result_tokens/end_to_end_audit.py'),
                   Path('embedded_programs/result_tokens/end_to_end.py')]}}
    dump(out/'summary.json', summary)
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    main(json.loads(args.config.read_text()) | {'config_path':str(args.config.resolve())})

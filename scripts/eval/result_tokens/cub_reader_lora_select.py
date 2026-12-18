"""Freeze a validation-only CUB speaker choice and declare full-pool/PPL jobs."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from embedded_programs.result_tokens.end_to_end import select_speaker
from embedded_programs.evaluation.paper_study.data import file_digest
from scripts.controls.common import atomic_json


def eligible_candidates(candidates, cutoff):
    """Use job completion times, so polling latency cannot admit a late result."""
    if not cutoff:
        return candidates, []
    deadline=datetime.fromisoformat(cutoff)
    ready=[];excluded=[]
    for candidate in candidates:
        artifact=candidate.get('validation_clock',
            {'path':str(Path(candidate['validation_dir'])/'clock.json')})
        path=Path(artifact['path'])
        reason='validation completion clock unavailable'
        if path.exists():
            digest=file_digest(path)
            if artifact.get('sha256',digest)!=digest:
                raise ValueError('validation completion clock changed')
            clock=json.loads(path.read_text())
            if clock.get('status')=='complete':
                finished=datetime.fromisoformat(clock['finished_at_utc'])
                if finished<=deadline:
                    ready.append(candidate|{'validation_clock':{'path':str(path),'sha256':digest}})
                    continue
                reason='validation completed after cutoff'
        excluded.append(candidate|{'exclusion_reason':reason})
    return ready,excluded


def run(cfg):
    root=Path(__file__).resolve().parents[3];family=cfg['backbone'];stamp=cfg['timestamp']
    plan=json.loads(Path(cfg['plan']).read_text())
    candidates=[r for r in plan['rounds'] if r['backbone']==family]
    if cfg.get('imports'):
        candidates += json.loads(Path(cfg['imports']).read_text())['rounds']
    candidates.sort(key=lambda r:(r['seed'],r['stage']))
    candidates,excluded=eligible_candidates(candidates,cfg.get('selection_cutoff_utc'))
    if cfg.get('require_all') and any(not (Path(r['validation_dir'])/'summary.json').exists() for r in candidates):
        raise ValueError('declared candidate validation still pending')
    selected=select_speaker({'rounds':candidates})
    if selected['validation_adherence'] < .99 and not cfg.get('finalize_below_target_reason'):
        raise ValueError('validation below target; continue fitting before freezing')
    selected.update(frozen_at_utc=datetime.now(timezone.utc).isoformat(),
        selection_reason=cfg.get('finalize_below_target_reason') or 'Maximum completed speaker-validation adherence; no test metric read',
        candidates_considered=candidates)
    dest=Path(cfg['output_dir']);dest.mkdir(parents=True,exist_ok=True)
    selection_path=dest/'selection.json'
    if selection_path.exists():raise ValueError('selection already frozen; preserve it')
    training=json.loads((Path(selected['run'])/'summary.json').read_text())
    artifact=training['config']['entry']['reader_artifact']
    expected=plan['reader_artifact' if family=='qwen' else 'gemma_reader_artifact']
    if artifact['sha256']!=expected['sha256']:raise ValueError('speaker uses another reader')
    published=json.loads(Path(cfg['reader_run']).read_text())['fixed_evaluations']['40']
    ev=json.loads(Path(cfg['full_pool_template']).read_text())['evaluation']
    ev.pop('config_path',None);ev.pop('sample_artifact',None)
    ev.update(reader_artifact=artifact,selection=selected,base_identity=cfg['base_identity'],
        device=cfg['device'],published_accuracy=published['metrics']['soft']['acc'],
        published_predictions=published['predictions'],examples=5794,seed=artifact['sha256'],
        bootstrap_seed=int(artifact['sha256'][:8],16),program_accuracy_ci=True)
    full=dict(timestamp=stamp,evaluation=ev,expected_n=5794,output_dir=cfg['full_output'],
        config_dir=str(root/'scripts/data/configs'),device=cfg['device'],
        reuse_policy='New reader/speaker pair; generate every public test image from scratch')
    pp=json.loads(Path(cfg['perplexity_template']).read_text())
    pp.update(reader_artifact=artifact,selection=selected,base_identity=cfg['base_identity'],
        device=cfg.get('perplexity_device',cfg['device']),output_dir=cfg['perplexity_output'])
    fp=root/'scripts/data/configs'/f'{stamp}_cub_adopt_{family}_full.json'
    pp_path=root/'scripts/data/configs'/f'{stamp}_cub_adopt_{family}_perplexity.json'
    atomic_json(selection_path,selected);atomic_json(fp,full);atomic_json(pp_path,pp)
    gpu=int(cfg['device'].split(':')[-1])
    ppl_gpu=int(pp['device'].split(':')[-1])
    jobs=[dict(gpu=gpu,owner='figures',script='scripts/eval/result_tokens/spoken_full_pool.py',config=str(fp)),
        dict(gpu=ppl_gpu,owner='figures',script='scripts/eval/result_tokens/end_to_end_perplexity.py',config=str(pp_path))]
    atomic_json(Path(cfg['job_manifest']),{'jobs':jobs})
    receipt=dict(config=cfg,selection=selected,selection_artifact=str(selection_path),
        full_config=str(fp),perplexity_config=str(pp_path),reader_artifact=artifact,
        excluded_candidates=excluded)
    atomic_json(dest/'selection_receipt.json',receipt)
    with (root/'runs/controls/results.md').open('a') as f:
        f.write(f'\nCUB ADOPT E2E {family}: validation-only speaker frozen at {selected["frozen_at_utc"]}, adherence {selected["validation_adherence"]:.8f}, n={selected["validation_n"]}. Speaker SHA256 `{selected["speaker_sha256"]}`; reader `{artifact["sha256"]}`. Full5794 + WikiText dev/test queued on {cfg["device"]}. Receipt `{dest}/selection_receipt.json`.\n')
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);a=p.parse_args()
    print(json.dumps(run(json.loads(a.config.read_text())),indent=2))

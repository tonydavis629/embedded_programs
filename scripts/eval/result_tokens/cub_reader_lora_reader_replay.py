"""Compare public-image reader predictions across speakers without opening reference answers."""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.result_tokens.data import result_vocabulary
from scripts.eval.result_tokens.adherence import normalize
from scripts.controls.common import atomic_json


def saved_records(path, run):
    result=next(r for r in json.loads(Path(path).read_text())['results'] if r['run']==run)
    return {r['id']:r for r in result['records']}


def run(cfg):
    plan=json.loads(Path(cfg['plan']).read_text());candidates=plan['rounds']
    if cfg.get('imports') and Path(cfg['imports']).exists():candidates+=json.loads(Path(cfg['imports']).read_text())['rounds']
    output={'config':cfg,'scope':'Reference-free prediction replay and reader invariance; not accuracy and never a speaker-selection criterion. Cross-device or batch differences are recorded, not repaired using labels.','families':{}}
    for family,source in cfg['families'].items():
        task=json.loads(Path(source['reader_config']).read_text())
        manifest=json.loads(Path(task['manifest']).read_text());public=manifest['splits']['validation']['inputs']
        if file_digest(public['path'])!=public['sha256']:raise ValueError('public input artifact changed')
        image_ids={r['id']:str(r['input']['image_id']) for line in Path(public['path']).read_text().splitlines() if (r:=json.loads(line))}
        vocabulary=result_vocabulary('cub',task)
        rows=[json.loads(line) for line in Path(source['predictions']).read_text().splitlines()]
        previous={image_ids[r['id']]:vocabulary[r['pred']] for r in rows if r['readout']=='soft'}
        confidence={image_ids[r['id']]:r['conf'] for r in rows if r['readout']=='soft'}
        reference=None;checks=[]
        for candidate in sorted(candidates,key=lambda r:(r['seed'],r['stage'])):
            if candidate['backbone']!=family:continue
            path=Path(candidate['validation_dir'])/'summary.json'
            if not path.exists():continue
            records=saved_records(path,candidate['training_dir'])
            if set(records)!=set(previous):raise ValueError('speaker and reader validation image pools differ')
            reference=reference or records
            checks.append({'candidate':candidate,'validation':{'path':str(path),'sha256':file_digest(path)},'n':len(records),
                'different_from_standalone_reader':[i for i,r in records.items() if normalize(r['solver_answer'])!=normalize(previous[i])],
                'different_from_first_speaker':[i for i,r in records.items() if r['solver_answer']!=reference[i]['solver_answer']]})
        output['families'][family]={'reader_config':source['reader_config'],'reader_predictions':{'path':source['predictions'],'sha256':file_digest(source['predictions'])},'public_inputs':public,'checks':checks}
        controls=cfg.get('precision_replays',{}).get(family)
        if controls and all(Path(c['path']).exists() for c in controls.values()):
            comparison={}
            for name,control in controls.items():
                records=saved_records(control['path'],control['run'])
                if set(records)!=set(previous):raise ValueError('precision replay public pool differs')
                delta=[abs(r['solver_top_two_mass'][0]-confidence[i]) for i,r in records.items()]
                comparison[name]={'artifact':{'path':control['path'],'sha256':file_digest(control['path'])},
                    'n':len(records),
                    'different_from_standalone_reader':[i for i,r in records.items() if normalize(r['solver_answer'])!=normalize(previous[i])],
                    'max_absolute_confidence_difference':max(delta),
                    'mean_absolute_confidence_difference':sum(delta)/len(delta)}
            output['families'][family]['precision_replays']=comparison
            if source.get('batch_one_predictions'):
                path=Path(source['batch_one_predictions'])
                batch=[json.loads(line) for line in path.read_text().splitlines()]
                batch={image_ids[r['id']]:r for r in batch if r['readout']=='soft'}
                off=controls['readback_tf32_disabled']
                records=saved_records(off['path'],off['run'])
                if set(batch)!=set(previous):raise ValueError('batch-one public pool differs')
                output['families'][family]['batch_one']={
                    'predictions':{'path':str(path),'sha256':file_digest(path)},'n':len(batch),
                    'different_from_batch16':[i for i,r in batch.items() if normalize(vocabulary[r['pred']])!=normalize(previous[i])],
                    'readback_tf32_disabled_difference_ids':[i for i,r in batch.items() if normalize(vocabulary[r['pred']])!=normalize(records[i]['solver_answer'])],
                    'max_confidence_difference_from_batch16':max(abs(r['conf']-confidence[i]) for i,r in batch.items()),
                    'max_confidence_difference_from_readback_tf32_disabled':max(abs(r['conf']-records[i]['solver_top_two_mass'][0]) for i,r in batch.items())}
    atomic_json(Path(cfg['output']),output)
    return output


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);a=p.parse_args()
    result=run(json.loads(a.config.read_text()))
    print(json.dumps({f:[{'seed':r['candidate']['seed'],'stage':r['candidate']['stage'],'standalone_differences':len(r['different_from_standalone_reader']),'speaker_differences':len(r['different_from_first_speaker'])} for r in v['checks']] for f,v in result['families'].items()}))

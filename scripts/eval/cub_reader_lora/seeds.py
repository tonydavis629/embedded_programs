"""Three-seed live CUB aggregation at fixed epoch 40, using frozen scored outputs."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl
from embedded_programs.evaluation.paper_study.engine import dump
from scripts.eval.cub_reader_lora.exports import checked, fixed_checkpoint
from scripts.controls.seeds import (aggregate_cell, render, seed_metrics,
    audit_recipe, check_recorded_training)


def load_seed(cell,seed):
    audit_recipe(cell,seed)
    path=Path(seed['training_dir'])/'run.json'
    evaluation=None
    if seed.get('evaluation_summary'):
        evaluation=json.loads(Path(seed['evaluation_summary']).read_text())
        if evaluation['status']!='complete':raise ValueError('fixed evaluation unfinished')
        path=checked(evaluation['training_summary'])
    run=json.loads(path.read_text())
    for source,expected in run['source_sha256'].items():
        relative=Path(source).resolve().relative_to(Path.cwd())
        checked({'path':str(Path(seed['source_root'])/relative),'sha256':expected})
    checkpoint=fixed_checkpoint(run);checked(checkpoint)
    config=json.loads(Path(seed['training_config']).read_text())
    check_recorded_training(config,run['config'])
    if run['presentations']!=cell['presentations']:
        raise ValueError('seed has not completed the prescribed exposure')
    validation=next(h['validation'] for h in run['history'] if h['epoch']==40)
    test=evaluation['test'] if evaluation else run['fixed_evaluations']['40']
    if evaluation and evaluation['checkpoint']!=checkpoint:
        raise ValueError('independent evaluation used a different checkpoint')
    outputs={split:{'raw':read_jsonl(checked(entry['scored']))}
             for split,entry in [('development',validation),('test',test)]}
    for entry in (validation,test): checked(entry['predictions'])
    result={'seed':seed['seed'],'metrics':seed_metrics('cub',outputs),
        'source':{'path':str(path),'sha256':file_digest(path)},'checkpoint':checkpoint,
        'base':config['vlm'],
        'pool_ids':{s:sorted((r['id'],r['readout']) for r in data['raw']) for s,data in outputs.items()}}
    # Queue completion receipt: the fixed evaluation may finish before auxiliary tests.
    if not seed.get('original'):
        dump(Path(seed['training_dir'])/'adopt_fixed40_summary.json',result)
    return result


def export(cfg):
    records,rows=[],[]
    for cell in cfg['cells']:
        loaded=[load_seed(cell,s) for s in cell['seeds']]
        rows+=aggregate_cell(cell,loaded)
        records.append({'task':'cub','backbone':cell['backbone'],
            'seeds':[{k:v for k,v in s.items() if k!='pool_ids'} for s in loaded]})
    out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    dump(out/'summary.json',{'status':'complete','config':cfg,'rows':rows,'records':records,'std_ddof':1})
    (out/'space_seed_results.tex').write_text(render(rows))
    macros=[]
    for row in rows:
        name=f"liveCub{row['backbone'].title()}{row['readout'].title()}{row['subset']}"
        for metric in ('mean','std'):
            macros.append('\\providecommand{\\'+name+metric.title()+'}{'+f"{row[metric]:.4f}"+'}')
    (out/'space_seed_macros.tex').write_text('\n'.join(macros)+'\n')
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('config',type=Path)
    args=parser.parse_args();export(json.loads(args.config.read_text())|{'config_path':str(args.config.resolve())})

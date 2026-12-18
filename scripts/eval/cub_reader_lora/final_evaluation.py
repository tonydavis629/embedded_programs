"""Evaluate one prescribed live epoch40 on a spare GPU as soon as training ends."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs
from embedded_programs.evaluation.paper_study.engine import dump
from scripts.eval.cub_reader_lora.exports import checked,fixed_checkpoint
from scripts.train.cub_space import build,attach,restore,evaluate


def run(cfg):
    out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    source=Path(cfg['training_dir'])/'run.json'
    training=json.loads(Path(cfg['training_config']).read_text())
    evaluation=training|{'device':cfg['device']}
    # The queue reserves the GPU after Qwen exits. Load once, ready for the final weights.
    model,processor,head,tool,scale,manifest,cache=build(evaluation)
    del cache
    model=attach(model,evaluation)
    while True:
        state=json.loads(source.read_text())
        if any(h['epoch']==40 for h in state['history']):break
        if (source.parent/'failure.json').exists():raise RuntimeError('source training failed')
        time.sleep(10)
    checkpoint=fixed_checkpoint(state);checked(checkpoint)
    if state['presentations']!=215800:raise ValueError('wrong training exposure')
    recorded={k:v for k,v in state['config'].items() if k!='config_path'}
    if recorded!=training:raise ValueError('training config differs from its launch file')
    # Snapshot a completed training record before auxiliary checkpoint tests finish.
    # Its original evaluating status is retained; no incomplete tests are relabeled.
    snapshot=out/'training_snapshot.json';dump(snapshot,state)
    restore(checkpoint,model,head,scale)
    result=evaluate(model,processor,head,tool,scale,load_inputs(manifest,'test'),
                    evaluation,manifest,'test',out)
    validation=next(h['validation'] for h in state['history'] if h['epoch']==40)
    dump(out/'summary.json',{'status':'complete','config':cfg,'checkpoint':checkpoint,
        'training_summary':{'path':str(snapshot),'sha256':file_digest(snapshot)},
        'validation':validation,'test':result,
        'scope':'Prescribed epoch40 only, same evaluation function and batch16; independent spare GPU. Auxiliary tests on the training GPU may still be running.',
        'source_sha256':{p:file_digest(p) for p in [__file__,'scripts/train/cub_space.py']}})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('config',type=Path)
    args=parser.parse_args();cfg=json.loads(args.config.read_text())|{'config_path':str(args.config.resolve())}
    try:run(cfg)
    except BaseException as error:
        dump(Path(cfg['output_dir'])/'failure.json',{'config':cfg,'error':str(error),'type':type(error).__name__})
        raise

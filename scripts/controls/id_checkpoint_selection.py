"""R4: symmetric development selection among saved CLUTRR checkpoints within budget."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch

from embedded_programs.evaluation.paper_study.backends import build_backend
from embedded_programs.evaluation.paper_study.base_identity import verify_config
from embedded_programs.evaluation.paper_study.data import digest,file_digest,load_inputs,read_jsonl
from embedded_programs.evaluation.paper_study.engine import evaluate
from embedded_programs.evaluation.paper_study.protocol import supervision_record
from scripts.controls.common import atomic_json,append_result,paired_accuracy


def choose_checkpoint(candidates):
    """The only selection inputs are development accuracy and checkpoint order."""
    return min(candidates,key=lambda c:(-c['dev_accuracy'],c['checkpoint']['step']))


def run(cfg):
    start=time.monotonic()
    out=Path(cfg['output_dir'])
    assert not (out/'run.json').exists()
    torch.set_num_threads(cfg['cpu_threads'])
    source=json.loads(Path(cfg['training_summary']).read_text())
    training=source['config']
    manifest=json.loads(Path(training['manifest']).read_text())
    evaluation=training|{'device':cfg['device'],'eval_batch':cfg['eval_batch']}
    mode='soft' if training['method']=='SPACE' else 'text'
    supervision=supervision_record(training)
    development=sorted(load_inputs(manifest,'validation'),key=lambda r:digest(r['id']))[:cfg['validation_limit']]
    expected_ids={r['id'] for r in development}
    backend=None

    def restore(checkpoint):
        nonlocal backend
        if backend is None:
            verify_config(evaluation)
            torch.manual_seed(training['seed'])
            torch.backends.cuda.matmul.allow_tf32=False
            backend=build_backend(evaluation)
        backend.restore(checkpoint['path'])

    candidates=[]
    state={'config':cfg,'status':'development_selection','candidates':candidates,
           'training_summary_sha256':file_digest(cfg['training_summary']),
           'validation_ids_sha256':digest(sorted(expected_ids)),
           'selection_rule':'Highest accuracy on the same 128 ID-development examples; earliest saved step breaks ties; 32768-presentation ceiling.'}
    atomic_json(out/'run.json',state)
    for item in cfg['candidates']:
        checkpoint=item['checkpoint']
        assert checkpoint['examples']<=cfg['max_presentations']
        assert file_digest(Path(checkpoint['path'])/'trainable.pt')==item['weights_sha256']
        cached=item.get('development_scored')
        if cached:
            assert file_digest(cached['path'])==cached['sha256']
            rows=read_jsonl(cached['path'])
        else:
            restore(checkpoint)
            directory=out/f"step_{checkpoint['step']:07d}"
            evaluate(backend,development,cfg=evaluation,manifest=manifest,split='validation',directory=directory,supervision=supervision)
            path=directory/'validation.scored.jsonl'
            cached={'path':str(path),'sha256':file_digest(path)}
            rows=read_jsonl(path)
        rows=[r for r in rows if r['readout']==mode]
        assert {r['id'] for r in rows}==expected_ids and len(rows)==len(expected_ids)
        candidates.append(item|{'development_scored':cached,'dev_accuracy':sum(r['correct'] for r in rows)/len(rows)})
        atomic_json(out/'run.json',state)
    selected=choose_checkpoint(candidates)
    # Freeze the selection before opening any candidate's held-out predictions.
    atomic_json(out/'selection.json',{'rule':state['selection_rule'],'selected':selected,
                                     'candidates':[{'checkpoint':c['checkpoint'],'dev_accuracy':c['dev_accuracy']} for c in candidates]})
    cached=selected.get('test_scored')
    if cached:
        assert file_digest(cached['path'])==cached['sha256']
        test=read_jsonl(cached['path'])
    else:
        restore(selected['checkpoint'])
        test_inputs=load_inputs(manifest,'test')
        directory=out/'selected'
        evaluate(backend,test_inputs,cfg=evaluation,manifest=manifest,split='test',directory=directory,supervision=supervision)
        path=directory/'test.scored.jsonl'
        cached={'path':str(path),'sha256':file_digest(path)}
        test=read_jsonl(path)
    test=[r for r in test if r['readout']==mode]
    final_entry=cfg['fixed_final_test_scored']
    assert file_digest(final_entry['path'])==final_entry['sha256']
    final=[r for r in read_jsonl(final_entry['path']) if r['readout']==mode]
    space_entry=cfg['fixed_space_test_scored']
    assert file_digest(space_entry['path'])==space_entry['sha256']
    space=[r for r in read_jsonl(space_entry['path']) if r['readout']=='soft']
    splits={}
    for name,predicate in [('all',lambda r:True),('ID',lambda r:r['length']<=4),('OOD',lambda r:r['length']>=5)]:
        rows=[r for r in test if predicate(r)]
        comparison=paired_accuracy(rows,space,cfg)
        comparison['delta_vs_fixed_final']=paired_accuracy(rows,final,cfg)['delta_vs_space_soft']
        splits[name]=comparison
    state.update(status='complete',selected=selected,selected_test_scored=cached,splits=splits,seconds=time.monotonic()-start,
                 source_sha256=file_digest(__file__))
    atomic_json(out/'summary.json',state)
    lines=[f"{training['backbone']} {training['method']}: selected step {selected['checkpoint']['step']} "
           f"({selected['checkpoint']['examples']} presentations), ID-validation {selected['dev_accuracy']:.4f} "
           f"among {len(candidates)} saved checkpoints (same 128 development questions)."]
    for name,result in splits.items():
        ci=result['delta_vs_fixed_final']
        lines.append(f"{name} accuracy {100*result['accuracy']:.2f}% (n={result['n']}); "
                     f"paired change vs fixed final {100*ci['mean']:+.2f} pp, 95% CI "
                     f"[{100*ci['low']:+.2f},{100*ci['high']:+.2f}] pp.")
    append_result(cfg,' '.join(lines))
    print(json.dumps({'selected':selected['checkpoint'],'splits':splits}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())|{'config_path':str(args.config.resolve())}
    try:
        run(cfg)
    except BaseException as exc:
        atomic_json(Path(cfg['output_dir'])/'failure.json',{'config':cfg,'type':type(exc).__name__,'error':str(exc)})
        raise

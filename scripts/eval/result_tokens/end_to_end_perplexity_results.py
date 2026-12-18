"""Generate the ten-cell appendix table from frozen WikiText paragraph artifacts."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from embedded_programs.evaluation.paper_study.data import file_digest
from scripts.eval.result_tokens.adherence import macro_name
from scripts.controls.common import atomic_json


def checked_summary(artifact):
    path=Path(artifact['path'])
    if artifact.get('sha256') and file_digest(path) != artifact['sha256']:
        raise ValueError(f'summary changed: {path}')
    result=json.loads(path.read_text())
    if result['status'] != 'complete':
        raise ValueError(f'incomplete perplexity result: {path}')
    for split in result['splits'].values():
        p=split['paragraphs']
        if file_digest(p['path']) != p['sha256']:
            raise ValueError('paragraph losses changed')
    return result


def run(cfg):
    out=Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    master=json.loads(Path(cfg['master_config']).read_text())
    pending_selection=[f"{c['task']}/{c['backbone']}" for c in master['cells']
                       if c.get('metric_revision_candidate_pending')]
    baselines={family:checked_summary(artifact) for family,artifact in cfg['baselines'].items()}
    rows=[]; missing=[]; macros=[]
    tex=['% Generated WikiText-103 perplexities; brackets are 95% paragraph-bootstrap CIs.',
         '% Config: '+cfg['config_path']+' SHA256 '+file_digest(cfg['config_path'])]
    for family,artifact in cfg['baselines'].items():
        tex.append(f"% Zero-shot {family}: {artifact['path']} SHA256 {artifact['sha256']}")
    table=[r'\begin{tabular}{llrrrr}', r'\toprule',
           r'Dataset & Model & Zero-shot dev & SPACE dev & Zero-shot test & SPACE test \\', r'\midrule']
    names={'clutrr':'CLUTRR','cub':'CUB-200','superclevr':'Super-CLEVR','gsm8k':'GSM8K','sat':'SATBench'}
    for cell in cfg['cells']:
        task,family=cell['task'],cell['backbone']; base=baselines[family]
        path=Path(cell['summary']); speaker=None
        if path.exists():
            speaker=checked_summary({'path':str(path)})
            declared=next(c for c in master['cells'] if (c['task'],c['backbone'])==(task,family))
            selection=json.loads(Path(declared['selection_artifact']).read_text())
            if selection['speaker_sha256'] != speaker['selection']['speaker_sha256']:
                raise ValueError('perplexity speaker differs from frozen end-to-end selection')
            for split in ('validation','test'):
                if base['splits'][split]['corpus_sha256'] != speaker['splits'][split]['corpus_sha256']:
                    raise ValueError('baseline and SPACE paragraph pools differ')
            tex.append(f"% SPACE {task}/{family}: {path} SHA256 {file_digest(path)}; speaker SHA256 {selection['speaker_sha256']}")
        else:
            missing.append(f'{task}/{family}')
        row={'task':task,'backbone':family,'zero_shot':base['splits'],
             'space':speaker['splits'] if speaker else None,
             'baseline_source':cfg['baselines'][family],
             'space_source':{'path':str(path),'sha256':file_digest(path)} if speaker else None}
        rows.append(row); values=[]
        for split,label in [('validation','Dev'),('test','Test')]:
            for kind,prefix in [('zero_shot','ZeroShot'),('space','Space')]:
                result=row[kind][split] if row[kind] else None
                values.append(f"{result['perplexity']:.2f} [{result['ci95'][0]:.2f}, {result['ci95'][1]:.2f}]" if result else '--')
                if result:
                    stem=macro_name(task,family,prefix+label+'PPL').replace('speak','etoe',1)
                    for suffix,value in [('',result['perplexity']),('Low',result['ci95'][0]),('High',result['ci95'][1])]:
                        macros.append('\\newcommand{\\%s}{%.2f}'%(stem+suffix,value))
        table.append(names[task]+' & '+('Qwen' if family=='qwen' else 'Gemma-E4B')+' & '+' & '.join(values)+r' \\')
    table += [r'\bottomrule',r'\end{tabular}']
    comment=['% First 128 source-order paragraphs >=200 stripped characters per split; fresh BOS context; at most 512 tokens.',
             '% Token-weighted PPL, 10,000 paragraph bootstrap replicates; no task result requested during ordinary text continuation.',
             '% Zero-shot rows repeat the same R5 base result per backbone; SPACE keeps the published reader and selected speaker LoRAs.']
    (out/'perplexity_table.tex').write_text('\n'.join(tex+comment+table)+'\n')
    (out/'perplexity_macros.tex').write_text('\n'.join(tex+comment+macros)+'\n')
    summary={'status':'partial' if missing or pending_selection else 'complete','config':cfg,
             'rows':rows,'missing':missing,'selection_pending':pending_selection}
    atomic_json(out/'perplexity_summary.json',summary)
    print(json.dumps({'status':summary['status'],'completed':len(rows)-len(missing),'missing':missing}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('config',type=Path);args=parser.parse_args()
    run(json.loads(args.config.read_text()) | {'config_path':str(args.config.resolve())})

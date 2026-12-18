"""Verify complete frozen pools and publish report-only spoken metrics and macros."""
import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from embedded_programs.evaluation.paper_study.data import file_digest
from scripts.eval.result_tokens.adherence import macro_name
from scripts.eval.result_tokens.end_to_end_results import formatted

SIZES = {'cub':5794, 'superclevr':10355, 'clutrr':826, 'gsm8k':1319, 'sat':2100}


def program_interval(cfg, original, result, stream, root):
    """Replicate frozen-record scoring in the separate audit process and add program CI."""
    task,family=result['config']['task'],result['config']['backbone']
    source=Path(original['source']['path'])
    request=json.loads((source.parent/'audit_config.json').read_text())
    evaluation=json.loads(source.read_text())['config']
    target=root/'program_ci';target.mkdir(exist_ok=True)
    output=target/f'{task}_{family}.json'
    request.update(evaluation=evaluation|{'examples':SIZES[task],'program_accuracy_ci':True},
                   generations={'path':str(stream),'sha256':file_digest(stream)},output=str(output))
    path=Path(__file__).resolve().parents[3]/'data/configs'/f"{cfg['timestamp']}_spoken_full_pool_program_ci_{task}_{family}.json"
    path.write_text(json.dumps(request,indent=2)+'\n')
    script=Path(__file__).with_name('end_to_end_audit.py')
    subprocess.run([sys.executable,str(script),str(path)],check=True)
    audited=json.loads(output.read_text());observed=result['metrics']
    for key in ('n','no_token_count','n_with_token'):
        if audited[key]!=observed[key]:raise ValueError('offline audit denominator differs')
    for key in ('direct_accuracy','adherence'):
        for a,b in zip([audited[key]['estimate'],*audited[key]['ci95']],
                       [observed[key]['estimate'],*observed[key]['ci95']]):
            if not math.isclose(a,b,abs_tol=1e-12):raise ValueError('offline audit metric differs')
    if not math.isclose(audited['program_accuracy']['estimate'],
            observed['reference_diagnostics']['subset_program_accuracy'],abs_tol=1e-12):
        raise ValueError('offline program accuracy differs')
    return audited['program_accuracy'],{'path':str(output),'sha256':file_digest(output),
        'config':str(path),'audit_source_sha256':file_digest(script)}


def validate_result(result, original, expected_n):
    """Reject a sample, changed frozen weights, or the historical wrong denominator."""
    if result['metrics']['n'] != expected_n:
        raise ValueError('result does not cover the full pool')
    if result['reader_artifact']['sha256'] != original['reader_artifact']['sha256']:
        raise ValueError('reader differs from the selected Table 1 reader')
    if result['selection']['speaker_sha256'] != original['selection']['speaker_sha256']:
        raise ValueError('speaker differs from the validation-selected speaker')
    if result['metrics']['metric_version'] != 'emitted_result_v2':
        raise ValueError('adherence must use the emitted-result denominator')


def run(cfg):
    root=Path(cfg['output_dir']); root.mkdir(parents=True,exist_ok=True)
    master=json.loads(Path(cfg['original_summary']).read_text())
    rows=[]; provenance=[]
    for cell in cfg['cells']:
        task,family=cell['task'],cell['backbone']
        old=next(r for r in master['rows'] if (r['task'],r['backbone'])==(task,family))
        path=Path(cell['evaluation_summary']); result=json.loads(path.read_text())
        if cell.get('path_map'):
            returned=json.loads(Path(cfg['return_verification']).read_text())['files']
            if returned.get(str(path.resolve()))!=file_digest(path):
                raise ValueError('remote summary was not verified against returned SHA256SUMS')
        validate_result(result,old,SIZES[task])
        if (result['config']['task'],result['config']['backbone'])!=(task,family):
            raise ValueError('wrong cell in result')
        def local(name):
            for remote,prefix in cell.get('path_map',{}).items():
                if name.startswith(remote+'/'):return Path(prefix+name[len(remote):])
            return Path(name)
        frozen=result['metrics']['frozen_generations']; stream=local(frozen['path'])
        if file_digest(stream)!=frozen['sha256']:raise ValueError('generation hash differs')
        ids=[json.loads(s)['id'] for s in stream.read_text().splitlines()]
        # Compare against the original manifest, whose public IDs are mount-independent.
        original=json.loads(Path(old['source']['path']).read_text())
        manifest=json.loads(Path(original['config']['manifest']).read_text())
        pool=manifest['splits'][original['config']['evaluation_split']]['inputs']
        if file_digest(pool['path'])!=pool['sha256']:raise ValueError('public pool hash differs')
        public={json.loads(s)['id'] for s in Path(pool['path']).read_text().splitlines()}
        # CLUTRR's declared OOD pool is the selected length>=5 public subset.
        if task=='clutrr':
            public={r['id'] for s in Path(pool['path']).read_text().splitlines()
                    if (r:=json.loads(s)).get('metadata',{}).get('length',10**9)>=5}
        if len(ids)!=len(set(ids)) or set(ids)!=public:
            raise ValueError(f'full public ID coverage differs: {task}/{family}')
        program,audit=program_interval(cfg,old,result,stream,root)
        row=deepcopy(old); row.update(source={'path':str(path),'sha256':file_digest(path)},
            metrics=result['metrics']|{'program_accuracy':program}, generation_selection=result['selection'],
            full_pool=True, local_generations={'path':str(stream),'sha256':frozen['sha256']})
        row['supplemental_audit']=audit
        row['program_accuracy']=result['metrics']['reference_diagnostics']['subset_program_accuracy']
        rows.append(row)
        provenance.append({'task':task,'backbone':family,'summary':row['source'],
                           'generations':row['local_generations'],'unique_ids':len(ids)})
    if {(r['task'],r['backbone']) for r in rows}!={(t,b) for t in SIZES for b in ('qwen','gemma')}:
        raise ValueError('all ten full-pool cells are required')
    summary={**master,'status':'complete','config':cfg,'rows':rows,'missing':[],
        'updated_at_utc':datetime.now(timezone.utc).isoformat(),'full_pool_verification':provenance}
    (root/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    macros=[]; table=[r'\begin{tabular}{lllrlr}',r'\hline',
        r'Task & Backbone & Adherence [95\% CI] & No token & Direct accuracy [95\% CI] & $n$ \\',r'\hline']
    report=['# Full-pool spoken results','',f"Config: `{cfg['config_path']}`",'',master['definition'],'',
        '| Cell | Spoken accuracy [95% CI] | Program accuracy [95% CI] | Adherence [95% CI] | No token | n |',
        '|---|---|---:|---|---:|---:|']
    for row in rows:
        task,family=row['task'],row['backbone']; m=row['metrics']
        report.append(f"| {task} {family} | {formatted(m['direct_accuracy'])} | {formatted(m['program_accuracy'])} | {formatted(m['adherence'])} | {m['no_token_count']} | {m['n']} |")
        macros.append(f"% {task}/{family}: {row['source']['path']} SHA256 {row['source']['sha256']}")
        for key,label in [('adherence','Adherence'),('direct_accuracy','DirectAcc'),('program_accuracy','ProgramAcc')]:
            v=m[key]
            for suffix,number in [('',v['estimate']),('Low',v['ci95'][0]),('High',v['ci95'][1])]:
                name=macro_name(task,family,label+suffix).replace('speak','etoe',1)
                macros.append(r'\newcommand{\%s}{%.4f}'%(name,number))
        for label,number in [('NoToken',m['no_token_count']),('N',m['n'])]:
            name=macro_name(task,family,label).replace('speak','etoe',1)
            macros.append(r'\newcommand{\%s}{%d}'%(name,number))
        table.append(f"{task} & {family} & {formatted(m['adherence'])} & {m['no_token_count']} & {formatted(m['direct_accuracy'])} & {m['n']}"+r' \\')
    table += [r'\hline',r'\end{tabular}']
    (root/'end_to_end_macros.tex').write_text('\n'.join(macros)+'\n')
    (root/'end_to_end_results.tex').write_text('\n'.join(table)+'\n')
    (root/'results.md').write_text('\n'.join(report)+'\n')
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);a=p.parse_args()
    run(json.loads(a.config.read_text())|{'config_path':str(a.config.resolve())})

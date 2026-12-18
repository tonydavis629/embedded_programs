"""Render spoken Figure 4/5 and exact prose proposals exclusively in a paper copy."""
import argparse
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from embedded_programs.evaluation.paper_study.data import file_digest

EQUAL_DATA={'clutrr':32768,'superclevr':8192}
CAPTION4='Large SPACE Soft markers score the generated answer text; earlier checkpoints have no fitted speaker and score the program result.'
CAPTION5='SPACE Soft bars score the answer text generated from the result token; Commit and the text baselines score the compiled result.'


def spoken_point(point,row):
    """Return a spoken replacement only for the matching equal-data Soft checkpoint."""
    if (point['arm']!='Soft' or point['checkpoint']['examples']!=EQUAL_DATA.get(point['task'])
        or (point['task'],point['backbone'])!=(row['task'],row['backbone'])):
        return None
    m=row['metrics']; a=m['direct_accuracy']
    return point['original_accuracy']|{'ood_accuracy':a['estimate'],'low':a['ci95'][0],
        'high':a['ci95'][1],'n':m['n'],'readout':'spoken','spoken_source':row['source']}


def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2)+'\n')


def completed_baseline(point,evaluation,value,source):
    """Fill a pending accuracy only from the same checkpoint's completed evaluation."""
    if point.get('original_accuracy') is not None:
        raise ValueError('baseline accuracy is already present')
    if point['checkpoint']!=evaluation['checkpoint']:
        raise ValueError('baseline checkpoint differs')
    return {'examples':point['checkpoint']['examples'],'minutes':point['checkpoint']['seconds']/60,
        'trajectory':point['trajectory'],'ood_accuracy':value['acc'],'low':value['low'],
        'high':value['high'],'n':value['n'],'readout':'compiled','source':source}


def spoken_domains(config,indexed, *, label='SPACE Soft'):
    """Replace one SPACE metric source while preserving other arms and display settings."""
    config=deepcopy(config)
    for panel in config['panels']:
        task={'gsm':'gsm8k'}.get(panel['key'],panel['key'])
        for group in panel['groups']:
            family='gemma' if 'Gemma' in group['backbone'] else 'qwen'
            row=indexed[(task,family)]
            for arm in group['arms']:
                if arm['label']==label:
                    display={k:v for k,v in arm.items() if k in
                             ('label','short','color','hatch','legend','plot')}
                    arm.clear();arm.update(display,kind='spoken',source=row['source'],
                        metrics=row['metrics']['direct_accuracy'],n=row['metrics']['n'])
    return config


def propose_text(copy,original_paper,indexed,precision_evidence=None):
    """Apply exact proposals in the copy and retain their original file/line evidence."""
    # Exact text proposals are applied only to the copy and reference original source lines.
    edits=[]
    def edit(relative,old,new):
        path=copy/relative;text=path.read_text()
        if text.count(old)!=1:raise ValueError('proposal is not unique: '+old[:100])
        source=(original_paper/relative).read_text();position=source.find(old)
        edits.append({'file':'paper/'+relative,'line':source[:position].count('\n')+1,
                      'old':old,'new':new})
        path.write_text(text.replace(old,new))
    main=(copy/'main.tex').read_text()
    start=main.index('\\caption{Out-of-distribution (OOD) accuracy (top)')
    end=main.index('\\label{fig:main_results}',start)
    old=main[start:end]
    new=old.replace('The SPACE curves use the Soft readout, which\nruns the compiled program on the argument distributions.',CAPTION4+' Later unmarked checkpoints also score the program result. Brier scores the compiled answer distribution.')
    edit('main.tex',old,new)
    old='\\caption{Test accuracy by method on each dataset.'
    edit('main.tex',old,old+' '+CAPTION5)
    old=re.search(r'With a speaker fitted to each SPACE Soft checkpoint,.*?\(Table~\\ref\{tab:adherence\}\)\.',main).group(0)
    new='Final SPACE Soft results in Figures~\\ref{fig:main_results} and~\\ref{fig:domains} score the answer text generated from the result token on the full test pools, using speakers fitted to the final Table~\\ref{tab:results} readers (Table~\\ref{tab:adherence}).'
    edit('main.tex',old,new)
    old='SPACE Soft scores 0.781 OOD on Qwen and 0.738 on Gemma'
    qwen=indexed[('clutrr','qwen')]['metrics']['direct_accuracy']['estimate']
    gemma=indexed[('clutrr','gemma')]['metrics']['direct_accuracy']['estimate']
    edit('main.tex',old,f'SPACE Soft spoken accuracy is {qwen:.3f} OOD on Qwen and {gemma:.3f} on Gemma')
    edit('main.tex',r'\unbold{\onePassCubGemmaSoftAcc} Soft',r'\unbold{\etoeCubGemmaDirectAcc} spoken Soft')
    edit('main.tex',r'\unbold{\onePassCubGemmaCommitAcc} Commit',r'\unbold{\domainCubGemmaSpaceCommitAcc} Commit')
    edit('appendices/vtok.tex','We use all CLUTRR OOD, GSM8K and SATBench test examples and fixed 2,000-example samples from CUB and Super-CLEVR OOD.',
        'We use the full CLUTRR OOD (826), CUB (5,794), Super-CLEVR OOD (10,355), GSM8K (1,319) and SATBench (2,100) test pools.')
    vtok=(copy/'appendices/vtok.tex').read_text()
    old=re.search(r'Reader hashes match Table~\\ref\{tab:results\}, but.*?Direct accuracy scores the frozen generated text independently\.',vtok).group(0)
    row=indexed[('cub','gemma')];m=row['metrics'];different=len(m.get('program_disagreement_ids',[]))
    diagnosis='Their causes remain unresolved. '
    if precision_evidence:
        if file_digest(precision_evidence['path'])!=precision_evidence['sha256']:
            raise ValueError('precision diagnostic changed')
        evidence=json.loads(Path(precision_evidence['path']).read_text())
        if not all(v['batch_one']['n']==599 and not v['batch_one']['readback_tf32_disabled_difference_ids']
                   for v in evidence['families'].values()):
            raise ValueError('precision prose requires the complete matching validation replay')
        diagnosis=('On the 599-image CUB validation pool, matching batch size and disabling TF32 '
            'removes standalone/readback argmax discrepancies for both backbones; confidence differences remain. '
            'Full-pool generations retain their frozen settings. ')
    edit('appendices/vtok.tex',old,f"Reader hashes match Table~\\ref{{tab:results}}, but CUB Gemma differs from archived program outputs on {different:,} of {m['n']:,} examples; replay differences also occur in other cells. "+diagnosis+'Direct accuracy scores the frozen generated text independently.')
    return edits


def run(cfg):
    repo=Path(__file__).resolve().parents[3];out=Path(cfg['output_dir'])
    summary=json.loads(Path(cfg['summary']).read_text())
    assert summary['status']=='complete' and all(r['full_pool'] for r in summary['rows'])
    indexed={(r['task'],r['backbone']):r for r in summary['rows']}
    original_paper=repo/'paper'; proposed=out/'proposed'; copy=proposed/'paper'
    if copy.exists():raise ValueError('preserve previous render; choose a fresh output directory')
    out.mkdir(parents=True,exist_ok=True)
    shutil.copytree(original_paper,copy,ignore=shutil.ignore_patterns('__pycache__','*.aux','*.log','*.out','*.synctex.gz'))
    snapshot={str(p.relative_to(original_paper)):file_digest(p) for p in original_paper.rglob('*') if p.is_file()}
    dump(out/'paper_source_snapshot.json',snapshot)
    # Import canonical renderers; redirect every installation into the copied tree.
    training=importlib.import_module('scripts.results.main_results_figure')
    domains=importlib.import_module('scripts.results.domain_figure')
    brier=importlib.import_module('scripts.results.brier_results')
    original_plot=training.plotted_accuracy; original_arm=domains.arm_value
    training.__file__=str(copy/'make_training_time.py')
    original_install=training.install
    def install_copy(config,directory):
        for dest in config['install'].values():
            if not Path(dest).is_relative_to(copy):raise ValueError('render attempted to write outside paper copy')
        original_install(config|{'replace_source':True},directory)
    training.install=install_copy;domains.install=install_copy;brier.ROOT=proposed
    expansion_path=Path(cfg['expansion_config']);expansion=json.loads(expansion_path.read_text())
    replacements={}
    for point in expansion['figure_points']:
        row=indexed.get((point['task'],point['backbone']))
        new=spoken_point(point,row) if row else None
        if new is not None:
            checkpoint=Path(point['checkpoint']['path'])/'trainable.pt'
            if file_digest(checkpoint)!=row['reader_artifact']['sha256']:
                raise ValueError('figure point and spoken reader differ: '+point['id'])
            replacements[point['id']]=new
    assert len(replacements)==4
    baseline_completions={}
    for item in cfg.get('complete_missing_baselines',[]):
        point=next(p for p in expansion['figure_points'] if p['id']==item['id'])
        arm=item['source_arm'];source=Path(arm['path'])
        value=original_arm(arm)
        if value['n']!=item['expected_n']:raise ValueError('baseline must cover its full pool')
        evaluation=next(e for e in json.loads(source.read_text())['evaluations']
                        if e['checkpoint']['examples']==arm['examples'])
        scored=evaluation['splits'][arm.get('split','test')]['raw_scored']
        if file_digest(scored['path'])!=scored['sha256']:
            raise ValueError('completed baseline scored rows changed')
        baseline_completions[point['id']]=completed_baseline(point,evaluation,value,
            {'path':str(source),'sha256':file_digest(source),'raw_scored':scored})
    training.plotted_accuracy=lambda point:(replacements.get(point['id']) or
        baseline_completions.get(point['id']) or original_plot(point))
    matrix=json.loads(Path(cfg['matrix_config']).read_text());matrix_out=out/'brier';matrix_out.mkdir()
    shutil.copyfile(Path(matrix['output_dir'])/'results.json',matrix_out/'results.json')
    config_dir=repo/'scripts/data/configs';stamp=cfg['timestamp']
    matrix_path=config_dir/f'{stamp}_spoken_full_pool_brier.json'
    expansion_new=config_dir/f'{stamp}_spoken_full_pool_expansion.json'
    matrix.update(output_dir=str(matrix_out),paper_suggestions=str(matrix_out/'paper_suggestions.md'),paper_expansion=str(expansion_new))
    expansion.update(matrix_config=str(matrix_path),output_dir=str(out/'figure4'),
        source_config=str(expansion_path),spoken_summary=cfg['summary'],
        completed_baselines=baseline_completions)
    dump(matrix_path,matrix);dump(expansion_new,expansion)
    brier.run(matrix_path)
    figure4=out/'figure4/figure/summary.json';four=json.loads(figure4.read_text())
    four.update(accuracy_preserved=False,nonfinal_accuracy_preserved=True,
        spoken_equal_data_points=list(replacements),brier_preserved=True,
        completed_baselines=baseline_completions,existing_baseline_values_preserved=True)
    dump(figure4,four)
    domain_cfg=spoken_domains(json.loads(Path(cfg['domain_config']).read_text()),indexed)
    domain_cfg.update(output_dir=str(out/'figure5'),source_config=cfg['domain_config'],replace_source=True,
        spoken_input_adapter='scripts/eval/result_tokens/spoken_full_pool_figures.py',
        install={'domains.pdf':str(copy/'figures/domains.pdf'),'domain_results.tex':str(copy/'domain_results.tex')})
    domain_path=config_dir/f'{stamp}_spoken_full_pool_domains.json'
    domain_cfg['config_path']=str(domain_path);dump(domain_path,domain_cfg)
    def arm_value(arm):
        if arm['kind']!='spoken':return original_arm(arm)
        a=arm['metrics'];return {'acc':a['estimate'],'low':a['ci95'][0],'high':a['ci95'][1],'n':arm['n']}
    domains.arm_value=arm_value;domains.run(domain_cfg)
    edits=propose_text(copy,original_paper,indexed,cfg.get('replay_precision_evidence'))
    shutil.copyfile(Path(cfg['summary']).parent/'end_to_end_macros.tex',copy/'etoe_macros.tex')
    shutil.copyfile(Path(cfg['summary']).parent/'end_to_end_results.tex',copy/'etoe_readback_table.tex')
    dump(out/'proposed_text_edits.json',{'source_sha256':snapshot['main.tex'],'config':cfg,'edits':edits})
    lines=['# Exact proposed text replacements','',f"Config: `{cfg['config_path']}`",'']
    for e in edits:lines += [f"## {e['file']}:{e['line']}",'','Old:','```tex',e['old'],'```','','New:','```tex',e['new'],'```','']
    (out/'proposed_text_edits.md').write_text('\n'.join(lines))
    # Detect local accidental writes; concurrent paper changes are reported.
    changed=[name for name,h in snapshot.items() if file_digest(original_paper/name)!=h]
    dump(out/'render_validation.json',{'config':cfg,'replaced_figure4_points':list(replacements),
        'completed_baseline_points':list(baseline_completions),
        'figure5_spoken_bars':10,'paper_files_changed_since_snapshot':changed,
        'renderer_sha256':{str(repo/name):file_digest(repo/name) for name in
            ['scripts/results/main_results_figure.py','scripts/results/domain_figure.py','scripts/results/brier_results.py',
             'scripts/eval/result_tokens/spoken_full_pool_figures.py']}})
    return copy


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);a=p.parse_args()
    run(json.loads(a.config.read_text())|{'config_path':str(a.config.resolve())})

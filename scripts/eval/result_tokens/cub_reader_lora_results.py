"""Combine the adopted CUB speakers with the other eight full-pool cells and propose paper artifacts."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import shutil
import subprocess
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from embedded_programs.evaluation.paper_study.data import file_digest
from scripts.eval.result_tokens.adherence import adherence_metrics
from scripts.controls.common import atomic_json


def call(script,path):
    subprocess.run([sys.executable,str(Path(__file__).with_name(script)),str(path)],check=True)


def speaker_receipt(selection, family, original_speakers):
    selected=json.loads(Path(selection).read_text())
    summary_path=Path(selected['run'])/'summary.json';saved=json.loads(summary_path.read_text())
    history=saved['history'];inherited=[];source=None
    init=saved['config'].get('initialize_speaker')
    # Resumed stages carry cumulative history. A weights-only initialization has
    # separate historical exposure, recorded independently of new-reader fitting.
    if init:
        source=Path(original_speakers[family])/'summary.json'
        initial=json.loads(source.read_text());inherited=initial['history']
        if file_digest(source.parent/'readback.pt')!=init['sha256']:
            raise ValueError('speaker initialization lineage changed')
    def counts(rows):
        return {'readback':sum(r['stage']=='readback_training' for r in rows),
                'mixed':sum(r['stage'].startswith('mixed_recovery_') for r in rows)}
    new=counts(history);old=counts(inherited)
    return {'backbone':family,'selection':selected,'training_summary':{'path':str(summary_path),'sha256':file_digest(summary_path)},
        'config':saved['config'],'initialization_summary':{'path':str(source),'sha256':file_digest(source)} if source else None,
        'new_reader_fit_updates':new,'inherited_speaker_updates':old,
        'cumulative_updates':{k:new[k]+old[k] for k in new},
        'before_general':saved['before_general'],'final_general_validation':saved['final_general_validation'],
        'reader_updates':saved['reader_updates'],'pretrained_weight_updates':saved['pretrained_weight_updates']}


def run(cfg):
    root=Path(__file__).resolve().parents[3];out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    stamp=cfg['timestamp'];configs=root/'scripts/data/configs'
    original=json.loads(Path(cfg['full_pool_summary']).read_text())
    result_template=json.loads(Path(cfg['full_pool_results_config']).read_text())
    canonical=json.loads(Path(result_template['original_summary']).read_text())
    # Non-CUB audit inputs retain their canonical A-side manifests and vocabulary;
    # the separately verified D full-pool summaries still supply the new metrics.
    for row in original['rows']:
        if row['task']!='cub':
            row['source']=next(r['source'] for r in canonical['rows']
                if (r['task'],r['backbone'])==(row['task'],row['backbone']))
    master=json.loads(Path(cfg['speaker_master']).read_text())
    receipts={}
    for family in ('qwen','gemma'):
        cell=cfg['cub'][family];new=json.loads(Path(cell['summary']).read_text())
        selection=json.loads(Path(cell['selection']).read_text())
        if selection['speaker_sha256']!=new['selection']['speaker_sha256']:
            raise ValueError('new CUB score differs from frozen validation selection')
        row=next(r for r in original['rows'] if (r['task'],r['backbone'])==('cub',family))
        validation=json.loads(Path(selection['validation_artifact']).read_text())
        record=next(r for r in validation['results'] if r['run']==selection['run'])
        row.update(source={'path':cell['summary'],'sha256':file_digest(cell['summary'])},
            reader_artifact=new['reader_artifact'],selection=selection,generation_selection=selection,
            validation_metrics=adherence_metrics(record['records'],'cub'),language_development=new['language_development'],metrics=new['metrics'])
        declared=next(c for c in master['cells'] if (c['task'],c['backbone'])==('cub',family))
        declared.update(selection_artifact=cell['selection'],reader_artifact=new['reader_artifact'])
        receipts[family]=speaker_receipt(cell['selection'],family,cfg['original_speakers'])
    baseline=out/'adopted_selection_master.json';atomic_json(baseline,original)
    speaker_master=out/'speaker_master.json';atomic_json(speaker_master,master)
    atomic_json(out/'speaker_training_receipts.json',{'config':cfg,'cells':receipts})
    result=deepcopy(result_template)
    result.update(timestamp=stamp,output_dir=str(out),original_summary=str(baseline))
    for c in result['cells']:
        if c['task']=='cub':
            c.update(evaluation_summary=cfg['cub'][c['backbone']]['summary']);c.pop('path_map',None)
    result_path=configs/f'{stamp}_cub_adopt_results_aggregate.json';atomic_json(result_path,result)
    call('spoken_full_pool_results.py',result_path)
    ppl=json.loads(Path(cfg['perplexity_results_config']).read_text())
    ppl.update(master_config=str(speaker_master),output_dir=str(out))
    for c in ppl['cells']:
        if c['task']=='cub':c['summary']=cfg['cub'][c['backbone']]['perplexity']
    ppl_path=configs/f'{stamp}_cub_adopt_perplexity_aggregate.json';atomic_json(ppl_path,ppl)
    call('end_to_end_perplexity_results.py',ppl_path)
    language=json.loads((out/'perplexity_summary.json').read_text())
    if language['status']!='complete' or len(language['rows'])!=10:
        raise ValueError('all ten frozen-speaker perplexity cells are required')
    # The domain renderer already understands ordinary compiled scored summaries.
    # Supply the new fixed-epoch Commit; spoken_domains replaces Soft independently.
    domain=json.loads(Path(cfg['domain_config']).read_text())
    domain['purpose']='Adopted CUB epoch-40 Commit and selected-speaker spoken Soft; preserve the other arms and display settings.'
    for family in ('qwen','gemma'):
        run_path=Path(cfg['cub'][family]['reader_run']);run=json.loads(run_path.read_text())
        final=run['fixed_evaluations']['40'];scored=final['scored']
        if file_digest(scored['path'])!=scored['sha256']:raise ValueError('new reader scored rows changed')
        wrapper=out/f'cub_{family}_compiled_summary.json'
        atomic_json(wrapper,{'status':'complete','source':{'path':str(run_path),'sha256':file_digest(run_path)},
            'evaluations':[{'checkpoint':{'examples':215800,'seconds':run['training_seconds']},
                'splits':{'test':{'raw_scored':scored}}}]})
        group=next(g for p in domain['panels'] if p['key']=='cub' for g in p['groups'] if g['key']==f'cub_{family}')
        arm=next(a for a in group['arms'] if a['label']=='SPACE Commit')
        arm.clear();arm.update(label='SPACE Commit',kind='summary',path=str(wrapper),readout='commit',examples=215800)
    domain_path=configs/f'{stamp}_cub_adopt_domains_input.json';atomic_json(domain_path,domain)
    figs=json.loads(Path(cfg['figure_template']).read_text())
    figs.update(timestamp=stamp,output_dir=str(out/'figures'),summary=str(out/'summary.json'),domain_config=str(domain_path))
    precision=out/'reader_replay_checks.json'
    figs['replay_precision_evidence']={'path':str(precision),'sha256':file_digest(precision)}
    figs_path=configs/f'{stamp}_cub_adopt_figures.json';atomic_json(figs_path,figs)
    call('spoken_full_pool_figures.py',figs_path)
    paper=out/'figures/proposed/paper'
    shutil.copyfile(out/'perplexity_table.tex',paper/'etoe_perplexity_table.tex')
    edits=[];path=paper/'appendices/vtok.tex';text=path.read_text();source=(root/'paper/appendices/vtok.tex').read_text()
    def edit(old,new):
        nonlocal text
        if text.count(old)!=1:raise ValueError('training text proposal is not unique: '+old)
        edits.append({'file':'paper/appendices/vtok.tex','line':source[:source.index(old)].count('\n')+1,'old':old,'new':new})
        text=text.replace(old,new)
    q=receipts['qwen']['cumulative_updates'];g=receipts['gemma']['cumulative_updates']
    edit('CUB-200 & 6,144 + 0 & 10,240 + 200',f'CUB-200 & {q["readback"]:,} + {q["mixed"]:,} & {g["readback"]:,} + {g["mixed"]:,}')
    old='CLUTRR on both backbones and GSM8K Qwen continue matching-reader speakers;\nthe other fits start fresh.'
    new=('CLUTRR on both backbones and GSM8K Qwen continue matching-reader speakers. '
         'CUB uses the adopted seed-0 epoch-40 readers, with their trained reader LoRAs frozen. ')
    for family,label in [('qwen','Qwen'),('gemma','Gemma')]:
        if receipts[family]['initialization_summary']:
            new+=f'Its {label} speaker initializes only the bridge and upper speaker from the previous fit and is refitted on the new reader. '
        else:
            new+=f'Its {label} speaker starts fresh. '
    new+='The other fits start fresh.'
    edit(old,new)
    if receipts['gemma']['config'].get('ambiguous_replay_fraction',.5)!=.8:
        edit('increased to 80\\% in the final CUB Gemma and both Super-CLEVR continuations.',
             'increased to 80\\% in both Super-CLEVR continuations.')
    # Report reader and speaker effects honestly; the old interface-only claim
    # cannot describe a new CUB checkpoint that also changes lower-layer LoRAs.
    old=('Qwen checkpoints received no mixed-recovery updates, so their test perplexities '
         '(12.80--15.06, against 12.75 for the base model) reflect the interface alone (Table~\\ref{tab:perplexity}).')
    ppls=json.loads((out/'perplexity_summary.json').read_text())['rows']
    qvals=[r['space']['test']['perplexity'] for r in ppls if r['backbone']=='qwen']
    gvals=[r['space']['test']['perplexity'] for r in ppls if r['backbone']=='gemma']
    new=(f'Qwen test perplexities span {min(qvals):.2f}--{max(qvals):.2f}, against 12.75 for the base model. '
         'The adopted CUB measurements include its trained reader LoRA and fitted speaker; the table measures their combined effect (Table~\\ref{tab:perplexity}).')
    edit(old,new)
    edit('post-recovery Gemma E4B test perplexities (13.02--15.92)',f'post-recovery Gemma E4B test perplexities ({min(gvals):.2f}--{max(gvals):.2f})')
    if q['mixed'] or g['mixed']!=200:
        old=('Each Gemma lineage triggers one 200-update recovery block when development\nperplexity exceeds 30, alternating 100 pretraining-text updates with 100 updates\nof its task/result recipe; no Qwen lineage triggers recovery.')
        new=('Mixed recovery triggers when development perplexity exceeds 30, alternating pretraining text and task/result updates in 200-update blocks. The CUB cumulative mixed-update counts are shown below; the other four Gemma lineages each use one block and their Qwen counterparts use none.')
        edit(old,new)
    path.write_text(text)
    atomic_json(out/'speaker_text_edits.json',{'config':cfg,'edits':edits})
    lines=['# Adopted CUB speaker text proposals','',f'Config: `{cfg["config_path"]}`','']
    for e in edits:lines += [f'## {e["file"]}:{e["line"]}','','Old:','```tex',e['old'],'```','','New:','```tex',e['new'],'```','']
    lines += ['Figure 4 currently contains only CLUTRR and Super-CLEVR. No CUB trajectory is present. Drop earlier frozen-reader CUB points from any expanded adopted-reader curve; the old and new readers do not form one training trajectory. Figure 5 uses the adopted CUB spoken Soft scores and adopted compiled Commit scores.','',
        'These are Owner 2 proposals. Owner 1 supplies Table 1, calibration and trained-reader protocol edits; the coordinator should combine them before the final paper build.']
    (out/'speaker_text_edits.md').write_text('\n'.join(lines)+'\n')
    pdf=json.loads(Path(cfg['pdf_template']).read_text());pdf.update(output_dir=str(out/'figures'))
    pdf_path=configs/f'{stamp}_cub_adopt_pdf.json';atomic_json(pdf_path,pdf)
    call('paper_spoken_full_pool_pdf.py',pdf_path)
    final=json.loads((out/'summary.json').read_text())
    previous=json.loads(Path(cfg['full_pool_summary']).read_text())
    for row in final['rows']:
        if row['task']=='cub':
            frozen=json.loads(Path(cfg['cub'][row['backbone']]['selection']).read_text())
            if row['selection']!=frozen or row['metrics']['n']!=5794:
                raise ValueError('adopted CUB selection or full-pool coverage changed')
        else:
            old=next(r for r in previous['rows'] if (r['task'],r['backbone'])==(row['task'],row['backbone']))
            if row['metrics']!=old['metrics']:
                raise ValueError('a non-CUB metric changed during CUB adoption')
    render=json.loads((out/'figures/render_validation.json').read_text())
    pdf_check=json.loads((out/'figures/pdf_validation.json').read_text())
    if render['paper_files_changed_since_snapshot'] or not pdf_check['acceptance_passed']:
        raise ValueError('paper-copy rendering acceptance failed')
    artifacts=['summary.json','perplexity_summary.json','end_to_end_macros.tex',
        'end_to_end_results.tex','perplexity_table.tex','speaker_training_receipts.json',
        'speaker_text_edits.json','figures/proposed_text_edits.json',
        'figures/figure4/figure/main_results.pdf','figures/figure5/domains.pdf',
        'figures/proposed/paper/main.pdf']
    replacements={'end_to_end_macros.tex':'paper/etoe_macros.tex',
        'end_to_end_results.tex':'paper/etoe_readback_table.tex',
        'perplexity_table.tex':'paper/etoe_perplexity_table.tex',
        'figures/figure4/figure/main_results.pdf':'paper/figures/main_results.pdf',
        'figures/figure5/domains.pdf':'paper/figures/domains.pdf',
        'figures/figure5/domain_results.tex':'paper/domain_results.tex'}
    atomic_json(out/'owner2_integration_manifest.json',{'config':cfg,
        'scope':'Owner 2 proposals; combine Owner 1 reader/calibration/protocol proposals before final integration.',
        'replacements':[{'source':str(out/source),'sha256':file_digest(out/source),'destination':dest}
            for source,dest in replacements.items()],
        'attention_recommendation':{name:{'path':path,'sha256':file_digest(path)}
            for name,path in cfg.get('attention_proposal',{}).items()},
        'exact_text_edits':[str(out/'figures/proposed_text_edits.json'),str(out/'speaker_text_edits.json')]})
    artifacts.append('owner2_integration_manifest.json')
    atomic_json(out/'completion.json',{'status':'complete','config':cfg,
        'non_cub_metrics_preserved':True,'paper_source_unchanged':True,
        'pdf_acceptance':pdf_check['acceptance_passed'],
        'artifacts':{name:file_digest(out/name) for name in artifacts}})
    print('CUB ADOPT E2E REPORT BUILD COMPLETE',out,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);a=p.parse_args()
    run(json.loads(a.config.read_text())|{'config_path':str(a.config.resolve())})

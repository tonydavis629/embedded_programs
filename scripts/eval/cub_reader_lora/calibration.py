"""Report-only adoption of live CUB laws using the paper's existing scorers."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump
from embedded_programs.evaluation.confidence_calibration import apply_calibrator, fit_calibrator
from scripts.eval.calibration.brier_matrix import complete_source, comparison
from scripts.eval.calibration.corp import (collect_endpoints, prepared, native_rows,
    _paired, _write_csv, corp, common_accuracy)
from scripts.controls.vote_and_temperature import score_c1, score_c3
from scripts.eval.cub_reader_lora.exports import checked


def matched_curves(cfg, out):
    """Nearest archived text checkpoint per live checkpoint; report gaps, never select models."""
    matches, points = [], []
    for family in cfg['runs']:
        run = json.loads(Path(cfg['runs'][family]).read_text())
        candidates = []
        for spec in cfg['matching_text'][family]:
            native = native_rows(spec['summary'])
            data = prepared(native['raw'], native['calibrated'], 'cub', spec['arm'])
            candidates.append((spec, data))
        for epoch, test in run['fixed_evaluations'].items():
            dev = next(h['validation'] for h in run['history'] if h['epoch'] == int(epoch))
            raw = [r for r in read_jsonl(checked(test['scored'])) if r['readout'] == 'soft']
            development = [r for r in read_jsonl(checked(dev['scored'])) if r['readout'] == 'soft']
            fitted = fit_calibrator(development, split='validation', ridge=run['config']['calibration_ridge'])
            live = prepared(raw, apply_calibrator(raw, fitted), 'cub', 'Soft')
            point = {'id': f'cub_{family}_live_epoch{epoch}', 'task': 'cub', 'backbone': family,
                     'epoch': int(epoch), 'examples': int(epoch)*5395, **corp(live['p'],live['y'])}
            points.append(point)
            for arm in ('SFT', 'GRPO'):
                choices = [(s, d, common_accuracy(live,d)) for s,d in candidates if s['arm']==arm]
                if not choices:
                    continue
                spec, other, shared = min(choices,key=lambda x:(abs(x[2]['left_accuracy']-x[2]['right_accuracy']),x[0]['examples']))
                kw={'n_boot':cfg['curve_bootstrap_replicates'],'seed':cfg['seed']}
                matches.append({'space_id':point['id'],'other_id':spec['summary'],
                    'task':'cub','backbone':family,'other_arm':arm,
                    'space_accuracy':shared['left_accuracy'],'other_accuracy':shared['right_accuracy'],
                    'accuracy_gap_abs':abs(shared['left_accuracy']-shared['right_accuracy']),
                    'paired_accuracy_n':shared['n'],
                    'comparison_scope':'nearest available archived checkpoint; descriptive test-accuracy matching only',
                    'paired_mcb_difference':_paired(live,other,**kw),
                    'paired_failure_gated_mcb_difference':_paired(live,other,**kw,failure_gated=True),
                    'paired_dev_mcb_difference':_paired(live,other,**kw,mapped=True) if other['cal_p'] is not None else None})
    dump(out/'accuracy_matched_curves.json',{'config':cfg,'points':points,'matches':matches})
    _write_csv(out/'accuracy_matched_points.csv',points)
    _write_csv(out/'accuracy_matched_pairs.csv',matches)
    return matches


def run(cfg):
    out = Path(cfg['output_dir']); out.mkdir(parents=True,exist_ok=True)
    original = json.loads(Path(cfg['matrix_config']).read_text())
    matrix = {k:original[k] for k in ('n_questions','samples_per_question','seed','bootstrap_replicates','selected_inputs')}
    matrix.update(output_dir=str(out/'matrix'),sources=[],jobs=[],cached_jobs=[])
    Path(matrix['output_dir']).mkdir(exist_ok=True)
    exports=[]
    for family in cfg['runs']:
        summary_path=Path(cfg['exports'][family])
        export=json.loads(summary_path.read_text())
        exports.append({'backbone':family,'predictions':export['test']['predictions'],
                        'checkpoint':export['checkpoint'],'replay':export['replay']})
        matrix['sources'].append({'task':'cub','backbone':family,'method':'SPACE','summary':str(summary_path)})
        matrix['sources'] += [s for s in original['sources'] if s['task']=='cub' and s['backbone']==family and s['method']=='SFT']
        # C1 reads existing immutable K=8 calls. Symlinks preserve the original receipts.
        link=Path(matrix['output_dir'])/f'cub_{family}_SFT'
        if not link.exists():link.symlink_to(Path(original['output_dir'])/link.name,target_is_directory=True)
    dump(out/'exports.json',{'config':cfg,'sources':exports})
    matrix['space_exports']={'cub':str(out/'exports.json')}
    dump(out/'matrix_config.json',matrix)
    old=json.loads(Path(original['output_dir'],'results.json').read_text())
    rows=[r for r in old['rows'] if r['task']=='cub' and r['backbone'] in cfg['runs'] and r['arm'] not in ('Soft','Commit')]
    for source in matrix['sources']:
        if source['method']=='SPACE': rows += complete_source(source,matrix)
    result={'config':matrix,'rows':rows,'paired':comparison(rows,matrix)}
    dump(out/'matrix/results.json',result)
    # Retain explicit full laws AND exact selected 128-row laws for each readout.
    selected={r['id'] for r in read_jsonl(checked(matrix['selected_inputs']['cub']))}
    for export in exports:
        predictions=read_jsonl(checked(export['predictions']))
        write_jsonl(out/f"{export['backbone']}.brier128.predictions.jsonl",[r for r in predictions if r['id'] in selected])
    analysis=cfg|{'matrix_config':str(out/'matrix_config.json')}
    records,data,missing=collect_endpoints(analysis,out)
    matches=matched_curves(cfg,out)
    controls=cfg|{'output_dir':str(out),'matrix_results':str(out/'matrix/results.json'),
                   'extension_results':cfg['extension_results']}
    score_c1(controls,matrix)
    c3=score_c3(controls)
    c3=[r for r in c3 if r['task']=='cub']
    dump(out/'c3.json',{'config':controls,'rows':c3,
        'scope':'CUB only; no CUB 512-question extension exists in the archived study.'})
    _write_csv(out/'c3.csv',c3)
    text=['% Proposed CUB rows only; 128 fixed questions, K=8 text calls.',r'\begin{tabular}{llcc}',
          r'Backbone & Readout & Brier & Soft $-$ SFT (95\% CI) \\']
    for family in cfg['runs']:
        pair=next(p for p in result['paired'] if p['backbone']==family and {p['left'],p['right']}=={'Soft','SFT'})
        if pair['left']=='Soft':mean,lo,hi=pair['mean'],pair['low'],pair['high']
        else:mean,lo,hi=-pair['mean'],-pair['high'],-pair['low']
        for arm in ('Soft','Commit'):
            row=next(r for r in rows if r['backbone']==family and r['arm']==arm)
            text.append(f"{family.title()} & {arm} & {row['brier']['mean']:.3f} & "+
                        (f'{mean:.3f} [{lo:.3f}, {hi:.3f}]' if arm=='Soft' else '---')+r' \\')
    (out/'cub_brier_rows.tex').write_text('\n'.join(text+[r'\end{tabular}','']))
    # Use the existing appendix renderer with CUB as its sole table task. Do not edit paper/.
    from scripts.eval.calibration import appendix
    import csv
    corpus={r['key']:r for r in csv.DictReader(open(out/'full_pool_corp.csv'))}
    prior_tasks=appendix.TASKS
    appendix.TASKS={'cub':'CUB-200'}
    rendered='\n'.join(appendix.corp_table(corpus))
    appendix.TASKS=prior_tasks
    rendered=rendered.replace('(CLUTRR lengths 5--10, large Super-CLEVR scenes)', '(5,794 CUB test images)')
    rendered=rendered.replace('tab:corp}', 'tab:corp_cub_live}')
    (out/'cub_calibration_appendix.tex').write_text(rendered+'\n')
    close=[m for m in matches if m['accuracy_gap_abs']<=cfg['close_accuracy_gap']]
    dump(out/'summary.json',{'status':'complete','config':cfg,'matrix':str(out/'matrix/results.json'),
        'corp_records':len(records),'missing':missing,'matched_pairs':len(matches),'close_pairs':len(close),
        'close_accuracy_gap':cfg['close_accuracy_gap'],'source_sha256':file_digest(__file__)})
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('config',type=Path)
    args=parser.parse_args();run(json.loads(args.config.read_text())|{'config_path':str(args.config.resolve())})

"""Write exact report-only CUB manuscript replacements from fixed live checkpoints."""
import argparse
from datetime import datetime
import difflib
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[3]))
from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl
from embedded_programs.evaluation.paper_study.engine import dump
from scripts.eval.cub_reader_lora.exports import checked,fixed_checkpoint
from scripts.eval.cub_reader_lora.report import compare


def measured_clock(path,run):
    """Reconstruct load time from the final wall timer and its final write timestamp.

    The final JSON mtime follows the sampled wall timer by one JSON write; hence
    initialization is approximate to that write latency. Training seconds themselves
    are directly synchronized measurements, excluding validation/checkpoint writes.
    """
    finished=path.stat().st_mtime
    began=finished-run['wall_seconds']
    initialized=datetime.fromisoformat(run['launched_at']).timestamp()
    initialization=initialized-began
    if not 0<=initialization<300:
        raise ValueError('final run timestamp no longer reconstructs initialization')
    return {'training_seconds':run['training_seconds'],
        'initialization_seconds_reconstructed':initialization,
        'initialization_plus_training_seconds_approx':initialization+run['training_seconds'],
        'full_run_wall_seconds':run['wall_seconds'],'final_run_mtime_unix':finished,
        'precision_note':'Initialization inferred from final wall timer and JSON mtime; one final JSON-write latency is excluded. Training timer is directly measured and CUDA-synchronized.',
        'scope':'Live image loading/preprocessing, lower-backbone LoRA forward/backward, head and scale optimization; no frozen feature extraction charge, validation, test or checkpoint writes.'}


def generate(cfg):
    out=Path(cfg['output_dir']);out.mkdir(parents=True,exist_ok=True)
    edits=[];sources={};proposed={};metrics={};clocks={};macros=[]
    def edit(file,old,new,reason):
        if file not in sources:
            sources[file]=Path(file).read_text();proposed[file]=sources[file]
        if proposed[file].count(old)!=1:
            raise ValueError(f'old text not unique/current: {file}: {old[:80]}')
        proposed[file]=proposed[file].replace(old,new,1)
        edits.append({'file':file,'old':old,'new':new,'reason':reason})
    for family,path in cfg['runs'].items():
        path=Path(path);run=json.loads(path.read_text());checkpoint=fixed_checkpoint(run);checked(checkpoint)
        if run['status']!='complete':raise ValueError('wait for complete seed0 clock')
        validation=next(h['validation'] for h in run['history'] if h['epoch']==40)
        test=run['fixed_evaluations']['40'];clocks[family]=measured_clock(path,run)
        metrics[family]={'checkpoint':checkpoint,'config':run['config'],
            'validation':validation['metrics'],'test':test['metrics']}
        for split,entry,tag in [('validation',validation,'ID'),('test',test,'')]:
            for mode in ('soft','commit'):
                for metric,suffix in [('acc','Acc'),('ece','Ece')]:
                    name=f'onePassCub{family.title()}{mode.title()}{tag}{suffix}'
                    line=next(s for s in Path('paper/one_pass_results.tex').read_text().splitlines() if '{\\'+name+'}' in s)
                    new='\\newcommand{\\'+name+'}{'+f"{entry['metrics'][mode][metric]:.3f}"+'}'
                    edit('paper/one_pass_results.tex',line,new,'Fixed live reader-LoRA epoch40; raw confidence; formatting emphasis should be recomputed over the final table.')
                    override='\\providecommand{\\'+name+'}{}\\renewcommand{\\'+name+'}{'+f"{entry['metrics'][mode][metric]:.3f}"+'}'
                    macros.append(override)
                    for native in Path('paper').glob('native_results*.tex'):
                        for old_line in native.read_text().splitlines():
                            if '{\\'+name+'}' in old_line and '\\renewcommand' in old_line:
                                edit(str(native),old_line,override,'Update the later native-results override as well; otherwise it silently restores the old value.')
    edit('paper/main.tex','CUB-200 is the exception: its backbone stays frozen and only\nthe adapter trains.',
         'On CUB-200, reader LoRAs below the read layer train jointly with the attribute adapter\nand score scale, using species labels only.','Remove frozen-backbone exception (currently line 158; task referenced prior line 186).')
    edit('paper/appendices/cub.tex','The backbone is frozen. Category queries read image states at layer 14 of Qwen3.5-4B or layer 18',
         'Rank-16, alpha-32 reader LoRAs train the language layers below the read layer jointly with\nthe attribute adapter and score scale; the vision encoder remains frozen. Category queries read\nimage states at layer 14 of Qwen3.5-4B or layer 18','Describe the adopted forward path.')
    gemma=json.loads(Path(cfg['runs']['gemma']).read_text())
    scored=read_jsonl(checked(gemma['fixed_evaluations']['40']['scored']))
    gap=compare([r for r in scored if r['readout']=='soft'],[r for r in scored if r['readout']=='commit'],n_boot=10000)
    # Keep the pair's native result in the machine-readable proposal even if its schema expands.
    dump(out/'soft_commit_paired.json',gap)
    g=metrics['gemma']['test']
    old='0.757 and 0.734 on all 5,794 test images. The paired Soft advantage is 2.33 percentage points\n(95\\% image-bootstrap interval 1.78--2.92).'
    ci=gap['delta_ci']
    new=f"{g['soft']['acc']:.3f} and {g['commit']['acc']:.3f} on all 5,794 test images. The paired Soft-minus-Commit difference is\n{100*ci['mean']:.2f} percentage points (95\\% image-bootstrap interval {100*ci['low']:.2f}--{100*ci['high']:.2f})."
    edit('paper/appendices/cub.tex',old,new,'Replace the old frozen-reader main comparison.')
    edit('paper/appendices/cub.tex','because of training cost. On Gemma, its first update crossing the 385.46-second mark is update 5\n(40 presentations, 404.65 seconds), where 60\\% of its calls are still malformed against the\n28-attribute schema.',
         'because of training cost. The archived Gemma GRPO checkpoint at 40 presentations\n(404.65 seconds, 60\\% malformed calls) used the previous frozen-reader clock. It is a\nhistorical diagnostic, not an equal-clock comparator for the live-reader model.',
         'The old GRPO checkpoint is not at the new live training clock.')
    edit('paper/appendices/cub.tex','The following controls use frozen Gemma E2B features, with fifteen percent of the training images',
         'The following historical controls are separate from the live-reader main comparison.\nThey use frozen Gemma E2B features, with fifteen percent of the training images',
         'Preserve valid historical controls without implying that they characterize live readers.')
    edit('paper/appendices/cub.tex',"under that rule. Against the image annotations, the log-likelihood adapter's attribute accuracy is",
         "under that rule. On the archived frozen-reader Qwen/E4B interfaces, the log-likelihood\nadapter's attribute accuracy against image annotations is",'These attribute-label diagnostics were not rerun on the new models.')
    edit('paper/appendices/additional_controls.tex','CUB controls share frozen features, trainable pooling and budget;',
         'The historical CUB controls, separate from the live-reader main models, share frozen features, trainable pooling and budget;',
         'Scope frozen-feature ablations explicitly.')
    edit('paper/appendices/protocol.tex','Reader LoRAs use rank 16 and alpha 32 where the backbone is trained; frozen-feature\nvision adapters train only the adapter and score scale.',
         'Reader LoRAs use rank 16 and alpha 32, including the CUB language layers below the read\nlayer. The CUB attribute adapter and score scale train jointly; the vision encoder remains frozen.',
         'Remove obsolete main-experiment frozen-feature recipe.')
    edit('paper/appendices/protocol.tex','CUB-200 & Qwen 14; Gemma 18 & Frozen image tokens; 28 category queries, width 512, eight\nattention heads, cross-attention and two query self-attention layers. AdamW lr\n$3\\times10^{-4}$ for the adapter and $10^{-2}$ for the score scale, OneCycle \\citep{smith_superconvergence_2019},\nbatch 48, forty epochs. Gemma E4B for the main result; E2B for controls.',
         'CUB-200 & Qwen 14; Gemma 18 & Live image tokens with lower-language-layer reader LoRA\n(rank 16, alpha 32, dropout 0); 28 category queries, width 512, eight attention heads,\ncross-attention and two query self-attention layers. AdamW lr $3\\times10^{-4}$ for\nLoRA and adapter, $10^{-2}$ for the score scale, OneCycle \\citep{smith_superconvergence_2019};\neffective batch 48, microbatch 8, forty epochs. Gemma E4B for the main result; E2B for historical controls.',
         'Exact live training configuration.')
    qsec=clocks['qwen']['initialization_plus_training_seconds_approx']
    gsec=clocks['gemma']['initialization_plus_training_seconds_approx']
    edit('paper/appendices/protocol.tex','GSM8K 200.22 and 225.85; Super-CLEVR 1,789.83 and 1,417.62; CUB-200 272.50 and 385.46.',
         f'GSM8K 200.22 and 225.85; Super-CLEVR 1,789.83 and 1,417.62. The live CUB-200 reader\nuses approximately {qsec:.2f} seconds on Qwen and {gsec:.2f} on Gemma; existing CUB text\ncheckpoints use the old frozen-reader budgets and are not equal-clock comparisons.',
         'Measured production training plus timestamp-reconstructed initialization; excludes evaluations and checkpoint writes.')
    edit('paper/appendices/protocol.tex','generation; evaluation and checkpoint writing are recorded separately. Both CUB marks include\ntraining-split feature extraction, which SPACE must pay before its head sees an image.',
         'generation; evaluation and checkpoint writing are recorded separately. CUB training now\nincludes live image preprocessing and lower-backbone forward/backward on every presentation;\nthere is no one-time frozen training-feature extraction. Its initialization time is reconstructed\nfrom the recorded final wall timer and write timestamp, to within one JSON-write latency.',
         'Make clock accounting and reconstruction precision explicit.')
    for family,old in [('qwen','4.54'),('gemma','6.42')]:
        edit('paper/appendices/protocol.tex',f'CUB-200 & {family.title()} & {old} &',
             f"CUB-200 & {family.title()} & {clocks[family]['initialization_plus_training_seconds_approx']/60:.2f} &",
             'Replace frozen-reader training minutes with live-reader production measurement.')
    edit('paper/appendices/protocol.tex','checkpoint writing, on one H100. CUB-200 GRPO stops at the\niso-clock mark and has no iso-data run.',
         'checkpoint writing, on one H100. CUB-200 GRPO has only a historical frozen-reader\nclock checkpoint and no iso-data run; it has not been rematched to the live-reader clock.',
         'Retire the implied live-reader iso-clock comparison in the table caption.')
    edit('paper/main.tex','On CUB-200, SPACE acts as a calibrated species classifier inside the VLM. It scores 1.1--2.3 points above a linear probe on the same features, and a shuffled attribute table lowers accuracy by 2.3--11.4 points (Appendix~\\ref{app:extra_controls}).',
         'On CUB-200, SPACE acts as a species classifier inside the VLM. In the historical frozen-reader controls, it scores 1.1--2.3 points above a linear probe on the same features, and a shuffled attribute table lowers accuracy by 2.3--11.4 points (Appendix~\\ref{app:extra_controls}); those controls have not been rerun with the live reader.',
         'The probe and shuffled-table numbers describe archived frozen-reader controls.')
    edit('paper/main.tex',"On CUB-200, answer-only training moves the adapter's visual attention toward the relevant parts of each photograph without any spatial supervision (Figure~\\ref{fig:attention}), and on Gemma Soft outperforms Commit in accuracy and has a slightly lower Brier score.",
         'On CUB-200, joint reader-LoRA and adapter training changes the category-query attention maps without spatial supervision (Figure~\\ref{fig:attention}). Shuffled-category and cross-image floors limit a localization interpretation; the maps do not establish literal attribute semantics. The fixed-checkpoint Soft/Commit accuracies and answer-distribution Brier scores are reported separately.',
         'The live maps and corrected floors do not support a universal grounding claim.')
    edit('paper/main.tex','For ambiguous inputs such as photographs or complicated family stories, the Soft readout consistently outperforms Commit.',
         'Soft preserves input uncertainty that Commit discards; its accuracy advantage varies across tasks and backbones.',
         'Avoid a universal Soft advantage when the live CUB gaps can be small.')
    edit('paper/main.tex','On CUB-200, GRPO was not feasible within the 40-epoch training budget that SFT and SPACE required, so we compare it only at equal clock time, the time SPACE needed for its full run, where its Brier score is 0.90/1.42 against 0.26/0.38 for SPACE Soft.',
         'On CUB-200, GRPO was not run for the 40-epoch iso-data budget. Its archived short-clock checkpoints were matched to the previous frozen-reader SPACE runs and are not equal-clock comparisons for the adopted live-reader models.',
         'Remove obsolete CUB iso-clock Brier numbers and comparison claim.')
    old_caption=next(s for s in Path('paper/appendices/cub.tex').read_text().split('\\caption{')
                     if s.startswith('CUB-200 attention of the smaller'))
    old_caption='\\caption{'+old_caption.split('\\label{fig:attention}')[0].rstrip()
    caption=checked(cfg['attention_caption']).read_text().strip()
    figure=checked(cfg['attention_figure'])
    edit('paper/appendices/cub.tex',old_caption,r'\caption{'+caption+'}',
         f'Use the visually reviewed live Qwen panel-(a)-only figure: {figure}. '
         'Caption is shared with Owner 2; replace the figure asset together with it.')
    for mode in ('Soft','Commit'):
        name=f'approxCubGemma{mode}Acc'
        line=next(s for s in Path('paper/approx_compute_results.tex').read_text().splitlines() if '{\\'+name+'}' in s)
        edit('paper/approx_compute_results.tex',line,'\\newcommand{\\'+name+'}{---}',
             'Retire the obsolete frozen-reader equal-clock SPACE cell until text baselines are rematched.')
    for source in Path('paper').glob('*.tex'):
        text=proposed.get(str(source),source.read_text())
        for old_line in text.splitlines():
            match=re.search(r'\\(?:newcommand|renewcommand)\{\\(approxCub\w+Acc)\}',old_line)
            if match and not old_line.endswith('{---}'):
                name=match[1]
                edit(str(source),old_line,'\\providecommand{\\'+name+'}{}\\renewcommand{\\'+name+'}{---}',
                     'Retire every active CUB iso-clock override; its old budget is unmatched.')
    brier=json.loads(Path(cfg['calibration_results']).read_text())
    matrix={(r['backbone'],r['arm']):r for r in brier['rows']}
    table=Path('paper/appendices/results_table.tex').read_text().splitlines()
    start=next(i for i,line in enumerate(table) if line.startswith('CUB-200 & SFT'))
    for old_line in table[start:start+4]:
        columns=old_line.split(' & ')
        arm=columns[1].removeprefix('SPACE ')
        if arm in ('Soft','Commit'):
            columns[4]=f"{matrix[('qwen',arm)]['brier']['mean']:.3f}"
            columns[8]=f"{matrix[('gemma',arm)]['brier']['mean']:.3f}"
        columns[5]='---';columns[9]=r'--- \\'
        edit('paper/appendices/results_table.tex',old_line,' & '.join(columns),
             'Update fixed-question Brier cells and retire all unmatched CUB iso-clock cells.')
    edit('paper/appendices/results_table.tex','Brier cell.}',
         'Brier cell. CUB iso-clock cells are omitted because the archived text checkpoints\nwere matched to the previous frozen-reader clock, not the adopted live-reader training.}',
         'Explain the missing CUB iso-clock cells directly in the table caption.')
    for family in ('qwen','gemma'):
        pair=next(p for p in brier['paired'] if p['backbone']==family and {p['left'],p['right']}=={'Soft','SFT'})
        mean,lo,hi=(pair['mean'],pair['low'],pair['high']) if pair['left']=='Soft' else (-pair['mean'],-pair['high'],-pair['low'])
        old_line=next(line for line in Path('paper/appendices/brier_intervals.tex').read_text().splitlines()
                      if line.startswith(f'CUB-200 & {family.title()} &'))
        new_line=f'CUB-200 & {family.title()} & {mean:.3f} [{lo:.3f}, {hi:.3f}] & '+r'--- \\'
        edit('paper/appendices/brier_intervals.tex',old_line,new_line,'Same 128 questions and K=8 SFT calls; live-reader answer law.')
    edit('paper/appendices/brier_intervals.tex','which stops at the equal-clock mark and has no equal-data checkpoint.',
         'which has only a historical frozen-reader clock checkpoint and no equal-data checkpoint.',
         'The old GRPO clock is not matched to the adopted reader.')
    edit('paper/appendices/brier_intervals.tex','These results use the GRPO clock checkpoint and are separate from the equal-data comparisons above.',
         'These historical results use GRPO checkpoints matched to the former frozen-reader SPACE clock.\nThey are separate from the equal-data comparisons above and are not equal-clock comparisons\nwith the adopted live-reader SPACE models.',
         'Retain archived GRPO Brier measurements with their actual budget scope.')
    dump(out/'table1_metrics.json',{'config':cfg,'models':metrics})
    dump(out/'training_clocks.json',{'config':cfg,'models':clocks})
    dump(out/'exact_edits.json',{'config':cfg,'edits':edits,
        'source_hashes':{p:file_digest(p) for p in sources}})
    (out/'one_pass_cub_macros.tex').write_text('\n'.join(macros)+'\n')
    patches=[];notes=['# Exact CUB adoption proposals','',f"Config: `{cfg['config_path']}`",'',
        'Report-only replacements; paper sources are untouched. Do not reuse old CUB iso-clock baseline rows as new live-reader comparisons. No text checkpoint at the new clock has been evaluated.','']
    for file,old in sources.items():
        patches+=list(difflib.unified_diff(old.splitlines(True),proposed[file].splitlines(True),fromfile=file,tofile=file))
    (out/'paper_proposal.patch').write_text(''.join(patches))
    for change in edits:
        notes += [f"## {change['file']}",'',change['reason'],'','Old:','```tex',change['old'],'```','','New:','```tex',change['new'],'```','']
    (out/'exact_edits.md').write_text('\n'.join(notes))
    return metrics


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path)
    args=p.parse_args();generate(json.loads(args.config.read_text())|{'config_path':str(args.config.resolve())})

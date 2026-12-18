from pathlib import Path
import json
import argparse
p=argparse.ArgumentParser(description='Draft the audited selected-speaker Training paragraph; never writes paper/.');p.add_argument('config',type=Path);args=p.parse_args();cfg=json.loads(args.config.read_text());base=Path(cfg['training_receipts_dir']);receipt=json.loads((base/'speaker_training_receipts.json').read_text())
tex=r'''\paragraph{Training}
We freeze each Table~\ref{tab:results} SPACE Soft reader and pretrained backbone,
training only a learned result bridge and new LoRAs above the read layer.
CLUTRR on both backbones and GSM8K Qwen continue matching-reader speakers;
the other fits start fresh. Their inherited fits use 128 response-text updates
(batch two); CLUTRR Qwen also inherits 512 answer-balanced updates (batch four,
50\% independently chosen results), and GSM8K Qwen inherits 1,536 independent
numeric-result updates (batch eight).
All remaining readback updates use results chosen independently of the prompt,
with effective batch eight (four for SATBench). Categorical prompts are
answer-balanced; 50\% of synthetic laws have close competing alternatives,
increased to 80\% in the final CUB Gemma and both Super-CLEVR continuations.
The remaining laws are smoothed one-hot codes (exact one-hot in the CUB
continuations). GSM8K instead uses exact signed numbers encoded by the program's
numeric features; the final Gemma continuation broadens the sampled exponent range.
Each Gemma lineage triggers one 200-update recovery block when development
perplexity exceeds 30, alternating 100 pretraining-text updates with 100 updates
of its task/result recipe; no Qwen lineage triggers recovery.
The table gives cumulative readback plus mixed updates, excluding rejected branches.
\begin{center}\small
\begin{tabular}{lrr}
\toprule
Dataset & Qwen & Gemma-E4B \\
\midrule
CLUTRR & 2,688 + 0 & 2,176 + 200 \\
CUB-200 & 6,144 + 0 & 10,240 + 200 \\
Super-CLEVR & 10,240 + 0 & 8,192 + 200 \\
GSM8K & 3,712 + 0 & 6,144 + 200 \\
SATBench & 1,024 + 0 & 1,024 + 200 \\
\bottomrule
\end{tabular}
\end{center}
We select maximum emitted-result adherence on speaker-validation pools of 512
examples for CLUTRR and Super-CLEVR, 599 for CUB-200, 446 for GSM8K, and 128 for
SATBench, retaining the first candidate in a tie. No test score selects a speaker.
At inference the speaker receives only the compiled program's own same-forward
result; missing results are handled by the adherence definition below.
These speaker updates are outside the equal-data budget of the fixed program
readers. Appendix~\ref{app:result_token} describes the result token itself.
'''
# Counts come from the receipt, not independently transcribed TeX numbers.
by_cell={(r['task'],r['backbone']):r['totals'] for r in receipt['cells']}
start=tex.index('CLUTRR & ');end=tex.index('\\bottomrule',start)
lines=[]
for task,label in [('clutrr','CLUTRR'),('cub','CUB-200'),('superclevr','Super-CLEVR'),('gsm8k','GSM8K'),('sat','SATBench')]:
 values=[f"{by_cell[task,f]['readback_updates']:,} + {by_cell[task,f]['mixed_updates']:,}" for f in ('qwen','gemma')]
 lines.append(label+' & '+' & '.join(values)+r' \\')
tex=tex[:start]+'\n'.join(lines)+'\n'+tex[end:]
(base/'speaker_training_paragraph.tex').write_text('% Generated proposal; sources: speaker_training_receipts.json and its training configs.\n'+tex)
flags=[
('5–7','We preserve the existing task adapter ... response text from the corresponding training split.','QUALIFY','Frozen-reader/upper-LoRA claim holds, but most selected stages supervise independently chosen results on training prompts, not their reference response.'),
('7–8','No pretrained backbone weight is updated.','RETAIN','All selected lineages freeze pretrained weights.'),
('8–10','If general-text development perplexity exceeds 30 ... task\'s training responses.','QUALIFY','The trigger holds; alternating task steps follow the stage recipe, usually synthetic result supervision. Each selected Gemma lineage fires once for 200 updates.'),
('10–11','The original program readout and generated text are distinct outputs ...','RETAIN','Table 1 still scores the fixed program; U adds a separate generated-text panel.'),
('12–14','The first CUB recovery block ... eight blocks (1,600 mixed-recovery updates) ...','REMOVE','This describes an obsolete speaker branch; selected E4B has only 200 mixed updates.'),
('15–17','We continue speaker fitting ... 512 ... 4,096 ... 4,096 ... 2,048 ... batches of four.','REPLACE','These are not the selected cumulative recipes; E2B is outside the ten cells. The historical CLUTRR-Qwen 512 stage survives only as an ancestor.'),
('18–20','Except for CUB E4B, these continuations include ... independently ...','REPLACE','Selected CUB E4B uses independent results throughout, including recovery task steps.'),
('20–22','Super-CLEVR receives a further 1,024 updates ...','REPLACE','Selected Qwen: 4096+2048+4096; selected Gemma: 4096+4096 readback plus 200 mixed; the old 1024 branch is absent.'),
('23–25','GSM8K receives 1,536 further updates ... on both backbones ...','REPLACE','Only Qwen inherits that 1536 stage, then adds 2048. Gemma starts fresh with 4096, 200 mixed, then 2048.'),
('25–27','SATBench Gemma receives 1,024 further updates ...','QUALIFY','1024 and batch four are correct, but this is a fresh fit on the Table 1 reader, followed by 200 mixed updates, not the old continuation.'),
('28–29','At inference, the virtual token always contains ...','QUALIFY','Only the own same-forward result is available; do not imply an emitted result on unresolved/zero-mass rows.'),
('30–31','The extra readback updates ... not part of the equal-data comparison ...','RETAIN','Speaker fitting remains outside the fixed Table 1 reader budget.'),
('32','Appendix ... describes the result token itself.','RETAIN','Reference remains valid.')]
md=['','## Current Training paragraph: sentence-by-sentence audit','', 'Snapshot: `paper/appendices/vtok.tex`, lines 4–32 at audit time. Recheck the source before applying.', '', '| Lines | Sentence anchor | Verdict | Reason |','|---|---|---|---|']
md += ['| '+' | '.join(row)+' |' for row in flags]
md += ['', 'The epoch-28 CUB sentence is outside Training (lines 59–61): it is also obsolete. Every selected reader is the Table 1 hash, including epoch-40 CUB Gemma and the current SATBench/Super-CLEVR readers. The old missing-CUB-Qwen / missing-Super-CLEVR-Gemma sentence is likewise obsolete.', '', '## Exact replacement LaTeX', '', 'Replace only the Training block, before `\\paragraph{Perplexity protocol}`. This supersedes the less specific Training replacement in U; do not apply both.', '', '```tex',tex.rstrip(),'```','']
p=base/'speaker_training_receipts.md';current=p.read_text().split('\n## Current Training paragraph:')[0];p.write_text(current+'\n'+'\n'.join(md))
r=json.loads((base/'speaker_training_receipts.json').read_text());r['current_paragraph_sentence_audit']=[dict(zip(['lines','sentence_anchor','verdict','reason'],x)) for x in flags];r['replacement_tex']=str((base/'speaker_training_paragraph.tex').resolve());(base/'speaker_training_receipts.json').write_text(json.dumps(r,indent=2)+'\n')
print(base/'speaker_training_paragraph.tex')

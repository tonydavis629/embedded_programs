"""Refresh unprotected Brier paper results and propose exact protected-text edits."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

ROOT = Path(__file__).resolve().parents[2]
TASKS = {'CLUTRR': 'clutrr', 'CUB-200': 'cub', 'Super-CLEVR': 'superclevr',
         'GSM8K': 'gsm8k', 'SATBench': 'sat'}

BRIER_SECTION = r"""\section{Brier score}
\label{app:brier}
We evaluate the multiclass Brier score $\sum_c(p_c-\mathbf{1}[c=y])^2$
\citep{brier_verification_1950}, including a single failure category with zero
reference probability. This scores the full answer distribution and remains
finite when the correct answer has zero probability; an all-failure forecast
scores 2. Lower is better. It measures overall probabilistic prediction quality,
including calibration and discrimination \citep{murphy_new_1973}, rather than
calibration alone. Because the rule is strictly proper, a forecaster obtains its
best expected score only by reporting its actual answer distribution
\citep{gneiting_strictly_2007}. The score needs no separate confidence value, so
one rule applies to SPACE's exact distribution and to the sampled text methods alike.
For each dataset we select 128 shared Test questions by a fixed hash of public
IDs. SPACE supplies its complete declared answer distribution; each text baseline supplies
SAMPLECOUNT independent native tool-call samples at temperature 1, without top-$k$ or
top-$p$ truncation. We retain failed calls and repeated samples. With $n_c$ samples
in category $c$ and $K=SAMPLECOUNT$, we use the fair multicategory Brier estimator
\citep{ferro_fair_2014}
\[
  1-\frac{2n_y}{K}+\sum_c\frac{n_c(n_c-1)}{K(K-1)}.
\]
For $K$ independent draws, $\mathbb{E}[n_y]=Kp_y$ and
$\mathbb{E}[n_c(n_c-1)]=K(K-1)p_c^2$, so the estimator's expectation is the Brier
score of the sampling distribution. Scoring the empirical frequencies $n_c/K$
directly would overstate it by $(1-\sum_c p_c^2)/K$, up to $1/K$, and so would
penalize the most uncertain text forecasts most.
Zero-shot samples use thinking off, except Gemma on Super-CLEVR, which uses thinking
on. No calibrator is fitted to these scores; Appendix~\ref{app:calibration} fits one to each method's top-label confidence only as a diagnostic.
Paired 95\% bootstrap intervals resample public question
groups and condition on the fitted checkpoints; they are descriptive and are
not adjusted for multiple comparisons. Accuracy retains the full original pools.
SPACE's answer distribution retains its executor's conditioning convention: CLUTRR conditions on
legal derivations, SAT Soft on its retained formula hypotheses, and CUB uses its
score softmax. SAT Commit is a point mass at its hard verdict, not its formula
confidence. GSM8K uses exact numeric answer classes and a disclosed full-distribution
replay that differs from some archived predictions.

\input{appendices/brier_intervals}
\input{appendices/calibration}
"""

DISCUSSION = r"""\paragraph{Probabilistic prediction}
The compiled program propagates the adapter's specified argument distribution
to an answer distribution. This preserves uncertainty under the model but does
not guarantee empirical calibration: errors in argument beliefs, dependence
assumptions, truncation, and distribution shift remain relevant. Minimizing
answer NLL on training data does not ensure a calibrated held-out distribution.
We therefore evaluate complete answer distributions with multiclass Brier and
retain ECE as a separate top-label diagnostic. Lower Brier establishes better
probabilistic answer quality under the declared forecast law, not calibration
alone.
"""

BIB = r"""@article{ferro_fair_2014,
  author={Ferro, Christopher A. T.},
  title={Fair scores for ensemble forecasts},
  journal={Quarterly Journal of the Royal Meteorological Society},
  volume={140}, number={683}, pages={1917--1923}, year={2014},
  doi={10.1002/qj.2270}
}
"""


def write_if_changed(path: Path, content: str) -> bool:
    """Write generated paper content only when its bytes would change."""
    if path.exists() and path.read_text() == content:
        return False
    path.write_text(content)
    return True


def proposed_table(original, records, samples=24):
    """Replace only the two metric cells per row, preserving accuracy and clocks."""
    indexed = {r['key']: r for r in records}
    lines, task = [], None
    for line in original.splitlines():
        cells = line.split('&')
        if len(cells) == 10 and ('SPACE' in cells[1] or cells[1].strip() in ('SFT', 'GRPO')
                                 or 'Zero-shot' in cells[1]):
            if cells[0].strip():
                task = TASKS[cells[0].strip()]
            arm = cells[1].strip().removeprefix('SPACE ')
            if arm.startswith('Zero-shot'):
                arm = 'ZeroShot'
            for family, column in (('qwen', 4), ('gemma', 8)):
                row = indexed.get(f'{task}_{family}_{arm}')
                value = (f"{row['brier']['mean']:.3f}" if row and row['status'] == 'complete'
                         else r'\texttt{pending}' if not row or row['status'] != 'unavailable' else '---')
                if task == 'cub' and arm == 'GRPO':
                    value = r'---$^{\ddagger}$'
                cells[column] = f' {value} '
            line = '&'.join(cells)
        lines.append(line.replace('ECE$\\downarrow$', 'Brier$\\downarrow$'))
    result = '\n'.join(lines) + '\n'
    start, end = result.index('\\caption{'), result.index('\\label{tab:results}')
    caption = r"""\caption{Accuracy and multiclass Brier score (lower is better).
Accuracy retains its original pools. Brier uses 128 shared Test questions per
dataset, SAMPLECOUNT independent tool-call samples per question for SFT/GRPO/zero-shot with a
finite-sample correction, and SPACE's complete declared answer distribution. Failures are
retained. Iso-data checkpoints have matched training presentations; iso-clock
accuracy uses the matched training clock. $^{\S}$CUB-200 SFT iso-clock cells report the full 40-epoch run (27,000 updates); no checkpoint was saved at the trained-reader SPACE clock (99/166 min), and the full run trains far longer than that mark. $^{\P}$CUB-200 text GRPO completed 5 updates by the earlier 4.5/6.4-minute frozen-backbone mark and was not extended to the trained-reader clock. CLUTRR and Super-CLEVR Test are OOD.
GSM8K SPACE Brier uses a disclosed full-distribution replay, not an exact reconstruction
of the archived accuracy predictions. A dash marks an unevaluated or unavailable
Brier cell.}
"""
    return result[:start] + caption.replace('SAMPLECOUNT', str(samples)) + result[end:]


def main_replacements(text, samples):
    """Return exact source/replacement pairs without writing the protected source."""
    edits = []
    def add(old, new):
        if old is None or old not in text:
            return
        edits.append({'old': old, 'new': new})
    def span(begin, finish):
        start = text.find(begin)
        end = text.find(finish, start + len(begin)) if start >= 0 else -1
        return text[start:end] if end >= 0 else None
    add('We show that maintaining belief distributions at inference raises accuracy and lowers expected calibration error in several domains without a calibration-specific loss.',
        'We evaluate accuracy and probabilistic answer quality using multiclass Brier scores, retaining failed executions.')
    add('learn effective and calibrated tool calling behaviour', 'learn tool calling behaviour from answer supervision')
    add(span('\\caption{Out-of-distribution (OOD) accuracy (top)', '\\label{fig:main_results}'), r'''\caption{Out-of-distribution accuracy (top) and multiclass Brier score (bottom; lower is better)
against recorded training clock time on one H100, at the same checkpoints in both rows.
Accuracy retains its original checkpoint evaluation pools; Super-CLEVR intermediate text
points use 2,048 template-stratified questions, with original full-pool evaluations retained
where available. Brier uses 128 shared questions per dataset and SAMPLECOUNT independent native
samples per question for text methods, with the fair finite-sample correction; SPACE Soft
supplies its complete declared answer distribution. Failures are retained. Large markers
indicate 32,768 training presentations on CLUTRR and 8,192 on Super-CLEVR. Each curve is one
fitted seed; descriptive bootstrap intervals and per-point provenance are archived.
Gaps denote pending evaluations. Brier measures probabilistic prediction quality, including
calibration and discrimination. Accuracy by chain length is in Figure~\ref{fig:clutrr_by_length}.}
'''.replace('SAMPLECOUNT', str(samples)))
    add(span('The improved calibration of SPACE follows', '\n\n'), r'''Exact execution propagates the adapter's specified argument beliefs to answers; it does not ensure empirical calibration on held-out data. Table~\ref{tab:results} and Figure~\ref{fig:main_results} therefore evaluate the complete declared answer distributions using multiclass Brier, including failures. Lower Brier indicates better probabilistic answer quality, combining calibration and discrimination. Comparisons use shared questions and a fair finite-sample correction for sampled text baselines; they do not rely on the baselines' geometric-mean token confidence.''')
    add('Soft outperforms Commit on both accuracy and ECE.', 'Soft outperforms Commit on accuracy.')
    add(span('\\paragraph{Calibration}', '\n\\paragraph{'), DISCUSSION.rstrip() + '\n')
    add(span('The method reports a calibrated confidence with each', ' We\nsee no other ethical'), 'The method reports model confidence with each answer. This can help assess a prediction, but it is not a guarantee of correctness or empirical calibration; confidently misread inputs can yield confidently wrong answers, as discussed in Section~\\ref{sec:discussion}.')
    return edits


def run(config_path):
    cfg = json.loads(config_path.read_text())
    output = Path(cfg['output_dir'])
    result = json.loads((output / 'results.json').read_text())
    target = ROOT / 'paper/appendices/results_table.tex'
    original = target.read_text()
    table = proposed_table(original, result['rows'], cfg['samples_per_question'])
    # Every accuracy and training-clock cell must survive byte for byte.
    def accuracy_cells(text):
        return [[c[i] for i in (0, 1, 2, 3, 5, 6, 7, 9)] for line in text.splitlines()
                if len(c := line.split('&')) == 10 and
                ('SPACE' in c[1] or c[1].strip() in ('SFT', 'GRPO') or 'Zero-shot' in c[1])]
    assert accuracy_cells(original) == accuracy_cells(table)
    proposal = output / 'proposed_results_table.tex'; proposal.write_text(table)
    write_if_changed(target, table)
    intervals = [r'\paragraph{Brier comparison uncertainty}',
        r'Table~\ref{tab:brier_intervals} reports paired differences on the same 128 questions. '
        r'Negative values favor SPACE Soft. These are descriptive 95\% cluster-bootstrap intervals '
        r'conditional on one fitted checkpoint, without multiplicity adjustment. '
        r'Intervals crossing zero do not resolve an ordering; they do not establish equivalence. '
        r'The 128-question subset supports only effects its uncertainty can resolve, not precise rankings '
        r'of close methods. Independent native samples estimate the forecast for each question; '
        r'they are not additional independent test questions.',
        r'\begin{table}[h]\centering\small',
        r'\caption{Multiclass Brier differences and paired 95\% intervals; 128 shared questions per dataset. '
        r'Negative values favor SPACE Soft, and an interval that contains zero means the difference is not '
        r'statistically significant. An em dash denotes an equal-data checkpoint that does not exist.}',
        r'\label{tab:brier_intervals}', r'\begin{tabular}{llll}\toprule',
        r'Dataset & Backbone & Soft $-$ SFT & Soft $-$ GRPO \\\midrule']
    paired = {(p['task'], p['backbone'], p['left'], p['right']): p for p in result['paired']}
    for label, task in TASKS.items():
        for family in ('qwen', 'gemma'):
            values = []
            for method in ('SFT', 'GRPO'):
                p = paired.get((task, family, 'Soft', method)); reverse = False
                if p is None:
                    p = paired.get((task, family, method, 'Soft')); reverse = True
                if p:
                    mean, low, high = (-p['mean'], -p['high'], -p['low']) if reverse else (p['mean'], p['low'], p['high'])
                    values.append(f'{mean:.3f} [{low:.3f}, {high:.3f}]')
                else:
                    values.append('---' if task == 'cub' and method == 'GRPO' else r'\texttt{pending}')
            intervals.append(f'{label} & {family.title()} & ' + ' & '.join(values) + r' \\')
    intervals += [r'\bottomrule\end{tabular}\end{table}',
                  r'\paragraph{CUB-200 GRPO clock-budget Brier}',
                  r'These results use the GRPO clock checkpoint and are separate from the equal-data comparisons above.']
    supplement = {r['key']: r for r in result['supplementary']}
    for family in ('qwen', 'gemma'):
        row = supplement.get(f'cub_{family}_GRPO_clock'); b = row.get('brier') if row else None
        value = f"{b['mean']:.3f} [{b['low']:.3f}, {b['high']:.3f}]" if b else r'\texttt{pending}'
        intervals.append(f'{family.title()}: {value}.')
    write_if_changed(ROOT / 'paper/appendices/brier_intervals.tex', '\n'.join(intervals) + '\n')
    write_if_changed(ROOT / 'paper/appendices/brier.tex',
                     BRIER_SECTION.replace('SAMPLECOUNT', str(cfg['samples_per_question'])))
    bib = ROOT / 'paper/refs.bib'
    if 'ferro_fair_2014' not in bib.read_text():
        with bib.open('a') as handle:
            handle.write('\n' + BIB)
    protected = ROOT / 'paper/main.tex'; main_before = protected.read_bytes()
    proposal_issue = None
    try:
        edits = main_replacements(main_before.decode(), cfg['samples_per_question'])
    except ValueError as error:
        # Another coordinator may have applied the protected-text proposals already.
        # That must not stop metric tables or later accuracy/Brier figure refreshes.
        edits = []; proposal_issue = str(error)
    (output / 'proposed_main_replacements.json').write_text(json.dumps({
        'protected_file': str(protected), 'source_sha256': hashlib.sha256(main_before).hexdigest(),
        'config': str(config_path.resolve()), 'replacements': edits,
        'proposal_issue': proposal_issue}, indent=2) + '\n')
    complete = sum(r['status'] == 'complete' for r in result['rows'])
    lines = ['# Brier paper updates and exact protected-text replacements', '',
        f'Config: `{config_path.resolve()}`. Table coverage: {complete}/{len(result["rows"])} complete. '
        'Comparative claims remain provisional until all available cells are scored.', '',
        'The table preserves all existing accuracy and clock cells. Brier uses newly scored distributions; '
        'no ECE value is renamed. Zero-shot and every Figure 4 checkpoint are included. '
        'CUB GRPO clock-budget results are separate from the nonexistent equal-data checkpoints.', '',
        'The unprotected results table and protocol are updated automatically. The protected '
        '`paper/main.tex` remains unchanged. Apply the exact replacements below when ready.', '',
        '## Exact proposed replacements for paper/main.tex', '']
    if proposal_issue:
        lines += ['The protected source changed and the earlier exact passages no longer all match: '
                  + proposal_issue + '. Regenerate the affected prose proposal against the current source.', '']
    for i, edit in enumerate(edits, 1):
        lines += [f'### Replacement {i}', '', 'Replace:', '', '```tex', edit['old'], '```', '',
                  'With:', '', '```tex', edit['new'], '```', '']
    lines += ['## Current paired evidence', '',
        'Negative differences favor the left method. Intervals are descriptive, unadjusted 95% '
        'paired cluster bootstraps on 128 shared questions and one fitted seed.', '',
        '| Dataset | Backbone | Difference | Mean [95% CI] |', '|---|---|---|---:|']
    for row in result['paired']:
        lines.append(f"| {row['task']} | {row['backbone']} | {row['left']} − {row['right']} | "
                     f"{row['mean']:.4f} [{row['low']:.4f}, {row['high']:.4f}] |")
    lines += ['', '## CUB GRPO clock-budget Brier (not equal-data)', '']
    for row in result['supplementary']:
        b = row.get('brier')
        value = f"{b['mean']:.4f} [{b['low']:.4f}, {b['high']:.4f}]" if b else row['status']
        lines.append(f"- {row['key']}: {value}")
    Path(cfg['paper_suggestions']).write_text('\n'.join(lines) + '\n')
    assert protected.read_bytes() == main_before, 'protected main.tex changed during generation'
    print(f'Updated Brier table and protocol; {complete}/{len(result["rows"])} cells complete', flush=True)
    if cfg.get('paper_expansion'):
        from scripts.results.main_results_figure import run_brier
        expansion_path = Path(cfg['paper_expansion'])
        run_brier(json.loads(expansion_path.read_text()), expansion_path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    run(parser.parse_args().config)

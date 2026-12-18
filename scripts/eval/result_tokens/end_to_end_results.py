"""Aggregate frozen end-to-end evaluations; generated TeX stays in reports."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from embedded_programs.evaluation.paper_study.data import file_digest
from scripts.eval.result_tokens.end_to_end import dump
from scripts.eval.result_tokens.adherence import adherence_metrics, macro_name, TASK_NAMES, FAMILY_NAMES


def formatted(metric):
    if metric['estimate'] is None:
        return '—'
    return f"{metric['estimate']:.4f} [{metric['ci95'][0]:.4f}, {metric['ci95'][1]:.4f}]"


def main(cfg):
    out = Path(cfg['output_dir']); out.mkdir(parents=True, exist_ok=True)
    rows, missing = [], []
    master = json.loads(Path(cfg['master_config']).read_text()) if cfg.get('master_config') else {}
    pending_selection = [f"{c['task']}/{c['backbone']}" for c in master.get('cells', [])
                         if c.get('metric_revision_candidate_pending')]
    for cell in cfg['cells']:
        path = Path(cell['evaluation_summary'])
        if not path.exists():
            missing.append(f"{cell['task']}/{cell['backbone']}"); continue
        result = json.loads(path.read_text())
        if result['metrics'].get('metric_version') != 'emitted_result_v2':
            raise ValueError(f're-audit under the emitted-result definition first: {path}')
        selection = result['selection']
        declared = next((c for c in master.get('cells', [])
                         if (c['task'], c['backbone']) == (cell['task'], cell['backbone'])), None)
        if declared and declared.get('selection_artifact'):
            selection = json.loads(Path(declared['selection_artifact']).read_text())
            if selection['speaker_sha256'] != result['selection']['speaker_sha256']:
                raise ValueError(f'evaluation is not the final validation winner: {path}')
        validation_path = Path(selection['validation_artifact'])
        if file_digest(validation_path) != selection['validation_sha256']:
            raise ValueError(f'pinned validation changed: {validation_path}')
        validation = next(r for r in json.loads(validation_path.read_text())['results']
                          if r['run'] == selection['run'])
        rows.append({'task': cell['task'], 'backbone': cell['backbone'],
                     'source': {'path': str(path), 'sha256': file_digest(path)},
                     'reader_artifact': result['reader_artifact'], 'selection': selection,
                     'generation_selection': result['selection'],
                     'validation_metrics': adherence_metrics(validation['records'], validation['task']),
                     'language_development': result['language_development'], 'metrics': result['metrics']})
    summary = {'status': 'partial' if missing or pending_selection else 'complete', 'config': cfg, 'rows': rows,
               'missing': missing, 'selection_pending': pending_selection, 'updated_at_utc': datetime.now(timezone.utc).isoformat(),
               'definition': 'Adherence = matching generated answers / examples with an emitted program result. '
                             'Direct accuracy scores generated text against the reference on all n examples, including no-token examples.',
               'selection': 'Speakers selected on validation only; frozen weights and generation receipts are preserved.',
               'uncertainty': '95% percentile bootstrap over public groups, paired across metrics; adherence uses the emitted-result denominator in each resample.'}
    dump(out/'summary.json', summary)
    comments = ['% Generated from frozen records; source SHA256 below. No paper files modified.']
    tex = [r'\begin{tabular}{lllrlr}', r'\hline',
           r'Task & Backbone & Adherence [95\% CI] & No token & Direct accuracy [95\% CI] & $n$ \\', r'\hline']
    macros = []
    report = [f"# End-to-end results ({summary['status']})", '', f"Config: `{cfg['config_path']}`", '',
              summary['definition'], '', summary['uncertainty'], '', summary['selection'], '',
              '| Cell | Adherence [95% CI] | No token | Direct accuracy [95% CI] | n |',
              '|---|---|---:|---|---:|']
    for row in rows:
        m = row['metrics']; task, family = row['task'], row['backbone']
        comments.append(f"% {task}/{family}: {row['source']['path']} SHA256 {row['source']['sha256']}")
        for key, label in [('adherence', 'Adherence'), ('direct_accuracy', 'DirectAcc')]:
            value = m[key]
            for suffix, number in [('', value['estimate']), ('Low', value['ci95'][0]), ('High', value['ci95'][1])]:
                name = macro_name(task, family, label+suffix).replace('speak', 'etoe', 1)
                macros.append(r'\newcommand{\%s}{%s}' % (name, 'NA' if number is None else f'{number:.4f}'))
        for label, number in [('NoToken', m['no_token_count']), ('N', m['n'])]:
            name = macro_name(task, family, label).replace('speak', 'etoe', 1)
            macros.append(r'\newcommand{\%s}{%d}' % (name, number))
        report.append(f"| {task} {family} | {formatted(m['adherence'])} | {m['no_token_count']} | {formatted(m['direct_accuracy'])} | {m['n']} |")
        tex.append(f"{TASK_NAMES[task]} & {FAMILY_NAMES[family]} & {formatted(m['adherence'])} & {m['no_token_count']} & {formatted(m['direct_accuracy'])} & {m['n']}" + r' \\')
    tex += [r'\hline', r'\end{tabular}']
    report += ['', '## Validation and checkpoint audit', '',
               'Validation adherence below is recomputed from the pinned validation records using the current denominator. '
               'Program replay agreement compares the same-forward result with the saved published prediction; matching failure states establish replay agreement only. '
               'Reader and base checkpoint hashes are verified. Some cells still differ from saved predictions on individual examples; the cause is not established, and no test-driven correction has been applied.', '',
               '| Cell | Validation adherence | Validation no token / n | Published program agreement |',
               '|---|---:|---:|---:|']
    for row in rows:
        v = row['validation_metrics']; replay = row['metrics'].get('program_agreement_with_published')
        agreement = 'NA' if v['agreement'] is None else f"{v['agreement']:.6f}"
        report.append(f"| {row['task']} {row['backbone']} | {agreement} | {v['no_token_count']} / {v['n']} | "
                      + ('NA' if replay is None else f'{replay:.6f}') + ' |')
    for row in rows:
        report += ['', f"### {row['task']} {row['backbone']}", '',
                   f"Reader SHA256: `{row['reader_artifact']['sha256']}`. Speaker SHA256: `{row['selection']['speaker_sha256']}`.",
                   f"Frozen result: `{row['source']['path']}` (SHA256 `{row['source']['sha256']}`)."]
    if pending_selection:
        report += ['', 'Provisional selections awaiting validation-only continuation results: '+', '.join(pending_selection)]
    if missing:
        report += ['', 'Pending: '+', '.join(missing)]
    (out/'end_to_end_results.tex').write_text('\n'.join(comments+tex)+'\n')
    (out/'end_to_end_macros.tex').write_text('\n'.join(comments+macros)+'\n')
    (out/'results.md').write_text('\n'.join(report)+'\n')
    print(json.dumps({'status': summary['status'], 'completed': len(rows), 'missing': missing}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument('config', type=Path); args = parser.parse_args()
    main(json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())})

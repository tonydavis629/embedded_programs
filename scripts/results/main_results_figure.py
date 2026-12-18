"""Main results figure: OOD accuracy and ECE against recorded training clock time.

Each column is one dataset with both backbones; each evaluation entry names its backbone.
Minutes are the recorded initialization plus training seconds at each checkpoint, the same
clocks as the budget appendix. The clock-time curves draw no error bars; the 95% cluster-bootstrap
interval of every point over test stories or scenes (one fitted seed) is kept in summary.json. Horizontal reference lines mark models that were
not fine-tuned. A second row plots raw OOD ECE from the same predictions, and a by-length
panel shows CLUTRR accuracy and ECE by chain length at the equal-data checkpoint. Methods with a training clock but no finished evaluation are drawn as a dotted
line at their clock time and labeled pending; missing checkpoint evaluations are listed in
the summary as pending and skipped.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.results.figure_install import install
from embedded_programs.evaluation.calibration import expected_calibration_error
from embedded_programs.evaluation.paper_study.data import read_jsonl
from embedded_programs.evaluation.stats import cluster_bootstrap_ci

STYLES = {'SFT': ('#4650a8', '-'), 'GRPO': ('#b65c18', '-'),
          'SPACE Soft': ('#197449', '-'), 'SPACE Commit': ('#197449', '--'),
          'SPACE, program-supervised Soft': ('#9c397b', '-'),
          'SPACE, program-supervised Commit': ('#9c397b', '--')}
REFERENCE_STYLES = {'zero-shot CoT': ('#7a7a7a', (0, (4, 2))), 'frozen tool call': ('#b65c18', (0, (1, 1.5))),
                    'zero-shot': ('#b65c18', (0, (1, 1.5))),
                    'zero-shot answer': ('#4650a8', (0, (4, 2))), 'listing-only floor': ('#7a7a7a', (0, (1, 1.5)))}
# Backbones share a panel: filled circles for Qwen, hollow squares for Gemma.
MARKERS = {'Qwen3.5-4B': dict(marker='o', markerfacecolor=None),
           'Gemma-4-E4B-it': dict(marker='s', markerfacecolor='white')}


def in_pool(row, rule):
    """CLUTRR pools the by-length bins at or above a threshold; other tasks use the whole split."""
    return row['length'] >= rule['min_length'] if 'min_length' in rule else True


def pool_metrics(rows, rule):
    """Accuracy with a 95% cluster bootstrap over public groups, and raw ECE, from frozen scored rows."""
    rows = [r for r in rows if in_pool(r, rule)]
    correct = [float(r['correct']) for r in rows]
    ci = cluster_bootstrap_ci(correct, [0.0] * len(rows), [r['group'] for r in rows], n_boot=rule.get('n_boot', 2000))
    return {'ood_accuracy': ci['mean'], 'low': ci['low'], 'high': ci['high'], 'n': ci['n'], 'n_groups': ci['n_groups'],
            'ece': expected_calibration_error([r['conf'] for r in rows], correct)}


def readout_label(training, readout):
    """Keep a supervised diagnostic distinct even without an explicit display label."""
    if readout == 'text':
        return training['method']
    supervision = training.get('supervision', {})
    supervised = (supervision.get('program', 'none') != 'none'
                  or any(s['program'] != 'none' for s in supervision.get('inherited', [])))
    prefix = 'SPACE, program-supervised' if supervised else 'SPACE'
    return f'{prefix} {readout.title()}'


def selected_evaluations(summary, rule):
    """The checkpoint inventory used by both plotting and Brier evaluation."""
    for evaluation in summary['evaluations']:
        checkpoint = evaluation['checkpoint']
        marks = list(checkpoint['marks']) + [v for v in evaluation.get('views', [])
                                           if v == f"data_{checkpoint['examples']}"]
        if any(mark.startswith(tuple(rule.get('marks', ['data_']))) for mark in marks):
            yield evaluation


def series(entry, rule, pending):
    path = Path(entry['summary'])
    if not path.exists():
        pending.append({'summary': str(path), 'backbone': entry['backbone']})
        return {}
    summary = json.loads(path.read_text())
    training = summary['training_config']
    # An optimizer/RNG continuation shares its source trajectory. A fresh
    # relaunch remains separate even when its seed and recipe are identical.
    trajectory = (str(Path(training['extend_from']['path']).parent) if training.get('extend_from')
                  else training.get('output_dir', str(path.parent)))
    points = {}
    for evaluation in selected_evaluations(summary, rule):
        checkpoint = evaluation['checkpoint']
        split = evaluation['splits'][rule.get('split', 'test')]
        scored = read_jsonl(split['raw_scored']['path'])
        for readout in sorted({r['readout'] for r in scored} - set(rule.get('skip_readouts', []))):
            label = readout_label(training, readout)
            points.setdefault(label, []).append(
                {'examples': checkpoint['examples'], 'minutes': checkpoint['seconds'] / 60,
                 'trajectory': trajectory}
                | pool_metrics([r for r in scored if r['readout'] == readout], rule))
    return {label: sorted(rows, key=lambda r: r['examples']) for label, rows in points.items()}


def reference_value(entry, rule):
    """A model that was not fine-tuned: a frozen step-0 evaluation, a zero-shot file, or a literal."""
    if 'value' in entry:
        return {'ood_accuracy': entry['value'], 'ece': entry.get('ece')}
    if 'summary' in entry:
        path = Path(entry['summary'])
        if not path.exists():
            return None
        evaluation = json.loads(path.read_text())['evaluations'][0]
        scored = read_jsonl(evaluation['splits'][rule.get('split', 'test')]['raw_scored']['path'])
        return pool_metrics(scored, rule)
    metrics = json.loads(Path(entry['eval_final']).read_text())['metrics']
    if 'min_length' in rule:
        bins = [(v['n'], v['acc']) for k, v in metrics['by_length'].items() if int(k) >= rule['min_length']]
        return {'ood_accuracy': sum(n * a for n, a in bins) / sum(n for n, _ in bins), 'ece': None}
    return {'ood_accuracy': metrics['acc'], 'ece': metrics['ece']}


def pending_minutes(entry):
    budget = json.loads(Path(entry['training_summary']).read_text())['budget']
    return (budget['seconds'] + budget['initial_seconds']) / 60


def draw_curves(axis_acc, axis_ece, panel, record):
    plotted, pending_evaluations = {}, []
    for entry in panel['evaluations']:
        for label, rows in series(entry, panel['ood'], pending_evaluations).items():
            # Saved checkpoints may have been evaluated in separate jobs.
            item = plotted.setdefault(f"{label} ({entry['backbone']})", {'backbone': entry['backbone'], 'rows': []})
            item['rows'].extend(rows)
    for label, item in plotted.items():
        item['rows'].sort(key=lambda row: row['examples'])
        color, style = STYLES[label.split(' (')[0]]
        mark = MARKERS[item['backbone']]
        face = mark['markerfacecolor'] or color
        for trajectory in dict.fromkeys(r['trajectory'] for r in item['rows']):
            rows = [r for r in item['rows'] if r['trajectory'] == trajectory]
            x = [r['minutes'] for r in rows]
            y = [100 * r['ood_accuracy'] for r in rows]
            axis_acc.plot(x, y, marker=mark['marker'], markersize=3, markerfacecolor=face,
                          color=color, linestyle=style, linewidth=1.1)
            # The large marker is the equal-data checkpoint: the declared exposure, or the end of the run.
            big = next((i for i, r in enumerate(rows) if r['examples'] == panel.get('equal_data_examples')), len(rows) - 1)
            axis_acc.plot(x[big], y[big], marker=mark['marker'], markersize=6, markerfacecolor=face, color=color)
            if axis_ece is not None:
                axis_ece.plot(x, [100 * r['ece'] for r in rows], marker=mark['marker'], markersize=3,
                              markerfacecolor=face, color=color, linestyle=style, linewidth=1.1)
                axis_ece.plot(x[big], 100 * rows[big]['ece'], marker=mark['marker'], markersize=6, markerfacecolor=face, color=color)
    references = []
    for entry in panel.get('references', []):
        value = reference_value(entry, panel['ood'])
        references.append({'label': entry['label'], 'backbone': entry['backbone'], 'value': value})
        if value is None:
            continue
        color, style = REFERENCE_STYLES[entry['label']]
        axis_acc.axhline(100 * value['ood_accuracy'], color=color, linestyle=style, linewidth=0.9)
        if axis_ece is not None and value.get('ece') is not None:
            axis_ece.axhline(100 * value['ece'], color=color, linestyle=style, linewidth=0.9)
    pending = []
    for entry in panel.get('pending', []):
        minutes = pending_minutes(entry)
        color = STYLES[entry['label']][0]
        axis_acc.axvline(minutes, color=color, linestyle=':')
        axis_acc.text(minutes, entry.get('text_y', 60), f"{entry['label']} ({entry['backbone']})\n(evaluation pending)",
                      fontsize=6, ha='center', color=color)
        pending.append({'label': entry['label'], 'backbone': entry['backbone'], 'minutes': minutes})
    for axis in (axis_acc, axis_ece):
        if axis is None:
            continue
        axis.set_xscale('log')
        if 'xlim' in panel:
            axis.set_xlim(*panel['xlim'])
        axis.spines[['top', 'right']].set_visible(False)
    axis_acc.set(title=panel['title'], ylim=(0, 100))
    axis_acc.text(0.02, 0.97, 'accuracy \u2191', transform=axis_acc.transAxes, fontsize=6.5, va='top', color='#555555')
    if axis_ece is not None:
        axis_ece.margins(y=0.18)  # headroom so the direction label clears the curves
        axis_ece.text(0.02, 0.97, 'ECE \u2193', transform=axis_ece.transAxes, fontsize=6.5, va='top', color='#555555')
    record.append({'title': panel['title'], 'series': plotted, 'pending': pending, 'references': references,
                   'pending_evaluations': pending_evaluations})


def draw_by_length(axis_acc, axis_ece, panel, record):
    """Accuracy (and ECE when `axis_ece` is given) by chain length at one equal-data checkpoint, from the frozen scored rows."""
    plotted = {}
    for entry in panel['evaluations']:
        summary = json.loads(Path(entry['summary']).read_text())
        evaluation = next(e for e in summary['evaluations'] if e['checkpoint']['examples'] == panel['examples'])
        scored = read_jsonl(evaluation['splits']['test']['raw_scored']['path'])
        for readout in sorted({r['readout'] for r in scored}):
            label = readout_label(summary['training_config'], readout)
            rows = [r for r in scored if r['readout'] == readout]
            plotted[f"{label} ({entry['backbone']})"] = {'backbone': entry['backbone'], 'by_length': {
                str(k): pool_metrics([r for r in rows if r['length'] == k], {}) for k in panel['lengths']}}
    for label, item in plotted.items():
        color, style = STYLES[label.split(' (')[0]]
        mark = MARKERS[item['backbone']]
        face = mark['markerfacecolor'] or color
        values = [item['by_length'][str(k)] for k in panel['lengths']]
        y = [100 * v['ood_accuracy'] for v in values]
        err = [[100 * (v['ood_accuracy'] - v['low']) for v in values], [100 * (v['high'] - v['ood_accuracy']) for v in values]]
        axis_acc.errorbar(panel['lengths'], y, yerr=err, marker=mark['marker'], markersize=3, markerfacecolor=face,
                          color=color, linestyle=style, linewidth=1.1, elinewidth=0.6, capsize=1.5)
        if axis_ece is not None:
            axis_ece.plot(panel['lengths'], [100 * v['ece'] for v in values], marker=mark['marker'], markersize=3,
                          markerfacecolor=face, color=color, linestyle=style, linewidth=1.1)
    references = []
    for entry in panel.get('references', []):
        path = Path(entry.get('summary', entry.get('eval_final', '')))
        if not path.exists():
            references.append({'label': entry['label'], 'backbone': entry['backbone'], 'value': None})
            continue
        if 'summary' in entry:
            evaluation = json.loads(path.read_text())['evaluations'][0]
            scored = read_jsonl(evaluation['splits']['test']['raw_scored']['path'])
            by_length = {str(k): pool_metrics([r for r in scored if r['length'] == k], {})['ood_accuracy'] for k in panel['lengths']}
        else:
            by_length = {k: v['acc'] for k, v in json.loads(path.read_text())['metrics']['by_length'].items()}
        color, style = REFERENCE_STYLES[entry['label']]
        axis_acc.plot(panel['lengths'], [100 * by_length[str(k)] for k in panel['lengths']], color=color, linestyle=style,
                      linewidth=0.9)
        references.append({'label': entry['label'], 'backbone': entry['backbone'], 'by_length': by_length})
    for axis in (a for a in (axis_acc, axis_ece) if a is not None):
        axis.axvspan(panel['train_lengths'][0] - 0.5, panel['train_lengths'][1] + 0.5, color='#eeeeee', zorder=0)
        axis.set_xticks(panel['lengths'])
        axis.spines[['top', 'right']].set_visible(False)
    axis_acc.set(title=panel['title'], ylim=(0, 100))
    axis_acc.text(panel['train_lengths'][0] - 0.4, 3, 'train', fontsize=6, color='#555555')
    axis_acc.text(panel['train_lengths'][1] + 0.6, 3, 'OOD', fontsize=6, color='#555555')
    record.append({'title': panel['title'], 'series': plotted, 'references': references, 'examples': panel['examples']})


def run(cfg):
    out = Path(cfg['output_dir'])
    if (out / 'summary.json').exists():
        raise ValueError('already rendered; preserve the result and use a new timestamp')
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 7, 'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5})
    panels = cfg['panels']
    rows = 2 if cfg.get('ece_row') else 1
    fig, axes = plt.subplots(rows, len(panels), figsize=cfg.get('figsize', (2.8 * len(panels), 2.1 * rows)),
                             layout='constrained', squeeze=False, sharey='row')
    record = []
    for column, panel in enumerate(panels):
        axis_acc, axis_ece = axes[0][column], (axes[1][column] if rows == 2 else None)
        if panel.get('kind') == 'by_length':
            draw_by_length(axis_acc, axis_ece, panel, record)
            (axis_ece or axis_acc).set_xlabel('Chain length')
        else:
            draw_curves(axis_acc, axis_ece, panel, record)
            (axis_ece or axis_acc).set_xlabel('Training clock time (min)')
    axes[0][0].set_ylabel('Accuracy (%)')
    if rows == 2:
        axes[1][0].set_ylabel('ECE (%)')
        axes[1][0].set_ylim(bottom=0)  # the row shares its y axis; keep only the top headroom
    plotted_labels = {label.split(' (')[0] for p in record for label in p['series']}
    handles = [Line2D([], [], color=c, linestyle=ls, label=name) for name, (c, ls) in STYLES.items()
               if name in plotted_labels]
    backbones = {item['backbone'] for p in record for item in p['series'].values()}
    handles += [Line2D([], [], color='black', linestyle='', markersize=4, marker=m['marker'],
                       markerfacecolor=m['markerfacecolor'] or 'black', label=name) for name, m in MARKERS.items() if name in backbones]
    used = {r['label'] for p in record for r in p.get('references', []) if r.get('value') or r.get('by_length')}
    handles += [Line2D([], [], color=c, linestyle=ls, linewidth=0.9, label=name) for name, (c, ls) in REFERENCE_STYLES.items() if name in used]
    fig.legend(handles=handles, fontsize=6, frameon=False, loc='outside lower center', ncol=cfg.get('legend_columns', len(handles) // 2 + 1))
    name = cfg.get('name', 'main_results')
    fig.savefig(out / f'{name}.pdf')
    fig.savefig(out / f'{name}.png', dpi=170)
    plt.close(fig)
    summary = {'config': cfg, 'panels': record,
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'notes': ['Minutes are recorded initialization plus training at each saved checkpoint.',
                         'Intervals are 95% percentile cluster bootstraps over public groups for one fitted seed.',
                         'Pending entries have a training clock but no finished evaluation.']}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    install(cfg, out)
    print(json.dumps({'output_dir': str(out), 'pending_evaluations': [p['pending_evaluations'] for p in record if 'pending_evaluations' in p]}))
    return summary


def brier_values(points, results):
    """Keep every original x position; NaN breaks lines across unmeasured points."""
    return [results[p['metric_key']]['brier']['mean'] if p['metric_key'] in results
            and results[p['metric_key']].get('status') == 'complete'
            else float('nan') for p in points]


def plotted_accuracy(point):
    """Accuracy drawn for a point. A curve evaluation that scored only a sample of the test pool
    is replaced by the full-pool evaluation of the same checkpoint when the point names one
    (`full_pool_scored`), so the equal-data markers match the results table."""
    old = point.get('original_accuracy')
    if old and 'full_pool_scored' in point:
        return old | pool_metrics(read_jsonl(point['full_pool_scored']), {})
    return old


def aligned_values(points):
    """Use the identical checkpoint clock for both rows; absent accuracy stays absent."""
    x, accuracy = [], []
    for point in points:
        old = plotted_accuracy(point)
        seconds = point['checkpoint'].get('seconds')
        x.append(old['minutes'] if old else seconds / 60 if seconds is not None else float('nan'))
        accuracy.append(100 * old['ood_accuracy'] if old else float('nan'))
    return x, accuracy


def run_brier(expansion, config_path):
    """Replace Figure 4's metric row, copying its frozen accuracy curves exactly."""
    cfg = json.loads(Path(expansion['matrix_config']).read_text())
    result = json.loads((Path(cfg['output_dir']) / 'results.json').read_text())
    scores = {r['key']: r for r in result['rows'] + result['curve_rows'] if r['status'] == 'complete'
              and r['samples_per_question'] in (None, cfg['samples_per_question'])}
    original = json.loads(Path(expansion['original_figure_summary']).read_text())
    out = Path(expansion['output_dir']) / 'figure'
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 7, 'axes.titlesize': 8, 'axes.labelsize': 7,
                         'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5})
    fig, axes = plt.subplots(2, len(original['panels']), figsize=(6.4, 4.2),
                            squeeze=False, sharey='row')
    fig.subplots_adjust(left=.10, right=.99, top=.93, bottom=.17, wspace=.15, hspace=.28)
    records, labels, backbones = [], set(), set()
    for column, panel in enumerate(original['panels']):
        accuracy, brier = axes[:, column]
        panel_points = [p for p in expansion['figure_points'] if p['panel'] == panel['title']]
        for label in dict.fromkeys(p['series'] for p in panel_points):
            points = [p for p in expansion['figure_points'] if p['panel'] == panel['title'] and p['series'] == label]
            points.sort(key=lambda p: p['checkpoint']['examples'])
            if label in panel['series']:
                preserved = [p['original_accuracy'] for p in points if not p.get('added_after_original_figure')]
                assert preserved == panel['series'][label]['rows'], 'accuracy curve changed'
            name = label.split(' (')[0]; labels.add(name)
            color, style = STYLES[name]; family = label.split(' (')[1].removesuffix(')'); backbones.add(family)
            marker = MARKERS[family]; face = marker['markerfacecolor'] or color
            def trajectory(p):
                return p['original_accuracy']['trajectory'] if p.get('original_accuracy') else p['trajectory']
            for run in dict.fromkeys(trajectory(p) for p in points):
                selected = [p for p in points if trajectory(p) == run]
                x, y_acc = aligned_values(selected)
                y_brier = brier_values(selected, scores)
                for axis, y in ((accuracy, y_acc), (brier, y_brier)):
                    axis.plot(x, y, marker=marker['marker'], markersize=3, markerfacecolor=face,
                              color=color, linestyle=style, linewidth=1.1)
                original_panel_cfg = original['config']['panels'][column]
                big = next((i for i, p in enumerate(selected) if p['checkpoint']['examples'] ==
                            original_panel_cfg.get('equal_data_examples')), len(selected) - 1)
                accuracy.plot(x[big], y_acc[big], marker=marker['marker'], markersize=6,
                              markerfacecolor=face, color=color)
                if np.isfinite(y_brier[big]):
                    brier.plot(x[big], y_brier[big], marker=marker['marker'], markersize=6,
                               markerfacecolor=face, color=color)
            records.append({'panel': panel['title'], 'series': label,
                            'accuracy': [plotted_accuracy(p) for p in points],
                            'brier_points': [{'id': p['id'], 'metric_key': p['metric_key'],
                              'brier': scores.get(p['metric_key'], {}).get('brier')} for p in points]})
        for axis in (accuracy, brier):
            axis.set_xscale('log'); axis.spines[['top', 'right']].set_visible(False)
        accuracy.set(title=panel['title'], ylim=(0, 100))
        accuracy.text(.02, .98, 'Accuracy \u2191', transform=accuracy.transAxes, fontsize=6.5, va='top', color='#555555')
        brier.set(ylim=(0, 2), xlabel='Training clock time (min)')
        brier.text(.02, .98, 'Brier score \u2193', transform=brier.transAxes, fontsize=6.5, va='top', color='#555555')
    axes[0, 0].set_ylabel('Accuracy (%)')
    axes[1, 0].set_ylabel('Multiclass Brier')
    handles = [Line2D([], [], color=c, linestyle=s, label=name) for name, (c, s) in STYLES.items() if name in labels]
    handles += [Line2D([], [], color='black', linestyle='', markersize=4, marker=m['marker'],
                markerfacecolor=m['markerfacecolor'] or 'black', label=name)
                for name, m in MARKERS.items() if name in backbones]
    fig.legend(handles=handles, fontsize=7.5, frameon=False, loc='lower center', ncol=len(handles))
    fig.savefig(out / 'main_results.pdf', metadata={'CreationDate': None})
    fig.savefig(out / 'main_results.png', dpi=170)
    plt.close(fig)
    (out / 'summary.json').write_text(json.dumps({'config': cfg, 'expansion_config': str(config_path),
        'accuracy_preserved': True, 'series': records, 'n_questions_brier': cfg['n_questions'],
        'samples_per_question': cfg['samples_per_question']}, indent=2) + '\n')
    install({'config_path': str(config_path), 'source_config': expansion['source_figure_config']['path'],
             'install': {'main_results.pdf': 'runs/paper/figures/main_results.pdf'}}, out)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if 'figure_points' in config:
        run_brier(config, args.config.resolve())
    else:
        run(config | {'config_path': str(args.config.resolve())})

"""Domains figure: where SPACE wins and where it loses, one panel per dataset.

Each panel shows test accuracy for the frozen backbone writing the tool call zero-shot,
argument SFT, text GRPO, and the two SPACE readouts, all on the dataset's declared test
pool. A panel holds one group of arms per backbone, drawn side by side: filled bars for
the first group and hollow bars for the second. An arm with `plot: false` contributes its macro but draws no bar (zero-shot chain
of thought is cited in the text only). Arms backed by frozen scored predictions carry a 95%
cluster-bootstrap interval over public groups (one fitted seed); arms taken from published
summaries carry none; arms whose evaluation has not finished are drawn as "pending".
Panels are ordered by how much of the program's structure the input states explicitly.
Also writes LaTeX macros for every plotted number.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
from matplotlib.patches import Patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.results.figure_install import install
from embedded_programs.evaluation.paper_study.data import read_jsonl
from embedded_programs.evaluation.stats import cluster_bootstrap_ci

COLORS = {'zero-shot tool call': '#d0a26a', 'argument SFT': '#4650a8', 'text GRPO': '#b65c18',
          'SPACE Soft': '#197449', 'SPACE Commit': '#8fc9a6'}
HOLLOW = 'Gemma-4-E4B-it'  # same convention as the main results figure: Qwen filled, Gemma hollow


def macro_value(path, name):
    text = Path(path).read_text()
    match = re.search(r'\\(?:re)?newcommand\{\\' + name + r'\}\{(.*?)\}\n', text)
    if not match:
        raise KeyError(name)
    value = re.sub(r'\\textbf\{(.*?)\}', r'\1', match.group(1))
    return None if 'TODO' in value else float(value)


def from_scored(rows, group_key='group'):
    correct = [float(r['correct']) for r in rows]
    ci = cluster_bootstrap_ci(correct, [0.0] * len(rows), [r.get(group_key, r['id']) for r in rows], n_boot=2000)
    return {'acc': ci['mean'], 'low': ci['low'], 'high': ci['high'], 'n': ci['n']}


def arm_value(arm):
    """Accuracy (and interval where frozen scored rows exist) for one bar."""
    kind = arm['kind']
    if kind == 'absent':
        return None
    if kind == 'summary':
        path = Path(arm['path'])
        if not path.exists():
            return None
        summary = json.loads(path.read_text())
        if summary.get('status') != 'complete':
            return None
        evaluations = summary['evaluations']
        evaluation = (next(e for e in evaluations if e['checkpoint']['examples'] == arm['examples'])
                      if 'examples' in arm else evaluations[-1])
        from embedded_programs.evaluation.remote_artifacts import RemoteArtifacts
        bundle = RemoteArtifacts(path) if (path.parent.parent / 'verification.json').exists() else None
        descriptor = evaluation['splits'][arm.get('split', 'test')]['raw_scored']
        rows = read_jsonl(bundle.resolve(descriptor['path']) if bundle else descriptor['path'])
        rows = [r for r in rows if r['readout'] == arm['readout'] and r.get('length', 10**9) >= arm.get('min_length', 0)]
        return from_scored(rows)
    if kind == 'eval_final':
        record = json.loads(Path(arm['path']).read_text())
        if 'min_length' in arm:   # CLUTRR: pool the by-length bins at or above the threshold
            bins = [(v['n'], v['acc']) for k, v in record['metrics']['by_length'].items() if int(k) >= arm['min_length']]
            return {'acc': sum(n * a for n, a in bins) / sum(n for n, _ in bins)}
        rows = record.get('rows') or []
        if rows and 'correct' in rows[0]:
            return from_scored(rows)
        return {'acc': record['metrics']['acc']}
    if kind == 'macro':
        value = macro_value(arm['path'], arm['name'])
        return None if value is None else {'acc': value}
    if kind == 'json':
        value = json.loads(Path(arm['path']).read_text())
        for key in arm['keys']:
            value = value[key]
        return {'acc': float(value)}
    raise ValueError(kind)


DIGITS = {str(i): w for i, w in enumerate(('Zero', 'One', 'Two', 'Three', 'Four', 'Five', 'Six', 'Seven', 'Eight', 'Nine'))}


def kind_absent(arm):
    return arm['kind'] == 'absent'


def slug(text):
    """LaTeX macro names admit letters only, so digits are spelled out."""
    words = re.sub(r'[^A-Za-z0-9 ]', ' ', text).split()
    return ''.join(''.join(DIGITS.get(c, c) for c in part.capitalize()) for part in words)


def run(cfg):
    out = Path(cfg['output_dir'])
    if (out / 'summary.json').exists():
        raise ValueError('already rendered; preserve the result and use a new timestamp')
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({'font.size': 7, 'axes.titlesize': 8})
    panels = cfg['panels']
    columns = cfg.get('columns', 3)
    rows = -(-len(panels) // columns)
    height = cfg.get('row_height', 1.9)   # shorter rows: the float was leaving white space around its caption
    fig = plt.figure(figsize=(2.4 * columns, height * rows), layout='constrained')
    fig.get_layout_engine().set(h_pad=0.04, w_pad=0.02, hspace=0.02, wspace=0.03)
    # Each row is a subfigure framed and titled with its row label, so the label spans every panel
    # in the row. A short last row gives its empty cells to the legend, outside the frame.
    row_labels = cfg.get('row_labels', [])
    axes, legend_host = [], None
    for row, subfig in enumerate(fig.subfigures(rows, 1, hspace=0.04, squeeze=False)[:, 0]):
        n = min(columns, len(panels) - row * columns)
        frame = subfig
        if n < columns:
            frame, legend_host = subfig.subfigures(1, 2, width_ratios=[n, columns - n], wspace=0.02)
        axes += list(frame.subplots(1, n, squeeze=False)[0])
        if row < len(row_labels):
            label = row_labels[row]
            frame.set_facecolor(to_rgba(label['color'], 0.05))
            frame.patch.set(edgecolor=label['color'], linewidth=0.9)
            frame.suptitle(label['text'], x=0.01, ha='left', fontsize=7.5, fontweight='bold', color=label['color'])
    record, macros, extra_colors = [], [], {}
    for index, panel in enumerate(panels):
        axis = axes[index]
        axis.set_facecolor('none')
        values = []
        groups = panel['groups']
        width = 0.8 / len(groups)
        for slot, group in enumerate(groups):
            hollow = group['backbone'] == HOLLOW
            for arm in [a for a in group['arms'] if not a.get('plot', True)]:
                value = arm_value(arm)
                if value is not None:
                    macros.append((f"domain{slug(group['key'])}{slug(arm['label'])}Acc", f"{value['acc']:.3f}"))
            drawn = [a for a in group['arms'] if a.get('plot', True)]
            for position, arm in enumerate(drawn):
                x = position + (slot - (len(groups) - 1) / 2) * width
                value = arm_value(arm)
                values.append({'backbone': group['backbone'], 'label': arm['label'], 'value': value, 'note': arm.get('note')})
                color = arm.get('color') or COLORS[arm['label'].split(' (')[0]]
                if arm.get('color'):
                    extra_colors.setdefault(arm.get('legend', arm['label']), color)
                if value is None:
                    axis.text(x, 2, 'not run' if kind_absent(arm) else 'pending', rotation=90, ha='center', va='bottom', fontsize=5, color=color)
                    continue
                axis.bar(x, 100 * value['acc'], color='white' if hollow else color, width=0.9 * width,
                         hatch='////' if arm.get('hatch') else None, edgecolor=color if hollow else ('white' if arm.get('hatch') else color), linewidth=0.7)
                if 'low' in value:
                    axis.errorbar(x, 100 * value['acc'], yerr=[[100 * (value['acc'] - value['low'])], [100 * (value['high'] - value['acc'])]],
                                  color='black', elinewidth=0.6, capsize=1.2)
                axis.text(x, 100 * value.get('high', value['acc']) + 1.5, f"{100 * value['acc']:.1f}",
                          ha='center', va='bottom', fontsize=5, rotation=90 if len(groups) > 1 else 0)
                macros.append((f"domain{slug(group['key'])}{slug(arm['label'])}Acc", f"{value['acc']:.3f}"))
        axis.set_xticks(range(len(drawn)))
        axis.set_xlim(-0.6, len(drawn) - 0.4)
        axis.set_xticklabels([a.get('short', a['label']) for a in drawn], rotation=35, ha='right', fontsize=6)
        axis.set_ylim(0, 118)
        axis.set_yticks(range(0, 101, 20))
        axis.set_title(panel['title'], fontsize=7.5)
        axis.spines[['top', 'right']].set_visible(False)
        if index % columns == 0:
            axis.set_ylabel('Accuracy (%)')
        record.append({'key': panel['key'], 'title': panel['title'], 'arms': values})
    handles = [Patch(color=c, label=name) for name, c in (COLORS | extra_colors).items()]
    backbones = list(dict.fromkeys(g['backbone'] for p in panels for g in p['groups']))
    handles += [Patch(facecolor='white' if b == HOLLOW else '#444444', edgecolor='#444444', label=b) for b in backbones]
    if legend_host is not None:   # the legend fills the empty cells of the last row
        legend_host.legend(handles=handles, fontsize=7, frameon=False, loc='center')
    else:
        fig.legend(handles=handles, fontsize=6, frameon=False, loc='outside lower center', ncol=7)
    fig.savefig(out / 'domains.pdf', bbox_inches='tight', pad_inches=0.03)
    fig.savefig(out / 'domains.png', dpi=170, bbox_inches='tight', pad_inches=0.03)
    plt.close(fig)
    tex = ['% Generated by scripts/results/domain_figure.py; numbers plotted in the domains figure.']
    tex += [f'\\newcommand{{\\{name}}}{{{value}}}' for name, value in macros]
    (out / 'domain_results.tex').write_text('\n'.join(tex) + '\n')
    summary = {'config': cfg, 'panels': record, 'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    install(cfg, out)
    print(json.dumps({'output_dir': str(out), 'pending': [(p['key'], a['backbone'], a['label']) for p in record for a in p['arms'] if a['value'] is None]}))
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())})

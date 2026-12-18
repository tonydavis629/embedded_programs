"""Table and figure macros for the native tool-call rerun of one machine.

Reads the finished SFT, GRPO and zero-shot evaluations named by the rerun plan, keeps the published
SPACE values, and writes paper/native_results_<machine>.tex. The file redefines only the macros of
that machine's cohorts, so machines never edit the same file. Unfinished evaluations are skipped.

    uv run python scripts/results/native_results.py configs/<dataset>/<stamp>_native_rerun_plan.json [more plans] --machine NAME
"""
import argparse
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from embedded_programs.evaluation.paper_study.data import read_jsonl
from embedded_programs.evaluation.paper_study.engine import summarize
from embedded_programs.evaluation.paper_study.data import run_stem

HERE = Path(__file__).resolve().parent
LABELS = {'SFT': ('Sft', 'ArgumentSft'), 'GRPO': ('Grpo', 'TextGrpo')}


def task_name(task):
    return 'Gsm' if task == 'gsm8k' else task.title()


def subsets(task):
    """Table subset name -> (test split, row filter)."""
    if task == 'clutrr':
        return {'ID': ('test', lambda r: r['length'] < 5), 'OOD': ('test', lambda r: r['length'] >= 5)}
    if task == 'superclevr':
        return {'ID': ('test_small', None), 'OOD': ('test_big', None)}
    # No distribution shift: the ID column reports the held-out development pool, which also
    # fits the calibrators, so it is an in-distribution reading rather than a clean held-out one.
    return {'ID': ('development', None), '': ('test', None)}


def scored_rows(summary, split, confidence, examples=None):
    """Frozen per-example rows of one evaluation on one split, or None when the split was not evaluated.

    Two summary shapes exist: checkpoint evaluations keep `evaluations[].splits`, chosen by training
    `examples` when several checkpoints were scored, and the CUB cached-head evaluations keep one
    `test` split at the top level. Bundles published by another machine resolve through their receipt.
    """
    record = json.loads(Path(summary).read_text())
    from embedded_programs.evaluation.remote_artifacts import RemoteArtifacts
    bundle = RemoteArtifacts(summary) if (Path(summary).parent.parent / 'verification.json').exists() else None
    if 'evaluations' not in record:
        if split != 'test':
            return None
        descriptor = record['test']['scored'] if confidence == 'Raw' else record['calibrated_test']
    else:
        entries = record['evaluations']
        entry = next(e for e in entries if e['checkpoint']['examples'] == examples) if examples else entries[0]
        if split == 'development':
            descriptor = entry.get('development_scored') if confidence == 'Raw' else None
        else:
            result = entry['splits'].get(split)
            descriptor = result and result['raw_scored' if confidence == 'Raw' else 'calibrated_scored']
        if descriptor is None:
            return None
    return read_jsonl(bundle.resolve(descriptor['path']) if bundle else descriptor['path'])


def metrics(summary, split, keep, confidence):
    """Metrics of one evaluated checkpoint on one subset, or None when the split was not evaluated."""
    rows = scored_rows(summary, split, confidence)
    if rows is None:
        return None
    return summarize([r for r in rows if keep is None or keep(r)])['text']


def published(name, sources=('one_pass_results.tex', 'equal_data_results.tex')):
    """A SPACE value already in the generated tex, without its bold mark."""
    for source in sources:
        match = re.search(r'\\newcommand\{\\' + name + r'\}\{(?:\\textbf\{)?([0-9.]+)', (HERE / source).read_text())
        if match:
            return float(match[1])


def reported_by(item, machine):
    """A machine reports the jobs it ran and the jobs handed to it (`paper_machines`)."""
    return machine in [item['machine'], *item.get('paper_machines', [])]


def render(plan, machine):
    lines, root = [], plan['runs_root']
    # An evaluation_summaries entry declares that a result exists somewhere, usually a bundle
    # another machine still has to return. This file is regenerated whole, so a declared export
    # that has not arrived would silently drop its cell back to TODO, taking any hand-placed
    # value with it. Say so on stderr instead of skipping quietly.
    for stem, path in sorted(plan.get('evaluation_summaries', {}).items()):
        if not Path(path).exists():
            print(f'warning: declared evaluation has not arrived, its cells will be absent: '
                  f'{stem} -> {path}', file=sys.stderr)
    def summary_path(stem):
        return Path(plan.get('evaluation_summaries', {}).get(stem, f'{root}/{stem}/summary.json'))
    define = lambda name, value: lines.append(rf'\providecommand{{\{name}}}{{}}\renewcommand{{\{name}}}{{{value}}}')
    for cohort in [c for c in plan['cohorts'] if reported_by(c, machine)]:
        task, family = task_name(cohort['task']), cohort['backbone'].title()
        test = list(subsets(cohort['task']).items())[-1]
        for method, (label, domain) in LABELS.items():
            stem = run_stem(plan, cohort, method)
            data = summary_path(f"{stem}_data{cohort['presentations']}_evaluation")
            clock = summary_path(f'{stem}_clock_evaluation')
            if clock.exists():
                define(f'approx{task}{family}{label}Acc', f"{metrics(clock, *test[1], 'Raw')['acc']:.3f}")
            if not data.exists():
                continue
            define(f'domain{task}{family}{domain}Acc', f"{metrics(data, *test[1], 'Raw')['acc']:.3f}")
            for subset, (split, keep) in subsets(cohort['task']).items():
                for confidence in ('Raw', 'Calibrated'):
                    found = metrics(data, split, keep, confidence)
                    for metric in ('acc', 'ece', 'brier') if found else ():
                        if cohort['task'] == 'clutrr':
                            define(f'equal{task}{family}{label}{subset}{confidence}{metric.title()}', f'{found[metric]:.3f}')
                        elif confidence == 'Raw' and metric != 'brier':
                            cohort.setdefault('values', {})[(label, subset, metric)] = found[metric]
        # Where a SPACE arm's iso-clock mark is its own recorded training clock, its iso-clock
        # checkpoint is the final one-pass checkpoint and carries the same accuracy.
        for label in ('Soft', 'Commit'):
            name = f'approx{task}{family}{label}Acc'
            space = published(f'onePass{task}{family}{label}{test[0]}Acc')
            # Only for arms the compute planner never declares. A declared cell, even one
            # still TODO, has its own mark (SATBench uses the program-supervised clock), so
            # the one-pass value would be the wrong checkpoint there.
            if space is not None and rf'\newcommand{{\{name}}}' not in (HERE / 'approx_compute_results.tex').read_text():
                define(name, f'{space:.3f}')
        # One-pass macros carry the bold mark of the best method, so SPACE is rewritten with them.
        values = cohort.get('values', {})
        for subset, metric in sorted({k[1:] for k in values}):
            name = lambda label: f'onePass{task}{family}{label}{subset}{metric.title()}'
            column = {label: values.get((label, subset, metric), published(name(label)) if label in ('Soft', 'Commit') else None)
                      for label in ('Sft', 'Grpo', 'Soft', 'Commit')}
            found = [v for v in column.values() if v is not None]
            # One value in a column is not a winner over anything, so it carries no mark.
            best = (max if metric == 'acc' else min)(found) if len(found) > 1 else None
            for label, value in column.items():
                if value is not None:
                    define(name(label), rf'\textbf{{{value:.3f}}}' if value == best else f'{value:.3f}')
    for item in [z for z in plan['zero_shot'] if reported_by(z, machine)]:
        split, keep = list(subsets(item['task']).values())[-1]
        for mode, suffix in (('call', 'ZeroShotToolCall'), ('think', 'ZeroShotToolCallThink')):
            summary = summary_path(f"{run_stem(plan, item, 'tool')}_{mode}")
            if mode in item['modes'] and summary.exists():
                define(f"domain{task_name(item['task'])}{item['backbone'].title()}{suffix}Acc",
                       f"{metrics(summary, split, keep, 'Raw')['acc']:.3f}")
    return '\n'.join(lines) + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plans', type=Path, nargs='+')
    parser.add_argument('--machine', required=True)
    args = parser.parse_args()
    output = HERE / f'native_results_{args.machine.lower()}.tex'
    output.write_text('% Native tool-call rerun; generated by make_native_results.py. Do not edit.\n'
                      + ''.join(render(json.loads(plan.read_text()), args.machine) for plan in args.plans))
    print(output, sum(1 for _ in output.open()) - 1, 'macros')

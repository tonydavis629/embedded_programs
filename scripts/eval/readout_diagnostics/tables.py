"""Macros for the readout and argument-label diagnostics (scripts/eval/readout_diagnostics/diagnostics.py).

Every number becomes one macro `\\rd<Task><Backbone><Split><Readout><Metric>`: Task is Clutrr,
Cub or Superclevr; Split is ID or OOD (CUB has one test split and no split tag); Readout is
Soft, Commit, LegalMap, Vote<N>, WeightedVote<N> (CLUTRR: each draw votes with its legal-bracketing
counts) or SampledMap<N> with N spelled out (One, Eight, ThirtyTwo, OneTwentyEight). A difference against Soft is `...Diff` with `...DiffLow`, `...DiffHigh` and
the formatted interval `...DiffCi`. CLUTRR also has `ReplayChanged` and `ReplayN`: answers of the
re-exported beliefs that differ from the archived Table 1 predictions, out of all compared rows. A readout still waiting for its export is `\\rdPending`.
"""
from pathlib import Path

NUMBER = {1: 'One', 8: 'Eight', 32: 'ThirtyTwo', 128: 'OneTwentyEight'}
TASK = {'clutrr': 'Clutrr', 'cub': 'Cub', 'superclevr': 'Superclevr'}


def readout_name(key):
    for prefix, label in (('sampled_map', 'SampledMap'), ('vote', 'Vote'), ('weighted', 'WeightedVote')):
        if key.startswith(prefix):
            return label + NUMBER[int(key.removeprefix(prefix))]
    return {'soft': 'Soft', 'commit': 'Commit', 'legal_map': 'LegalMap'}[key]


def signed(value):
    return r'\ensuremath{0.000}' if abs(value) < 5e-4 else rf'\ensuremath{{{value:+.3f}}}'


def macros(summary):
    lines = [r'\providecommand{\rdPending}{\textsc{todo}}']

    def define(name, value):
        lines.append(rf'\providecommand{{\{name}}}{{}}\renewcommand{{\{name}}}{{{value}}}')

    def interval(stem, result):
        define(stem, signed(result['mean']))
        define(stem + 'Low', signed(result['low']))
        define(stem + 'High', signed(result['high']))
        define(stem + 'Ci', f"[{signed(result['low'])}, {signed(result['high'])}]")

    for name, source in sorted(summary['sources'].items()):
        family = source['backbone'].capitalize()
        if 'replay' in source:  # archived Table 1 predictions against the re-exported beliefs
            define('rd' + TASK[source['task']] + family + 'ReplayChanged', f"{source['replay']['changed_answers']:,}")
            define('rd' + TASK[source['task']] + family + 'ReplayN', f"{source['replay']['n']:,}")
        for split, block in source['splits'].items():
            stem = r'rd' + TASK[source['task']] + family + ('' if split == 'Test' else split)
            for key, value in block.get('readouts', {}).items():
                readout = stem + readout_name(key)
                define(readout + 'Acc', f"{value['acc']:.3f}")
                if 'minus_soft' in value:
                    interval(readout + 'Diff', value['minus_soft'])
                if 'brier' in value:
                    define(readout + 'Brier', f"{value['brier']:.3f}")
                if 'brier_minus_soft' in value:
                    interval(readout + 'BrierDiff', value['brier_minus_soft'])
            if 'commit_no_legal_share_of_errors' in block:
                define(stem + 'CommitNoLegalShare', f"{block['commit_no_legal_share_of_errors']:.3f}")
                define(stem + 'CommitNoLegalErrors', block['commit_errors_without_legal_composition'])
                define(stem + 'CommitErrors', block['commit_errors'])
                define(stem + 'LegalDrawShare', f"{block['legal_draw_share']:.3f}")
            if 'edge' in block:
                define(stem + 'EdgeAcc', f"{block['edge']['acc']:.3f}")
                define(stem + 'EdgeNll', f"{block['edge']['nll']:.3f}")
                define(stem + 'SftEdgeAcc', f"{block['edge']['sft_acc']:.3f}")
            if 'attributes' in block:
                for method, scores in block['attributes'].items():
                    prefix = stem + {'soft': 'Soft', 'sft': 'Sft', 'majority': 'Majority'}[method]
                    define(prefix + 'AttrAcc', f"{scores['acc']:.3f}")
                    define(prefix + 'AttrBrier', f"{scores['brier']:.3f}")
                    if 'unknown_share_on_labelled' in scores:
                        define(prefix + 'AttrUnknown', f"{scores['unknown_share_on_labelled']:.3f}")
            if 'commit_failure' in block:
                failure = block['commit_failure']
                define(stem + 'CommitFailRate', f"{failure['commit_no_answer']:.3f}")
                for key, label in (('unique', 'Unique'), ('part_of', 'PartOf')):
                    if key in failure:
                        define(stem + f'Commit{label}FailRate', f"{failure[key]:.3f}")
            if 'entropy_auroc' in block:
                a = block['entropy_auroc']
                define(stem + 'EntropyAuroc', f"{a['auroc']:.3f}")
                define(stem + 'EntropyAurocCi', f"[{a['low']:.3f}, {a['high']:.3f}]")
    # A split still waiting for its export gets every name its sibling backbone defines, as \rdPending.
    defined = {line.split('}')[0].removeprefix('\\providecommand{\\') for line in lines[1:]}
    for name, source in sorted(summary['sources'].items()):
        family = source['backbone'].capitalize()
        for split, block in source['splits'].items():
            if not block.get('pending'):
                continue
            stem = 'rd' + TASK[source['task']] + family + split
            for other in ('Qwen', 'Gemma'):
                sibling = 'rd' + TASK[source['task']] + other + split
                for macro in sorted(m for m in defined if m.startswith(sibling) and other != family):
                    if stem + macro[len(sibling):] not in defined:
                        define(stem + macro[len(sibling):], r'\rdPending')
    return '\n'.join(lines) + '\n'


def write_outputs(summary, cfg):
    Path(cfg['macros']).write_text('% Generated by scripts/eval/readout_diagnostics/diagnostics.py from '
                                   + cfg['config_name'] + '\n' + macros(summary))

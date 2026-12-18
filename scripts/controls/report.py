"""Assemble the completed R1–R6/R9 controls from hash-pinned result artifacts."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl
from scripts.controls.common import atomic_json, paired_accuracy


def interval(ci):
    return f"{100*ci['mean']:+.2f} [{100*ci['low']:+.2f}, {100*ci['high']:+.2f}]"


def table(headers, rows):
    return '\n'.join(['| ' + ' | '.join(headers) + ' |',
                      '| ' + ' | '.join(['---'] * len(headers)) + ' |',
                      *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]])


def run(cfg):
    data = {}
    for item, entries in cfg['sources'].items():
        data[item] = []
        for entry in entries:
            assert file_digest(entry['path']) == entry['sha256']
            data[item].append(json.loads(Path(entry['path']).read_text()))
    text = ['# Controls: R1–R6 and R9',
            f"Config: `{cfg['config_path']}`. All source paths and SHA-256 digests are in this config.",
            'Accuracy is in percent; differences are percentage points with pointwise paired 95% percentile bootstrap intervals. '
            'The 10,000 resamples preserve public image/scene groups and pair by question ID. '
            'Intervals condition on these trained seeds and checkpoint choices; they do not estimate training-seed uncertainty. '
            'Every SPACE control uses answer supervision only. No paper files are changed.']
    for item in ['R1', 'R2']:
        rows = []
        for s in data[item]:
            c = s['config']
            if item == 'R2':
                reference = json.loads(Path(c['space_reference']).read_text())['test']['scored']
                assert file_digest(reference['path']) == reference['sha256']
                assert file_digest(s['test']['scored']['path']) == s['test']['scored']['sha256']
                ref_rows = read_jsonl(reference['path'])
                control_rows = read_jsonl(s['test']['scored']['path'])
                s['same_readout_comparisons'] = {mode: paired_accuracy(
                    [r for r in control_rows if r['readout'] == mode],
                    [r for r in ref_rows if r['readout'] == mode], cfg) for mode in ['soft', 'commit']}
                for comparison in s['same_readout_comparisons'].values():
                    comparison['delta_vs_same_readout'] = comparison.pop('delta_vs_space_soft')
            for mode, r in s['comparisons'].items():
                if item == 'R2':
                    r = s['same_readout_comparisons'][mode]
                ci = r['delta_vs_same_readout' if item == 'R2' else 'delta_vs_space_soft']
                rows.append([c['backbone'], c['variant'], 'direct' if item == 'R1' else mode, f"{100*r['accuracy']:.2f}",
                             f"{100*r['reference_accuracy']:.2f}", interval(ci)])
        reference_label = 'SPACE Soft' if item == 'R1' else 'Original SPACE (same readout)'
        text += [f'## {item}: CUB', table(['Backbone', 'Control', 'Readout', 'Accuracy', reference_label,
                                          'Control − original SPACE [95% CI]'], rows)]
    text += ['R1 uses the same frozen feature cache, read layer, fresh trainable 28-query SPACE attention pooling, '
             'split, and 40-epoch/215,800-presentation budget. “Linear” and “MLP” describe the species classifier '
             'after that pooling, not a globally linear classifier on fixed pooled features. The final epoch is fixed; '
             'development accuracy does not select the checkpoint. Classifier optimizer settings are inherited from '
             'SPACE rather than tuned per classifier. All 5,794 test images are paired. The initial R1 runs are '
             'superseded because log(softmax) with a floor clipped rare-class gradients; the reported replacements use '
             'stable log-softmax. The initial Qwen MLP and row-shuffle both got 4,847 images correct by coincidence: '
             'they had distinct checkpoints and output files, differed on 803 predictions, and had 277 wins each '
             'among 554 discordant correctness outcomes. The independence audit preserves that evidence.',
             'R2 uses the same recipe with either a permutation of the 200 class-table rows or a random 0/100 table '
             'preserving each original row’s nonzero count across 312 attributes. This is an answer-trained latent '
             'attribute interface, without attribute-label supervision. These controls alone do not establish that '
             'the learned attributes have their intended semantics.']
    rows, seen = [], set()
    for s in data['R3']:
        for r in s['results']:
            assert r['key'] not in seen
            seen.add(r['key'])
            for mode, m in r['readouts'].items():
                rows.append([r['task'], r['backbone'], r['method'], m['n'], mode,
                             f"{100*m['accuracy']:.2f}", f"{100*m['reference_accuracy']:.2f}",
                             interval(m['delta_vs_space_soft'])])
    text += ['## R3: vote@8 and legal vote@8',
             table(['Task', 'Backbone', 'Method', 'n', 'Readout', 'Accuracy', 'SPACE Soft',
                    'Vote − SPACE Soft [95% CI]'], rows),
             'Each vote uses the first eight frozen draws. Failure is a vote; ties use the earliest draw. '
             'The legality filter inspects predicted arguments and public rules only. CLUTRR requires at least '
             'one legal binary derivation; Super-CLEVR requires membership in the public skeleton inventory. '
             'No legal draws means failure. These are OOD subsets (CLUTRR lengths 5–10, Super-CLEVR test_big), '
             'not full-test eight-sample evaluations. All eight task/backbone/method cells have n=128; the six '
             'existing n=512 cells are also reported. Qwen CLUTRR SFT and Gemma Super-CLEVR GRPO have no existing '
             'n=512 sample set in this analysis. The second source resolves the initially missing Gemma GRPO n=128 cell.']
    r4 = data['R4'][0]
    rows = []
    for backbone, methods in r4['comparisons'].items():
        for method, splits in methods.items():
            evidence = r4['evidence'][backbone][method]
            r = splits['OOD']
            rows.append([backbone, method, evidence['checkpoint']['examples'],
                         f"{100*evidence['development_accuracy']:.2f}", f"{100*splits['ID']['accuracy']:.2f}",
                         f"{100*r['accuracy']:.2f}", interval(r['delta_vs_space_soft'])])
    text += ['## R4: symmetric ID-validation selection',
             r4['scope'], table(['Backbone', 'Method', 'Selected presentations', 'ID-dev', 'ID test', 'OOD test',
                                   'OOD − selected SPACE [95% CI]'], rows),
             'The individual selection summaries also contain paired changes relative to each method’s fixed final '
             'checkpoint, full saved-checkpoint inventories, the frozen development choice, and the scored test artifacts. '
             'The ID and OOD test sets contain 222 and 826 questions respectively.']
    rows = []
    for s in data['R5']:
        for split, r in s['splits'].items():
            rows.append([s['config']['entry']['family'], split, f"{r['perplexity']:.2f}",
                         f"[{r['ci95'][0]:.2f}, {r['ci95'][1]:.2f}]", r['scored_tokens']])
    text += ['## R5: base-model WikiText perplexity',
             table(['Backbone', 'Split', 'Perplexity', '95% paragraph-bootstrap CI', 'Scored tokens'], rows),
             'The existing protocol selects the first 128 qualifying paragraphs per split, starts fresh paragraph '
             'contexts, caps length at 512, and computes token-weighted perplexity. These are base-model PPL intervals. '
             'A paired difference against the older adapter PPL cannot be recovered from its aggregate-only output; '
             'the new per-paragraph NLLs are saved.']
    rows = []
    for r in data['R6'][0]['results']:
        for length in ['2', '3']:
            s = r['by_length'][length]
            rows.append([r['family'], length, s['n'], f"{100*s['accuracy']:.2f}",
                         s['sibling_target_count'], len(r['replay_disagreement_ids']),
                         interval(s['soft_minus_commit_ci'])])
    text += ['## R6: sampled-adapter collapse',
             table(['Backbone', 'Length', 'n', 'Accuracy', 'Sibling targets', 'All-test replay disagreements',
                    'Soft − Commit [95% CI]'], rows),
             'Both sampled adapters predict only brother/sister. There are no sibling targets at length 2 '
             '(0/38), versus 31/107 at length 3. Replaying saved beliefs reproduces all 1,048 predictions for each '
             'backbone; this is collapse with a changing target mix, not a scoring bug. Keep the existing table entries. '
             'The Qwen table averages two seeds; the saved-belief replay diagnoses the available seed-0 dump.']
    rows = []
    for split, modes in (data['R9'][0]['comparisons'] if data.get('R9') else {}).items():
        for mode, r in modes.items():
            rows.append([split, mode, r['n'], f"{100*r['accuracy']:.2f}",
                         f"{100*r['reference_accuracy']:.2f}", interval(r['delta_vs_space_soft'])])
    text += (['## R9: reduced-budget lexical-prior ablation',
             'Qwen, seed 0, 2,048 answer-only presentations. Remove the fixed lexical cosine/type/mention pointer '
             'biases, postfix prior, synonym file, and coverage loss. Retain learned pointer/value corrections, '
             'learned ordinal weights over canonical-name mention features, and the canonical-name skeleton-arity mask. '
             'This tests the removed bundle, not the absence of all domain priors. Use the fixed final checkpoint and 512 public-ID/template-stratified '
             'questions per split, paired with the archived same-budget prior-equipped run.',
             table(['Split', 'Readout', 'n', 'Accuracy', 'Same-budget SPACE Soft',
                    'Ablation − SPACE Soft [95% CI]'], rows)] if data.get('R9') else
             ['## R9: pending', 'The optional reduced-budget ablation is queued after the seed work. No result is available yet.'])
    if data.get('R9_diagnostics'):
        diagnostics = data['R9_diagnostics'][0]
        first, last = (diagnostics['statistics'][k] for k in ['first64', 'last64'])
        text += [f"Training completed all {diagnostics['steps']} updates and {diagnostics['presentations']:,} presentations. "
                 f"Losses and gradients were finite; mean loss over the first/last 64 updates was "
                 f"{first['mean_loss']:.2f}/{last['mean_loss']:.2f}. Last-quarter training answer-mass coverage was "
                 f"{100*last['mean_training_answer_mass_coverage']:.2f}%. Median last-quarter gradient norms were "
                 f"{last['median_gradient_norms']}. These are training diagnostics, not held-out metrics. "
                 'The run preserves the declared recipe and reports its failure to learn well at this budget.']
    for item, entries in cfg['sources'].items():
        text += [f"{item} output: " + ', '.join(f"`{e['path']}`" for e in entries) + '.']
    out = Path(cfg['output_dir'])
    atomic_json(out / 'summary.json', {'status': 'complete' if data.get('R9') else 'partial', 'config': cfg, 'results': data})
    (out / 'extra_controls.md').write_text('\n\n'.join(text) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())})

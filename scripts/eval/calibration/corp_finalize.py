"""Finish analysis-only coverage, paired curve scores, clock rows, and README."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from embedded_programs.evaluation.stats import cluster_bootstrap_ci
from embedded_programs.evaluation.paper_study.data import file_digest
from scripts.eval.calibration.corp import _record, _write_csv, native_rows, prepared


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')


def _brier_pair(left, right, n_boot, seed):
    a = {r['id']: r for r in left['question_scores']}
    b = {r['id']: r for r in right['question_scores']}
    ids = sorted(a.keys() & b.keys())
    if not ids:
        return None
    groups = [a[k]['group'] for k in ids]
    if groups != [b[k]['group'] for k in ids]:
        raise ValueError('Brier curve groups differ on matched IDs')
    difference = [a[k]['brier'] - b[k]['brier'] for k in ids]
    result = cluster_bootstrap_ci(difference, [0.] * len(ids), groups, n_boot=n_boot, seed=seed)
    return result | {'n': len(ids), 'left_n': len(a), 'right_n': len(b)}


def curve_brier(cfg, out):
    path = out / 'accuracy_matched_curves.json'
    if not path.exists():
        return []
    result = json.loads(path.read_text())
    expansion = json.loads(Path(cfg['figure_config']).read_text())
    matrix = json.loads(Path(cfg['matrix_results']).read_text())
    points = {p['id']: p for p in expansion['figure_points']}
    metrics = {r['key']: r for r in matrix['rows'] + matrix.get('curve_rows', [])}
    for match in result['matches']:
        left = metrics.get(points[match['space_id']]['metric_key'])
        right = metrics.get(points[match['other_id']]['metric_key'])
        match['paired_multiclass_brier_difference'] = (
            _brier_pair(left, right, cfg['curve_bootstrap_replicates'], cfg['seed'])
            if left and right and 'question_scores' in left and 'question_scores' in right else None)
    dump(path, result)
    _write_csv(out / 'accuracy_matched_pairs.csv', result['matches'])
    return result['matches']


def cub_clock(cfg, out):
    matrix = json.loads(Path(cfg['matrix_config']).read_text())
    records = []
    for job in matrix.get('supplementary_jobs', []):
        native = native_rows(job['source_summary'], split='test')
        if not native:
            continue
        data = prepared(native['raw'], native['calibrated'], 'cub', 'GRPO')
        row = _record(job['key'], data, native['provenance'], cfg['bootstrap_replicates'], cfg['seed'])
        row['budget_scope'] = job['budget_scope']
        records.append(row)
    dump(out / 'cub_grpo_clock_corp.json', records)
    _write_csv(out / 'cub_grpo_clock_corp.csv', [{'key': r['key'], 'n': r['n'],
        'budget_scope': r['budget_scope'], 'accuracy': r['raw']['accuracy']['mean'],
        'top_label_brier': r['raw']['brier']['mean'], 'mcb': r['raw']['mcb']['mean'],
        'mcb_low': r['raw']['mcb']['low'], 'mcb_high': r['raw']['mcb']['high']} for r in records])
    return records


def supplementary_zero_shot(cfg, out):
    """Full-pool Gemma call-policy baseline, distinct from Table 1's think-policy sample."""
    path = cfg['supplementary_superclevr_gemma_full_call_summary']
    native = native_rows(path, split='test_big')
    if not native:
        return None
    data = prepared(native['raw'], native['calibrated'], 'superclevr', 'ZeroShot')
    record = _record('superclevr_gemma_ZeroShot_call_full', data,
                     native['provenance'], cfg['bootstrap_replicates'], cfg['seed'])
    record['policy_scope'] = 'native call, thinking off; supplementary, not Table 1 think-policy zero-shot'
    dump(out / 'superclevr_gemma_zeroshot_call_full_corp.json', record)
    _write_csv(out / 'superclevr_gemma_zeroshot_call_full_corp.csv', [{
        'key': record['key'], 'n': record['n'], 'policy_scope': record['policy_scope'],
        'accuracy': record['raw']['accuracy']['mean'],
        'top_label_brier': record['raw']['brier']['mean'],
        'mcb': record['raw']['mcb']['mean'],
        'mcb_low': record['raw']['mcb']['low'],
        'mcb_high': record['raw']['mcb']['high']}])
    return record


def sat_confidence_diagnostic(cfg, out):
    matrix = json.loads(Path(cfg['matrix_config']).read_text())
    rows = []
    for source in matrix['sources']:
        if source['task'] != 'sat' or source['method'] != 'SPACE':
            continue
        native = native_rows(source['summary'], split='test')
        data = prepared(native['raw'], None, 'sat', 'Soft')
        p = data['p']
        rows.append({'backbone': source['backbone'], 'n': len(p),
                     'accuracy': float(data['y'].mean()),
                     'confidence_near_one': int((p >= .999999).sum()),
                     'confidence_zero': int((p <= 1e-9).sum()),
                     'mean_confidence': float(p.mean()),
                     'confidence_kind': data['confidence_kinds']})
    dump(out / 'sat_soft_confidence_diagnostic.json', rows)
    return rows


def brier_extension_plot(out):
    """Show paired 512-question intervals without hiding unresolved cells."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    source = out / 'k8_512_brier.json'
    if not source.exists():
        return None
    report = json.loads(source.read_text())
    pairs = {row['right']: row for row in report['paired_space_minus_text']}
    keys = sorted(pairs.keys() | {row['key'] for row in report['missing']})
    if not keys:
        return None
    fig, ax = plt.subplots(figsize=(8, max(2.8, .55 * len(keys) + 1.3)))
    for index, key in enumerate(keys):
        row = pairs.get(key)
        if row is None:
            ax.text(.95, index, 'pending', transform=ax.get_yaxis_transform(),
                    ha='right', va='center', color='gray', style='italic')
            continue
        mean = row['mean']
        ax.errorbar(mean, index, xerr=[[mean - row['low']], [row['high'] - mean]],
                    fmt='o', capsize=3, color='tab:blue')
    ax.axvline(0, color='black', linestyle='--', linewidth=1)
    ax.set_yticks(range(len(keys)), [key.replace('_', ' / ') for key in keys])
    ax.set_ylim(len(keys) - .5, -.5)
    ax.set_xlabel('SPACE Soft − text fair multicategory Brier; lower favors SPACE')
    ax.set_title('512 shared questions · text K=8 · grouped 95% intervals')
    fig.tight_layout()
    path = out / 'k8_512_pairs.png'
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _interpret(interval):
    if interval['high'] < 0:
        return 'SPACE lower MCB'
    if interval['low'] > 0:
        return 'SPACE higher MCB'
    return 'unresolved at 95%'


def write_readme(cfg, out, clock, matched, sat_diagnostic):
    full = json.loads((out / 'full_pool_corp.json').read_text())
    by_key = {r['key']: r for r in full['records']}
    curves = json.loads((out / 'accuracy_matched_curves.json').read_text())
    extension_path = out / 'k8_512_brier.json'
    extension = json.loads(extension_path.read_text()) if extension_path.exists() else None
    pairrows = [r for r in full['paired_mcb'] if r['right'].endswith(('_SFT', '_GRPO'))]
    lines = ['# Calibration decomposition audit', '',
        'Analysis-only audit. This audit did not write to paper/ or the paper-matrix outputs. The config is '
        f'`{cfg["config_path"]}`; the separate 512-question sampling config is '
        f'`{cfg["k8_512_config"]}`. Snapshot configs and SHA-verified input paths '
        'are copied into this directory as `analysis_config.json`, `k8_512_config.json`, '
        'and `input_provenance.json`.', '',
        'The answer-distribution Brier score alone does not establish calibration. On the '
        'full pools, raw supplied-confidence MCB often favors SPACE, but the methods supply '
        'different kinds of confidence and the conclusion changes after failed calls are '
        'assigned zero confidence or the evaluator’s development-fitted readout is used. '
        'At closely matched Figure 4 accuracies, there is no readout-independent SPACE '
        'calibration advantage. The 512-question paired Brier extension below tests the '
        'previously unresolved small-sample cells separately.', '',
        '## What the scores mean', '',
        '[Dimitriadis, Gneiting & Jordan (2021)](https://doi.org/10.1073/pnas.2016191118) '
        'define the CORP/PAV decomposition of scalar top-label Brier: '
        '`Brier = MCB - DSC + UNC`. Here Brier is `(raw confidence - correctness)^2`, '
        'MCB is the reduction from isotonic recalibration on the test pool, DSC is discrimination '
        'relative to the pool base rate, and UNC is base-rate uncertainty. The test-pool PAV fit '
        'is descriptive, not a deployable calibrator. Smaller MCB means less empirical top-label '
        'miscalibration on that pool; multicategory answer Brier in the paper is a different score '
        'and mixes calibration with discrimination. Because correctness refers to each method’s '
        'own answer, the event base rate and hence UNC can differ between methods. A method '
        'with very low accuracy can have low MCB by assigning low confidence; MCB must be '
        'read alongside accuracy and DSC.', '',
        'Native raw confidence is used throughout the main CORP analysis: SFT/GRPO/zero-shot '
        'text rows use their recorded sequence-geometric-mean probability; SPACE uses its '
        'native answer/readout confidence (Soft is conditional top-K on SAT, score-softmax '
        'on CUB, answer mass on the other tasks). SAT Commit records committed-formula '
        'probability, which is not an answer-correctness probability; its CORP row is a '
        'supplied-score diagnostic and is excluded from comparative calibration conclusions. '
        'These raw numbers have different semantics. Raw cross-method MCB therefore compares '
        'the supplied scores as correctness forecasts; it is a diagnostic, not a claim of '
        'intrinsic calibration superiority for the underlying models. '
        'The `dev_calibrated` columns use the evaluator’s existing development-fitted '
        'nonnegative-slope logistic map on valid outputs and set invalid outputs to confidence '
        'zero, with predictions unchanged. The logistic part is monotone among valid outputs; '
        'the whole readout is not globally monotone in raw confidence because of the invalid-output '
        'gate. `failure_gate` applies only that deterministic zero assignment, with no fitted map. '
        'Recalibration gap is raw minus the complete dev-calibrated readout, so it includes '
        'both the gate and the fitted map. The checked implementation path and SHA are in '
        '`calibrator_provenance.json`.', '',
        'All confidence/correctness pairs come from native frozen scored rows. CLUTRR uses '
        'length ≥5, Super-CLEVR uses `test_big`, and other tasks use `test`. Failures remain '
        'incorrect with their recorded confidence. Scalar confidences are clipped to [0,1] '
        'only for rare floating-point overshoot. Ten-bin raw ECE uses equal-width bins; '
        'adaptive ECE uses equal-mass bins with a stable order for ties. Both are descriptive '
        'and bin dependent.', '',
        f'Intervals refit PAV in {cfg["bootstrap_replicates"]:,} public-group bootstrap draws '
        '(scenes/images stay intact); paired SPACE-minus-X MCB uses the same group draw for '
        'both methods. Intervals are percentile 95%, unadjusted across comparisons and '
        'conditional on the fitted checkpoint. Reliability plots show PAV curves and pointwise '
        f'95% consistency bands from {cfg["consistency_band_replicates"]} Bernoulli simulations '
        'under each method’s calibrated null. These bands are null reference bands, not '
        'confidence bands for the true reliability function; they assume conditional '
        'Bernoulli independence and do not model scene dependence. The cluster intervals '
        'above carry the grouped uncertainty. The faint histogram shows '
        'where forecasts actually occur; interpolated PAV lines outside dense support '
        'should not be interpreted as measured reliability.', '',
        '## Full-pool SPACE Soft minus text MCB', '',
        '| Dataset/backbone | Comparator | Shared n | ΔMCB [95% CI] | Reading |',
        '|---|---|---:|---:|---|']
    for r in pairrows:
        task, backbone, _ = r['left'].split('_', 2)
        lines.append(f'| {task} / {backbone} | {r["right"].split("_")[-1]} | {r["n"]} | '
                     f'{r["mean"]:+.4f} [{r["low"]:+.4f}, {r["high"]:+.4f}] | {_interpret(r)} |')
    gsm_space = by_key.get('gsm8k_qwen_Soft')
    gsm_grpo = by_key.get('gsm8k_qwen_GRPO')
    if gsm_space and gsm_grpo:
        lines += ['', 'A lower MCB alone is not better overall performance: on GSM8K/Qwen, '
            f'SPACE Soft accuracy is {gsm_space["raw"]["accuracy"]["mean"]:.3f} versus '
            f'{gsm_grpo["raw"]["accuracy"]["mean"]:.3f} for GRPO, even though its raw '
            'MCB is lower. Its low confidence largely tracks its low correctness rate.']
    for diagnostic in sat_diagnostic:
        lines += ['', f'SAT {diagnostic["backbone"]} Soft has confidence near 1 on '
            f'{diagnostic["confidence_near_one"]}/{diagnostic["n"]} questions, while '
            f'accuracy is {diagnostic["accuracy"]:.3f}. This conditional top-K readout '
            'explains its high raw MCB; `sat_soft_confidence_diagnostic.json` records '
            'the counts. The development map substantially reduces that scale error.']
    lines += ['', 'The complete per-method MCB/DSC/UNC, top-label Brier, both ECE variants, '
        'dev-calibrated scores, intervals, confidence kinds, and SHA-verified provenance are '
        'in `full_pool_corp.csv` and `full_pool_corp.json`. '
        'Super-CLEVR Gemma zero-shot has only 128 native scored rows, so its SPACE comparison '
        'is restricted to those 128 shared IDs and explicitly marked `intersection only` in JSON. '
        'It is not a full-pool zero-shot claim.', '',
        'A separate full-pool Super-CLEVR Gemma zero-shot *call-policy* evaluation exists '
        'and is scored in `superclevr_gemma_zeroshot_call_full_corp.csv/json`. '
        'It has 10,355 questions but a different inference policy from Table 1’s '
        '128-question thinking-on baseline, so it is not substituted for that row.', '',
        '## Effect of invalid outputs', '',
        'The evaluator’s calibrated readout sets confidence to zero for a failed call. '
        'This uses only the observed absence of an answer, not the held-out label. '
        'Raw sequence confidence can be high even when the call returned no answer, '
        'so separating this gate from the development-fitted logistic map matters. '
        'A known failed call contributes zero to scalar correctness Brier after gating; '
        'its failure still lowers accuracy and is a wrong outcome in multicategory answer '
        'Brier. The scores answer different questions:', '',
        '| Cell | Invalid / n | Mean raw confidence on invalids | MCB raw → gated → dev |',
        '|---|---:|---:|---:|']
    for key in ('clutrr_gemma_SFT', 'clutrr_gemma_Soft',
                'superclevr_qwen_SFT', 'superclevr_qwen_GRPO', 'superclevr_qwen_Soft'):
        r = by_key.get(key)
        if r:
            gate = r['failure_gate']; invalid_mean = gate['invalid_raw_confidence_mean']
            confidence = f'{invalid_mean:.3f}' if invalid_mean is not None else '—'
            lines.append(f'| {key} | {gate["invalid_n"]}/{r["n"]} | '
                         f'{confidence} | {r["raw"]["mcb"]["mean"]:.4f} → '
                         f'{gate["scores"]["mcb"]:.4f} → '
                         f'{r["dev_calibrated"]["mcb"]["mean"]:.4f} |')
    lines += ['', 'All failure-gated endpoint comparisons are in '
        '`paired_mcb_failure_gated.csv`; the raw, gated, and dev scores are in '
        '`full_pool_corp.json`. These are different confidence readouts of the same '
        'frozen predictions, not changes in accuracy.', '',
        '## Paired MCB after the development-fitted map', '',
        'These are separate comparisons of the evaluator’s mapped correctness confidence. '
        'The map is fitted on development questions and tested here; it is not used in '
        'the raw-confidence table above. All pairs are in `paired_mcb_dev.csv`.', '',
        '| SPACE Soft minus comparator | Δ mapped MCB [95% CI] | Reading |',
        '|---|---:|---|']
    for left, right in (('clutrr_gemma_Soft', 'clutrr_gemma_SFT'),
                        ('clutrr_gemma_Soft', 'clutrr_gemma_GRPO'),
                        ('superclevr_qwen_Soft', 'superclevr_qwen_SFT'),
                        ('superclevr_qwen_Soft', 'superclevr_qwen_GRPO'),
                        ('sat_qwen_Soft', 'sat_qwen_SFT')):
        pair = next((r for r in pairrows if r['left'] == left and r['right'] == right), None)
        if pair and 'dev_calibrated_mcb' in pair:
            interval = pair['dev_calibrated_mcb']
            lines.append(f'| {left} − {right} | {interval["mean"]:+.4f} '
                         f'[{interval["low"]:+.4f}, {interval["high"]:+.4f}] | '
                         f'{_interpret(interval)} |')
    lines += ['',
        '## Recalibration gap', '',
        'The evaluator’s dev-fitted map can change the ranking of raw confidence scores. '
        'These are top-label MCB values before → after the map; all other methods and '
        'corresponding Brier gaps are in `full_pool_corp.csv/json`:', '',
        '| Cell | Raw MCB → dev-calibrated MCB | Raw minus calibrated [95% CI] |',
        '|---|---:|---:|']
    for key in ('clutrr_gemma_SFT', 'clutrr_gemma_Soft',
                'superclevr_qwen_SFT', 'superclevr_qwen_Soft',
                'sat_qwen_SFT', 'sat_qwen_Soft'):
        r = by_key.get(key)
        if r and 'dev_calibrated' in r:
            before = r['raw']['mcb']['mean']; after = r['dev_calibrated']['mcb']['mean']
            gap = r['recalibration_gap']['mcb']
            lines.append(f'| {key} | {before:.4f} → {after:.4f} | '
                         f'{gap["mean"]:+.4f} [{gap["low"]:+.4f}, {gap["high"]:+.4f}] |')
    lines += ['', 'The fitted logistic component uses development data and is evaluated on the test pool; '
        'the complete calibrated readout also zeroes invalid outputs. '
        'Its values are separate diagnostics, not a correction applied to the raw '
        'confidence claims above.', '',
        '## Accuracy-matched Figure 4 checkpoints', '',
        f'{len(curves["points"])} of the {len(curves["points"]) + len(curves["missing"])} '
        'configured curve points have native scored rows in this audit. For every SPACE point, '
        'the SFT and GRPO point with nearest observed OOD accuracy on their shared question IDs '
        'within the same panel is reported '
        'in `accuracy_matched_pairs.csv/json`; absolute accuracy gaps are explicit. '
        'Each panel’s calibration-versus-accuracy lines and MCB differences use the question '
        'IDs shared by all its available curve points; the original per-point accuracy is '
        'retained separately in JSON. Multicategory Brier '
        'differences use the 128 shared questions and K=8 sampled laws, when both artifacts exist. '
        'The `accuracy_matched_mcb_*.png`, `accuracy_matched_mcb_failure_gated_*.png`, '
        'and `accuracy_matched_mcb_dev_*.png` plots put raw, failure-gated, and '
        'dev-mapped top-label MCB against OOD accuracy. '
        'A nearest checkpoint with a large accuracy gap does not isolate calibration from accuracy.', '',
        '| Panel | Comparator | Close pairs (≤0.05 accuracy gap) | Lower / higher / unresolved MCB |',
        '|---|---|---:|---|']
    for task in ('clutrr', 'superclevr'):
        for backbone in ('qwen', 'gemma'):
            for arm in ('SFT', 'GRPO'):
                close = [r for r in matched if r['task'] == task and r['backbone'] == backbone
                         and r['other_arm'] == arm and r['accuracy_gap_abs'] <= .05]
                wins = sum(_interpret(r['paired_mcb_difference']) == 'SPACE lower MCB' for r in close)
                losses = sum(_interpret(r['paired_mcb_difference']) == 'SPACE higher MCB' for r in close)
                lines.append(f'| {task}/{backbone} | {arm} | {len(close)} | '
                             f'{wins} / {losses} / {len(close)-wins-losses} |')
    lines += ['', 'With invalid outputs set to confidence zero but no fitted map, '
        'the same close accuracy matches read:', '',
        '| Panel | Comparator | Gated pairs | Lower / higher / unresolved MCB |',
        '|---|---|---:|---|']
    for task in ('clutrr', 'superclevr'):
        for backbone in ('qwen', 'gemma'):
            for arm in ('SFT', 'GRPO'):
                close = [r for r in matched if r['task'] == task and r['backbone'] == backbone
                         and r['other_arm'] == arm and r['accuracy_gap_abs'] <= .05
                         and r.get('paired_failure_gated_mcb_difference') is not None]
                wins = sum(_interpret(r['paired_failure_gated_mcb_difference']) == 'SPACE lower MCB' for r in close)
                losses = sum(_interpret(r['paired_failure_gated_mcb_difference']) == 'SPACE higher MCB' for r in close)
                lines.append(f'| {task}/{backbone} | {arm} | {len(close)} | '
                             f'{wins} / {losses} / {len(close)-wins-losses} |')
    lines += ['', 'With the development-fitted readout applied to each method’s frozen '
        'confidence, the same close accuracy matches read:', '',
        '| Panel | Comparator | Mapped pairs | Lower / higher / unresolved MCB |',
        '|---|---|---:|---|']
    for task in ('clutrr', 'superclevr'):
        for backbone in ('qwen', 'gemma'):
            for arm in ('SFT', 'GRPO'):
                close = [r for r in matched if r['task'] == task and r['backbone'] == backbone
                         and r['other_arm'] == arm and r['accuracy_gap_abs'] <= .05
                         and r.get('paired_dev_mcb_difference') is not None]
                wins = sum(_interpret(r['paired_dev_mcb_difference']) == 'SPACE lower MCB' for r in close)
                losses = sum(_interpret(r['paired_dev_mcb_difference']) == 'SPACE higher MCB' for r in close)
                lines.append(f'| {task}/{backbone} | {arm} | {len(close)} | '
                             f'{wins} / {losses} / {len(close)-wins-losses} |')
    close = [r for r in matched if r['accuracy_gap_abs'] <= .05]
    def tally(field):
        available = [r for r in close if r.get(field) is not None]
        lower = sum(_interpret(r[field]) == 'SPACE lower MCB' for r in available)
        higher = sum(_interpret(r[field]) == 'SPACE higher MCB' for r in available)
        return lower, higher, len(available) - lower - higher
    raw_counts = tally('paired_mcb_difference')
    gate_counts = tally('paired_failure_gated_mcb_difference')
    dev_counts = tally('paired_dev_mcb_difference')
    lines += ['', f'Across the {len(close)} close checkpoint matches, SPACE Soft has lower / '
        f'higher / unresolved MCB in {raw_counts[0]} / {raw_counts[1]} / {raw_counts[2]} '
        f'comparisons for raw confidence, {gate_counts[0]} / {gate_counts[1]} / '
        f'{gate_counts[2]} after the invalid-output gate, and {dev_counts[0]} / '
        f'{dev_counts[1]} / {dev_counts[2]} after the complete dev-fitted readout. '
        'The raw exceptions include early Super-CLEVR checkpoints at nearly equal accuracy; '
        'the gated and mapped comparisons favor SFT or GRPO in several panels. '
        'Thus the matched-accuracy calibration ranking depends on the confidence readout. '
        'These nearest-neighbor matches reuse checkpoints, and their individual 95% intervals '
        'are unadjusted for multiple comparisons.', '']
    raw_losses = [r for r in close if _interpret(r['paired_mcb_difference']) == 'SPACE higher MCB']
    for r in raw_losses:
        delta = r['paired_mcb_difference']
        lines.append(f'Raw exception: {r["task"]}/{r["backbone"]} '
            f'Soft@{r["space_id"].split(":")[-1]} versus '
            f'{r["other_arm"]}@{r["other_id"].split(":")[-1]} has accuracies '
            f'{r["space_accuracy"]:.3f} and {r["other_accuracy"]:.3f}, with '
            f'SPACE-minus-text MCB {delta["mean"]:+.4f} '
            f'[{delta["low"]:+.4f}, {delta["high"]:+.4f}].')
    lines += ['', '## 512-question K=8 extension', '',
        'The new 512-question sets are fixed public-ID hash supersets of the prior 128. '
        'The first 128 frozen draws are reused, and only the remaining 384 questions are sampled. '
        'For each completed text cell, `k8_512_brier.json` verifies the original 1,024 calls '
        'against the new file exactly and records both hashes. '
        'Text methods use 8 independent samples per question and the unbiased fair multicategory '
        'Brier estimator; SPACE uses its exact complete law. Public-group paired 95% bootstrap '
        'intervals quantify question variation, but do not separately estimate finite-K '
        'Monte Carlo variance conditional on a question. The larger question count increases '
        'precision without changing K. The six paired intervals are exploratory and '
        'unadjusted for multiplicity. Results are separate from the paper matrix. '
        'The paired intervals are also shown in `k8_512_pairs.png`. '
        'Workers used `.venv/bin/python scripts/eval/calibration/brier_sampling.py --config '
        'configs/calibration/brier_512.json '
        '--device cuda:N` on the assigned GPU; each job directory records its host and device.', '',
        '| SPACE Soft minus text | Δmulticategory Brier [95% CI] |', '|---|---:|']
    if extension:
        for r in extension['paired_space_minus_text']:
            lines.append(f'| {r["left"]} − {r["right"]} | '
                         f'{r["mean"]:+.4f} [{r["low"]:+.4f}, {r["high"]:+.4f}] |')
        for r in extension['missing']:
            lines.append(f'| {r["key"]} | pending: {r["reason"]} |')
        qwen_sft = next((r for r in extension['paired_space_minus_text']
                         if r['right'] == 'superclevr_qwen_SFT'), None)
        if qwen_sft:
            lines += ['', 'On Super-CLEVR/Qwen, the 512-question multicategory Brier '
                f'comparison favors SFT (SPACE minus SFT {qwen_sft["mean"]:+.4f}), '
                'while the full-pool raw correctness MCB above favors SPACE. '
                'These scores measure different aspects and use different question counts.']
    lines += ['', '## Supplementary and coverage', '',
        'CUB GRPO equal-data checkpoints at 215,800 presentations do not exist. '
        'The separate `cub_grpo_clock_corp.csv/json` rows use only 40 training presentations '
        'and must not be ranked as equal-data results. '
        f'{len(clock)} clock rows were available. '
        'The `coverage.json` file maps each requested endpoint, plotted checkpoint, and '
        '512-question job to its source artifact or a concrete missing reason. '
        '`audit_checks.json` records the CORP identity, complete-job reuse, and plot-file checks. '
        '`analysis_code_provenance.json` records SHA256 hashes of the scoring and report code. '
        'CORP reliability PNGs are in `corp_reliability_*.png`; classwise PNGs use SPACE '
        'complete laws and text K=8 frequencies on the common 128 questions. '
        'Class labels are joined only after forecasts are frozen. '
        'Where an equal-data GRPO endpoint is absent but a sampled curve checkpoint exists, '
        'the classwise plot labels that curve explicitly (for example `GRPO@4096`). '
        'Reliability bins keep equal probabilities together and contain at least 16 questions '
        'on that pool; the classwise diagrams are illustrative because class prevalences can '
        'still be small and K=8 sampled class frequencies have Monte Carlo noise. '
        'Classes below the prespecified 12-positive threshold are omitted, with omissions '
        'listed in `figure_manifest.json`.', '',
        'Missing native summaries or unfinished samples remain explicit in JSON; rerun the '
        'analysis and finalizer after those artifacts arrive.']
    (out / 'README.md').write_text('\n'.join(lines) + '\n')


def coverage(cfg, out):
    matrix = json.loads(Path(cfg['matrix_config']).read_text())
    full = json.loads((out / 'full_pool_corp.json').read_text())
    curve = json.loads((out / 'accuracy_matched_curves.json').read_text())
    extension = json.loads((out / 'k8_512_brier.json').read_text()) if (out / 'k8_512_brier.json').exists() else {}
    by_key = {r['key']: r for r in full['records']}
    by_id = {r['id']: r for r in curve['points']}
    sampled = {r['key']: r for r in extension.get('records', [])}
    expansion = json.loads(Path(cfg['figure_config']).read_text())
    checkpoints = {(p['task'], p['backbone'], p['arm']): p['checkpoint']['path']
                   for p in expansion['figure_points'] if p['checkpoint']['examples'] == 8192}
    endpoints = []
    for task in ('gsm8k', 'sat', 'clutrr', 'superclevr', 'cub'):
        for backbone in ('qwen', 'gemma'):
            for arm in ('SFT', 'GRPO', 'Soft', 'Commit', 'ZeroShot'):
                key = f'{task}_{backbone}_{arm}'
                record = by_key.get(key)
                expected = by_key.get(f'{task}_{backbone}_Soft', {}).get('n')
                status = ('missing' if record is None else
                          'partial native pool' if expected is not None and record['n'] < expected else 'complete')
                checkpoint = checkpoints.get((task, backbone, arm))
                reason = ('native evaluation contains fewer questions than SPACE' if
                          status == 'partial native pool' else None if record else
                          'equal-data checkpoint never trained; clock-budget checkpoint is separate' if
                          task == 'cub' and arm == 'GRPO' else
                          'equal-data checkpoint weights absent' if checkpoint and
                          not (Path(checkpoint) / 'trainable.pt').exists() else
                          'native summary absent')
                endpoints.append({'key': key, 'status': status,
                                  'native_scored': record['provenance']['raw'] if record else None,
                                  'n': record['n'] if record else None,
                                  'reason': reason})
    missing_curve = {r['id']: r for r in curve['missing']}
    points = [{'id': p['id'], 'status': 'complete' if p['id'] in by_id else 'missing',
               'native_summary': (by_id[p['id']]['source_summary'] if p['id'] in by_id else
                                  p.get('source_summary', {}).get('path')),
               'metric_artifact': by_id[p['id']].get('metric_artifact') if p['id'] in by_id else None,
               'reason': missing_curve.get(p['id'], {}).get('reason')}
              for p in expansion['figure_points']]
    jobs = [{'key': j['key'], 'status': 'complete' if j['key'] in sampled else 'pending',
             'scored': sampled.get(j['key'], {}).get('provenance', {}).get('scored', {}).get('path')}
            for j in json.loads(Path(cfg['k8_512_config']).read_text())['jobs']]
    supplementary = {'cub_grpo_clock': str(out / 'cub_grpo_clock_corp.json'),
        'superclevr_gemma_zero_shot_call_full': str(out / 'superclevr_gemma_zeroshot_call_full_corp.json'),
        'sat_soft_confidence_diagnostic': str(out / 'sat_soft_confidence_diagnostic.json'),
        'calibrator_implementation': str(out / 'calibrator_provenance.json'),
        'analysis_code': str(out / 'analysis_code_provenance.json'),
        'k8_512_pairs_plot': str(out / 'k8_512_pairs.png'),
        'input_provenance': str(out / 'input_provenance.json'),
        'audit_checks': str(out / 'audit_checks.json')}
    dump(out / 'coverage.json', {'endpoints': endpoints, 'figure_points': points,
                                 'k8_512_jobs': jobs, 'supplementary': supplementary})


def audit_checks(out):
    full = json.loads((out / 'full_pool_corp.json').read_text())
    curves = json.loads((out / 'accuracy_matched_curves.json').read_text())
    extension = json.loads((out / 'k8_512_brier.json').read_text())
    figures = json.loads((out / 'figure_manifest.json').read_text())
    identities = []
    for row in full['records']:
        for readout in ('raw', 'dev_calibrated'):
            if readout in row:
                r = row[readout]
                identities.append(abs(r['brier']['mean'] -
                    (r['mcb']['mean'] - r['dsc']['mean'] + r['unc']['mean'])))
        gate = row['failure_gate']['scores']
        identities.append(abs(gate['brier'] - (gate['mcb'] - gate['dsc'] + gate['unc'])))
    maximum = max(identities)
    if maximum > 1e-9:
        raise ValueError(f'CORP identity failed: {maximum}')
    sampled = [r for r in extension['records'] if r['arm'] in ('SFT', 'GRPO')]
    if any(r['n'] != 512 or r['reused_prefix']['matched_calls'] != 1024 for r in sampled):
        raise ValueError('A completed 512-question cell failed its reuse check')
    plot_paths = [r['path'] for items in figures.values() for r in items if 'path' in r]
    if extension['paired_space_minus_text']:
        plot_paths.append(str(out / 'k8_512_pairs.png'))
    if not all(Path(p).exists() for p in plot_paths):
        raise ValueError('A referenced plot is absent')
    report = {'status': 'passed', 'max_corp_identity_error': maximum,
        'native_endpoint_records': len(full['records']), 'curve_points': len(curves['points']),
        'matched_curve_pairs': len(curves['matches']), 'completed_512_text_cells': len(sampled),
        'referenced_plots': len(plot_paths)}
    dump(out / 'audit_checks.json', report)
    return report


def main(cfg):
    out = Path(cfg['output_dir']); cfg['config_path'] = cfg.pop('_config_path')
    shutil.copyfile(cfg['config_path'], out / 'analysis_config.json')
    shutil.copyfile(cfg['k8_512_config'], out / 'k8_512_config.json')
    inputs = {name: {'path': str(path), 'sha256': file_digest(path)} for name, path in (
        ('analysis_config', cfg['config_path']), ('sampling_config', cfg['k8_512_config']),
        ('matrix_config', cfg['matrix_config']), ('matrix_results', cfg['matrix_results']),
        ('figure_config', cfg['figure_config']))}
    dump(out / 'input_provenance.json', inputs)
    calibrator = ROOT / 'embedded_programs/evaluation/confidence_calibration.py'
    dump(out / 'calibrator_provenance.json', {'path': str(calibrator),
        'sha256': file_digest(calibrator),
        'semantics': 'nonnegative-slope logistic on valid outputs; invalid predictions assigned confidence zero'})
    code_paths = [ROOT / path for path in (
        'scripts/eval/calibration/corp.py',
        'scripts/eval/paper_calibration_decomposition_gpu.py',
        'scripts/eval/calibration/corp_512.py',
        'scripts/eval/calibration/corp_figures.py',
        'scripts/eval/calibration/corp_finalize.py',
        'scripts/eval/paper_calibration_watch.py',
        'scripts/eval/calibration/brier_sampling.py',
        'scripts/eval/calibration/brier_matrix.py',
        'scripts/eval/calibration/brier_claims.py',
        'embedded_programs/evaluation/paper_study/answer_marginal.py',
        'embedded_programs/evaluation/confidence_calibration.py',
        'embedded_programs/evaluation/stats.py')]
    dump(out / 'analysis_code_provenance.json', [
        {'path': str(path), 'sha256': file_digest(path)} for path in code_paths])
    matched = curve_brier(cfg, out)
    brier_extension_plot(out)
    clock = cub_clock(cfg, out)
    supplementary = supplementary_zero_shot(cfg, out)
    sat_diagnostic = sat_confidence_diagnostic(cfg, out)
    coverage(cfg, out)
    write_readme(cfg, out, clock, matched, sat_diagnostic)
    audit = audit_checks(out)
    print(json.dumps({'matched_pairs': len(matched), 'clock_rows': len(clock),
                      'supplementary_full_pool_zero_shot': bool(supplementary),
                      'audit_status': audit['status'],
                      'report': str(out / 'README.md')}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    main(json.loads(Path(args.config).read_text()) | {'_config_path': str(Path(args.config).resolve())})

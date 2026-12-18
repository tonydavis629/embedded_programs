# Calibration decomposition audit

Analysis-only audit. This audit did not write to paper/ or the paper-matrix outputs. The config is `configs/calibration/corp.json`; the separate 512-question sampling config is `configs/calibration/brier_512.json`. Snapshot configs and SHA-verified input paths are copied into this directory as `analysis_config.json`, `k8_512_config.json`, and `input_provenance.json`.

The answer-distribution Brier score alone does not establish calibration. On the full pools, raw supplied-confidence MCB often favors SPACE, but the methods supply different kinds of confidence and the conclusion changes after failed calls are assigned zero confidence or the evaluator’s development-fitted readout is used. At closely matched Figure 4 accuracies, there is no readout-independent SPACE calibration advantage. The 512-question paired Brier extension below tests the previously unresolved small-sample cells separately.

## What the scores mean

[Dimitriadis, Gneiting & Jordan (2021)](https://doi.org/10.1073/pnas.2016191118) define the CORP/PAV decomposition of scalar top-label Brier: `Brier = MCB - DSC + UNC`. Here Brier is `(raw confidence - correctness)^2`, MCB is the reduction from isotonic recalibration on the test pool, DSC is discrimination relative to the pool base rate, and UNC is base-rate uncertainty. The test-pool PAV fit is descriptive, not a deployable calibrator. Smaller MCB means less empirical top-label miscalibration on that pool; multicategory answer Brier in the paper is a different score and mixes calibration with discrimination. Because correctness refers to each method’s own answer, the event base rate and hence UNC can differ between methods. A method with very low accuracy can have low MCB by assigning low confidence; MCB must be read alongside accuracy and DSC.

Native raw confidence is used throughout the main CORP analysis: SFT/GRPO/zero-shot text rows use their recorded sequence-geometric-mean probability; SPACE uses its native answer/readout confidence (Soft is conditional top-K on SAT, score-softmax on CUB, answer mass on the other tasks). SAT Commit records committed-formula probability, which is not an answer-correctness probability; its CORP row is a supplied-score diagnostic and is excluded from comparative calibration conclusions. These raw numbers have different semantics. Raw cross-method MCB therefore compares the supplied scores as correctness forecasts; it is a diagnostic, not a claim of intrinsic calibration superiority for the underlying models. The `dev_calibrated` columns use the evaluator’s existing development-fitted nonnegative-slope logistic map on valid outputs and set invalid outputs to confidence zero, with predictions unchanged. The logistic part is monotone among valid outputs; the whole readout is not globally monotone in raw confidence because of the invalid-output gate. `failure_gate` applies only that deterministic zero assignment, with no fitted map. Recalibration gap is raw minus the complete dev-calibrated readout, so it includes both the gate and the fitted map. The checked implementation path and SHA are in `calibrator_provenance.json`.

All confidence/correctness pairs come from native frozen scored rows. CLUTRR uses length ≥5, Super-CLEVR uses `test_big`, and other tasks use `test`. Failures remain incorrect with their recorded confidence. Scalar confidences are clipped to [0,1] only for rare floating-point overshoot. Ten-bin raw ECE uses equal-width bins; adaptive ECE uses equal-mass bins with a stable order for ties. Both are descriptive and bin dependent.

Intervals refit PAV in 1,000 public-group bootstrap draws (scenes/images stay intact); paired SPACE-minus-X MCB uses the same group draw for both methods. Intervals are percentile 95%, unadjusted across comparisons and conditional on the fitted checkpoint. Reliability plots show PAV curves and pointwise 95% consistency bands from 500 Bernoulli simulations under each method’s calibrated null. These bands are null reference bands, not confidence bands for the true reliability function; they assume conditional Bernoulli independence and do not model scene dependence. The cluster intervals above carry the grouped uncertainty. The faint histogram shows where forecasts actually occur; interpolated PAV lines outside dense support should not be interpreted as measured reliability.

## Full-pool SPACE Soft minus text MCB

| Dataset/backbone | Comparator | Shared n | ΔMCB [95% CI] | Reading |
|---|---|---:|---:|---|
| gsm8k / qwen | SFT | 1319 | -0.1800 [-0.2051, -0.1609] | SPACE lower MCB |
| gsm8k / qwen | GRPO | 1319 | -0.0129 [-0.0215, -0.0081] | SPACE lower MCB |
| gsm8k / gemma | SFT | 1319 | -0.1698 [-0.1918, -0.1522] | SPACE lower MCB |
| gsm8k / gemma | GRPO | 1319 | -0.0616 [-0.0772, -0.0506] | SPACE lower MCB |
| sat / qwen | SFT | 2100 | +0.2447 [+0.2233, +0.2656] | SPACE higher MCB |
| sat / qwen | GRPO | 2100 | +0.2460 [+0.2244, +0.2673] | SPACE higher MCB |
| sat / gemma | SFT | 2100 | +0.2383 [+0.2158, +0.2588] | SPACE higher MCB |
| sat / gemma | GRPO | 2100 | +0.1588 [+0.1322, +0.1835] | SPACE higher MCB |
| clutrr / qwen | SFT | 826 | -0.2690 [-0.3062, -0.2316] | SPACE lower MCB |
| clutrr / qwen | GRPO | 826 | -0.0465 [-0.0659, -0.0276] | SPACE lower MCB |
| clutrr / gemma | SFT | 826 | -0.0650 [-0.0896, -0.0439] | SPACE lower MCB |
| clutrr / gemma | GRPO | 826 | -0.0654 [-0.0892, -0.0429] | SPACE lower MCB |
| superclevr / qwen | SFT | 10355 | -0.0377 [-0.0447, -0.0308] | SPACE lower MCB |
| superclevr / qwen | GRPO | 10355 | -0.1194 [-0.1294, -0.1096] | SPACE lower MCB |
| superclevr / gemma | SFT | 10355 | -0.0446 [-0.0526, -0.0370] | SPACE lower MCB |
| cub / qwen | SFT | 5794 | -0.2993 [-0.3146, -0.2856] | SPACE lower MCB |
| cub / gemma | SFT | 5794 | -0.3130 [-0.3273, -0.2972] | SPACE lower MCB |

A lower MCB alone is not better overall performance: on GSM8K/Qwen, SPACE Soft accuracy is 0.024 versus 0.846 for GRPO, even though its raw MCB is lower. Its low confidence largely tracks its low correctness rate.

SAT gemma Soft has confidence near 1 on 2092/2100 questions, while accuracy is 0.498. This conditional top-K readout explains its high raw MCB; `sat_soft_confidence_diagnostic.json` records the counts. The development map substantially reduces that scale error.

SAT qwen Soft has confidence near 1 on 2092/2100 questions, while accuracy is 0.498. This conditional top-K readout explains its high raw MCB; `sat_soft_confidence_diagnostic.json` records the counts. The development map substantially reduces that scale error.

The complete per-method MCB/DSC/UNC, top-label Brier, both ECE variants, dev-calibrated scores, intervals, confidence kinds, and SHA-verified provenance are in `full_pool_corp.csv` and `full_pool_corp.json`. Super-CLEVR Gemma zero-shot has only 128 native scored rows, so its SPACE comparison is restricted to those 128 shared IDs and explicitly marked `intersection only` in JSON. It is not a full-pool zero-shot claim.

A separate full-pool Super-CLEVR Gemma zero-shot *call-policy* evaluation exists and is scored in `superclevr_gemma_zeroshot_call_full_corp.csv/json`. It has 10,355 questions but a different inference policy from Table 1’s 128-question thinking-on baseline, so it is not substituted for that row.

## Effect of invalid outputs

The evaluator’s calibrated readout sets confidence to zero for a failed call. This uses only the observed absence of an answer, not the held-out label. Raw sequence confidence can be high even when the call returned no answer, so separating this gate from the development-fitted logistic map matters. A known failed call contributes zero to scalar correctness Brier after gating; its failure still lowers accuracy and is a wrong outcome in multicategory answer Brier. The scores answer different questions:

| Cell | Invalid / n | Mean raw confidence on invalids | MCB raw → gated → dev |
|---|---:|---:|---:|
| clutrr_gemma_SFT | 154/826 | 0.997 | 0.1127 → 0.0185 → 0.0073 |
| clutrr_gemma_Soft | 0/826 | — | 0.0476 → 0.0476 → 0.0360 |
| superclevr_qwen_SFT | 1684/10355 | 0.950 | 0.0732 → 0.0156 → 0.0034 |
| superclevr_qwen_GRPO | 581/10355 | 0.981 | 0.1548 → 0.1205 → 0.0073 |
| superclevr_qwen_Soft | 467/10355 | 0.000 | 0.0354 → 0.0354 → 0.0347 |

All failure-gated endpoint comparisons are in `paired_mcb_failure_gated.csv`; the raw, gated, and dev scores are in `full_pool_corp.json`. These are different confidence readouts of the same frozen predictions, not changes in accuracy.

## Paired MCB after the development-fitted map

These are separate comparisons of the evaluator’s mapped correctness confidence. The map is fitted on development questions and tested here; it is not used in the raw-confidence table above. All pairs are in `paired_mcb_dev.csv`.

| SPACE Soft minus comparator | Δ mapped MCB [95% CI] | Reading |
|---|---:|---|
| clutrr_gemma_Soft − clutrr_gemma_SFT | +0.0287 [+0.0199, +0.0410] | SPACE higher MCB |
| clutrr_gemma_Soft − clutrr_gemma_GRPO | +0.0328 [+0.0240, +0.0446] | SPACE higher MCB |
| superclevr_qwen_Soft − superclevr_qwen_SFT | +0.0312 [+0.0281, +0.0347] | SPACE higher MCB |
| superclevr_qwen_Soft − superclevr_qwen_GRPO | +0.0274 [+0.0240, +0.0309] | SPACE higher MCB |
| sat_qwen_Soft − sat_qwen_SFT | -0.0068 [-0.0103, -0.0030] | SPACE lower MCB |

## Recalibration gap

The evaluator’s dev-fitted map can change the ranking of raw confidence scores. These are top-label MCB values before → after the map; all other methods and corresponding Brier gaps are in `full_pool_corp.csv/json`:

| Cell | Raw MCB → dev-calibrated MCB | Raw minus calibrated [95% CI] |
|---|---:|---:|
| clutrr_gemma_SFT | 0.1127 → 0.0073 | +0.1054 [+0.0861, +0.1278] |
| clutrr_gemma_Soft | 0.0476 → 0.0360 | +0.0116 [+0.0092, +0.0140] |
| superclevr_qwen_SFT | 0.0732 → 0.0034 | +0.0697 [+0.0638, +0.0763] |
| superclevr_qwen_Soft | 0.0354 → 0.0347 | +0.0007 [+0.0000, +0.0015] |
| sat_qwen_SFT | 0.0044 → 0.0123 | -0.0080 [-0.0117, -0.0039] |
| sat_qwen_Soft | 0.2490 → 0.0056 | +0.2435 [+0.2182, +0.2680] |

The fitted logistic component uses development data and is evaluated on the test pool; the complete calibrated readout also zeroes invalid outputs. Its values are separate diagnostics, not a correction applied to the raw confidence claims above.

## Accuracy-matched Figure 4 checkpoints

77 of the 78 configured curve points have native scored rows in this audit. For every SPACE point, the SFT and GRPO point with nearest observed OOD accuracy on their shared question IDs within the same panel is reported in `accuracy_matched_pairs.csv/json`; absolute accuracy gaps are explicit. Each panel’s calibration-versus-accuracy lines and MCB differences use the question IDs shared by all its available curve points; the original per-point accuracy is retained separately in JSON. Multicategory Brier differences use the 128 shared questions and K=8 sampled laws, when both artifacts exist. The `accuracy_matched_mcb_*.png`, `accuracy_matched_mcb_failure_gated_*.png`, and `accuracy_matched_mcb_dev_*.png` plots put raw, failure-gated, and dev-mapped top-label MCB against OOD accuracy. A nearest checkpoint with a large accuracy gap does not isolate calibration from accuracy.

| Panel | Comparator | Close pairs (≤0.05 accuracy gap) | Lower / higher / unresolved MCB |
|---|---|---:|---|
| clutrr/qwen | SFT | 1 | 1 / 0 / 0 |
| clutrr/qwen | GRPO | 2 | 2 / 0 / 0 |
| clutrr/gemma | SFT | 3 | 3 / 0 / 0 |
| clutrr/gemma | GRPO | 3 | 3 / 0 / 0 |
| superclevr/qwen | SFT | 7 | 5 / 1 / 1 |
| superclevr/qwen | GRPO | 4 | 3 / 0 / 1 |
| superclevr/gemma | SFT | 5 | 3 / 1 / 1 |
| superclevr/gemma | GRPO | 0 | 0 / 0 / 0 |

With invalid outputs set to confidence zero but no fitted map, the same close accuracy matches read:

| Panel | Comparator | Gated pairs | Lower / higher / unresolved MCB |
|---|---|---:|---|
| clutrr/qwen | SFT | 1 | 1 / 0 / 0 |
| clutrr/qwen | GRPO | 2 | 1 / 0 / 1 |
| clutrr/gemma | SFT | 3 | 0 / 2 / 1 |
| clutrr/gemma | GRPO | 3 | 0 / 2 / 1 |
| superclevr/qwen | SFT | 7 | 0 / 7 / 0 |
| superclevr/qwen | GRPO | 4 | 3 / 0 / 1 |
| superclevr/gemma | SFT | 5 | 0 / 5 / 0 |
| superclevr/gemma | GRPO | 0 | 0 / 0 / 0 |

With the development-fitted readout applied to each method’s frozen confidence, the same close accuracy matches read:

| Panel | Comparator | Mapped pairs | Lower / higher / unresolved MCB |
|---|---|---:|---|
| clutrr/qwen | SFT | 1 | 0 / 1 / 0 |
| clutrr/qwen | GRPO | 2 | 0 / 2 / 0 |
| clutrr/gemma | SFT | 3 | 0 / 3 / 0 |
| clutrr/gemma | GRPO | 3 | 0 / 3 / 0 |
| superclevr/qwen | SFT | 7 | 0 / 7 / 0 |
| superclevr/qwen | GRPO | 4 | 0 / 4 / 0 |
| superclevr/gemma | SFT | 5 | 0 / 5 / 0 |
| superclevr/gemma | GRPO | 0 | 0 / 0 / 0 |

Across the 25 close checkpoint matches, SPACE Soft has lower / higher / unresolved MCB in 20 / 2 / 3 comparisons for raw confidence, 5 / 16 / 4 after the invalid-output gate, and 0 / 25 / 0 after the complete dev-fitted readout. The raw exceptions include early Super-CLEVR checkpoints at nearly equal accuracy; the gated and mapped comparisons favor SFT or GRPO in several panels. Thus the matched-accuracy calibration ranking depends on the confidence readout. These nearest-neighbor matches reuse checkpoints, and their individual 95% intervals are unadjusted for multiple comparisons.

Raw exception: superclevr/qwen Soft@512 versus SFT@1800 has accuracies 0.598 and 0.599, with SPACE-minus-text MCB +0.0391 [+0.0151, +0.0618].
Raw exception: superclevr/gemma Soft@1024 versus SFT@2048 has accuracies 0.585 and 0.585, with SPACE-minus-text MCB +0.0494 [+0.0271, +0.0692].

## 512-question K=8 extension

The new 512-question sets are fixed public-ID hash supersets of the prior 128. The first 128 frozen draws are reused, and only the remaining 384 questions are sampled. For each completed text cell, `k8_512_brier.json` verifies the original 1,024 calls against the new file exactly and records both hashes. Text methods use 8 independent samples per question and the unbiased fair multicategory Brier estimator; SPACE uses its exact complete law. Public-group paired 95% bootstrap intervals quantify question variation, but do not separately estimate finite-K Monte Carlo variance conditional on a question. The larger question count increases precision without changing K. The six paired intervals are exploratory and unadjusted for multiplicity. Results are separate from the paper matrix. The paired intervals are also shown in `k8_512_pairs.png`. Workers used `.venv/bin/python scripts/eval/calibration/brier_sampling.py --config configs/calibration/brier_512.json --device cuda:N` on the assigned GPU; each job directory records its host and device.

| SPACE Soft minus text | Δmulticategory Brier [95% CI] |
|---|---:|
| superclevr_gemma_Soft − superclevr_gemma_SFT | +0.1040 [+0.0561, +0.1524] |
| superclevr_qwen_Soft − superclevr_qwen_SFT | +0.0453 [+0.0047, +0.0859] |
| superclevr_qwen_Soft − superclevr_qwen_GRPO | -0.0773 [-0.1556, +0.0001] |
| clutrr_gemma_Soft − clutrr_gemma_SFT | -0.0313 [-0.1070, +0.0446] |
| clutrr_gemma_Soft − clutrr_gemma_GRPO | -0.0790 [-0.1582, -0.0008] |
| clutrr_qwen_Soft − clutrr_qwen_GRPO | -0.1136 [-0.1786, -0.0495] |

On Super-CLEVR/Qwen, the 512-question multicategory Brier comparison favors SFT (SPACE minus SFT +0.0453), while the full-pool raw correctness MCB above favors SPACE. These scores measure different aspects and use different question counts.

## Supplementary and coverage

CUB GRPO equal-data checkpoints at 215,800 presentations do not exist. The separate `cub_grpo_clock_corp.csv/json` rows use only 40 training presentations and must not be ranked as equal-data results. 2 clock rows were available. The `coverage.json` file maps each requested endpoint, plotted checkpoint, and 512-question job to its source artifact or a concrete missing reason. `audit_checks.json` records the CORP identity, complete-job reuse, and plot-file checks. `analysis_code_provenance.json` records SHA256 hashes of the scoring and report code. CORP reliability PNGs are in `corp_reliability_*.png`; classwise PNGs use SPACE complete laws and text K=8 frequencies on the common 128 questions. Class labels are joined only after forecasts are frozen. Where an equal-data GRPO endpoint is absent but a sampled curve checkpoint exists, the classwise plot labels that curve explicitly (for example `GRPO@4096`). Reliability bins keep equal probabilities together and contain at least 16 questions on that pool; the classwise diagrams are illustrative because class prevalences can still be small and K=8 sampled class frequencies have Monte Carlo noise. Classes below the prespecified 12-positive threshold are omitted, with omissions listed in `figure_manifest.json`.

Missing native summaries or unfinished samples remain explicit in JSON; rerun the analysis and finalizer after those artifacts arrive.

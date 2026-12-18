# Super-CLEVR Gemma GRPO calibration fill

This new report adds the now-complete equal-data GRPO checkpoint at 8,192 training presentations. It reads the 10,355-question native OOD pool and the frozen 128-question K=8 text sample. No existing analysis output or paper file was overwritten. The matrix result was copied to `matrix_results_snapshot.json` before scoring; `provenance.json` records its SHA256 and the source hashes.

Configs: `configs/calibration/superclevr_gemma_grpo_corp.json`, `configs/calibration/superclevr_gemma_grpo_vote_and_temperature.json`, and `configs/calibration/superclevr_gemma_grpo_appendix.json`.

## Full-pool CORP (10,355 OOD questions; 1,086 public groups)

| Readout | Accuracy | Top-label Brier | MCB | DSC | UNC |
|---|---:|---:|---:|---:|---:|
| Raw supplied confidence | 0.4846 | 0.4978 [0.4886, 0.5077] | 0.2669 [0.2580, 0.2782] | 0.0189 | 0.2498 |
| Failure-gated raw confidence | 0.4846 | 0.3243 | 0.1379 | 0.0634 | 0.2498 |
| Evaluator dev-calibrated confidence | 0.4846 | 0.1924 [0.1896, 0.1952] | 0.0060 [0.0054, 0.0079] | 0.0634 | 0.2498 |

Raw confidence is the native text sequence score. The failure gate sets confidence to zero for 1868/10355 invalid calls (mean raw confidence 0.9806); the dev readout also applies the evaluator's fitted monotone map. The paired SPACE Soft minus GRPO MCB differences are raw -0.2288 [-0.2403, -0.2188], gated -0.0999 [-0.1079, -0.0922], and dev-calibrated +0.0223 [+0.0189, +0.0250]. The paired intervals use the shared full pool and public-group bootstrap.

## C1: eight-sample empirical vote share (128 questions; 120 public groups)

GRPO has 284 failed calls among 1,024 draws. The empirical modal-answer share, with failures retained in the denominator, has top-label Brier 0.2188 [0.1672, 0.2746] and MCB 0.0291 [0.0151, 0.0707]. SPACE Soft minus this empirical MCB is +0.0214 [-0.0284, +0.0682] (interval crosses zero).

A scalar temperature fitted on 128 development rows (120 valid) is T=7.7578. On the same 128 test IDs, native failure-gated MCB is 0.1500 [0.0991, 0.2239]; temperature-scaled MCB is 0.0331 [0.0202, 0.0689]. The native and empirical modal predictions agree on 101/128 IDs.

## Accuracy-matched Figure 4 checkpoints

All 78 configured checkpoints now have native scored rows; 52 nearest-accuracy pairs are saved. The newly added close pair is Gemma SPACE Soft@512 versus GRPO@8192 on 2048 shared OOD questions: accuracy 0.5259 versus 0.4775, absolute gap 0.0483. SPACE-minus-GRPO MCB is raw -0.1703 [-0.2006, -0.1446], gated -0.0362 [-0.0572, -0.0155], and dev +0.0059 [+0.0008, +0.0105]. The paired multicategory Brier difference on 128 shared K=8 questions is +0.3725 [+0.2425, +0.5132].

At the prespecified accuracy gap ≤0.05, the lower/higher/unresolved SPACE MCB counts change from raw 20/2/3 to **21/2/3**, gated 5/16/4 to **6/16/4**, and dev 0/25/0 to **0/26/0**. The added pair favors SPACE on raw and gated MCB and GRPO after the dev map.

## C3: 128-question multicategory Brier ordering

SPACE Soft minus GRPO is -0.0921 [-0.2031, +0.0173] (paired 95% interval; unresolved). The GRPO endpoint Brier is 0.846 in the paper matrix. This is answer-distribution Brier, distinct from top-label CORP MCB.

## Appendix preview only

`calibration_analysis.preview.tex` and `appendix_preview.diff` contain the regenerated LaTeX. Relative to `runs/calibration/appendix.tex`, only the two provenance comments, the close-match count macros, and the Super-CLEVR/Gemma/GRPO table row change:
- `\calCloseMatches`: 25 → 26; `\calMatchedRawLower`: 20 → 21; `\calMatchedGatedLower`: 5 → 6; `\calMatchedDevHigher`: 25 → 26. All other matched-count macros stay the same.
- Table row: `Super-CLEVR & Gemma & GRPO & --- & --- & --- & --- & ---` → `Super-CLEVR & Gemma & GRPO & 0.485 & 0.267 & 0.138 & 0.006 & 0.019` (accuracy, raw MCB, gated MCB, dev MCB, raw DSC).
- The two generated comments point to the new preview config and source report. The paper file remains untouched.

Artifacts: `full_pool_corp.json/csv`, `paired_mcb*.csv`, `accuracy_matched_curves.json`, `accuracy_matched_pairs.csv`, `c1.json/csv`, `c3.json/csv`, `coverage.json`, the copied unchanged 512-question inputs, and the preview/diff. All intervals retain the original analysis scripts’ public-group bootstrap settings (1,000 endpoint, 500 curve, and 2,000 C1 replicates).

Validation: all 47 previously present endpoint metric records and all 77 previously present Figure 4 point metrics are numerically unchanged. One SFT record resolves its identical-SHA source through a copied path. The target adds exactly one endpoint and one plotted point. The five relevant calibration tests pass.

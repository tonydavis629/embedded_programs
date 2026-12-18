# Controls: R1–R6 and R9

Config: `configs/controls/report.json`. All source paths and SHA-256 digests are in this config.

Accuracy is in percent; differences are percentage points with pointwise paired 95% percentile bootstrap intervals. The 10,000 resamples preserve public image/scene groups and pair by question ID. Intervals condition on these trained seeds and checkpoint choices; they do not estimate training-seed uncertainty. Every SPACE control uses answer supervision only. No paper files are changed.

## R1: CUB

| Backbone | Control | Readout | Accuracy | SPACE Soft | Control − original SPACE [95% CI] |
| --- | --- | --- | --- | --- | --- |
| gemma | linear | direct | 73.40 | 75.73 | -2.33 [-3.40, -1.24] |
| gemma | mlp | direct | 60.13 | 75.73 | -15.60 [-16.91, -14.31] |
| qwen | linear | direct | 84.88 | 85.99 | -1.10 [-1.85, -0.35] |
| qwen | mlp | direct | 84.09 | 85.99 | -1.90 [-2.69, -1.10] |

## R2: CUB

| Backbone | Control | Readout | Accuracy | Original SPACE (same readout) | Control − original SPACE [95% CI] |
| --- | --- | --- | --- | --- | --- |
| gemma | random_binary | soft | 68.83 | 75.73 | -6.90 [-8.03, -5.76] |
| gemma | random_binary | commit | 65.27 | 73.40 | -8.13 [-9.30, -6.94] |
| gemma | row_shuffle | soft | 64.29 | 75.73 | -11.44 [-12.69, -10.25] |
| gemma | row_shuffle | commit | 61.53 | 73.40 | -11.87 [-13.15, -10.61] |
| qwen | random_binary | soft | 84.40 | 85.99 | -1.59 [-2.38, -0.81] |
| qwen | random_binary | commit | 83.36 | 85.57 | -2.21 [-3.04, -1.38] |
| qwen | row_shuffle | soft | 83.66 | 85.99 | -2.33 [-3.11, -1.54] |
| qwen | row_shuffle | commit | 82.93 | 85.57 | -2.64 [-3.47, -1.81] |

R1 uses the same frozen feature cache, read layer, fresh trainable 28-query SPACE attention pooling, split, and 40-epoch/215,800-presentation budget. “Linear” and “MLP” describe the species classifier after that pooling, not a globally linear classifier on fixed pooled features. The final epoch is fixed; development accuracy does not select the checkpoint. Classifier optimizer settings are inherited from SPACE rather than tuned per classifier. All 5,794 test images are paired. The initial R1 runs are superseded because log(softmax) with a floor clipped rare-class gradients; the reported replacements use stable log-softmax. The initial Qwen MLP and row-shuffle both got 4,847 images correct by coincidence: they had distinct checkpoints and output files, differed on 803 predictions, and had 277 wins each among 554 discordant correctness outcomes. The independence audit preserves that evidence.

R2 uses the same recipe with either a permutation of the 200 class-table rows or a random 0/100 table preserving each original row’s nonzero count across 312 attributes. This is an answer-trained latent attribute interface, without attribute-label supervision. These controls alone do not establish that the learned attributes have their intended semantics.

## R3: vote@8 and legal vote@8

| Task | Backbone | Method | n | Readout | Accuracy | SPACE Soft | Vote − SPACE Soft [95% CI] |
| --- | --- | --- | --- | --- | --- | --- | --- |
| superclevr | gemma | SFT | 128 | vote8 | 57.81 | 64.84 | -7.03 [-14.40, +0.00] |
| superclevr | gemma | SFT | 128 | legal_vote8 | 57.81 | 64.84 | -7.03 [-14.40, +0.00] |
| superclevr | qwen | GRPO | 128 | vote8 | 53.91 | 64.84 | -10.94 [-17.74, -4.44] |
| superclevr | qwen | GRPO | 128 | legal_vote8 | 53.91 | 64.84 | -10.94 [-17.74, -4.44] |
| superclevr | qwen | SFT | 128 | vote8 | 62.50 | 64.84 | -2.34 [-11.54, +6.82] |
| superclevr | qwen | SFT | 128 | legal_vote8 | 62.50 | 64.84 | -2.34 [-11.54, +6.82] |
| clutrr | gemma | GRPO | 128 | vote8 | 64.06 | 75.78 | -11.72 [-20.31, -3.12] |
| clutrr | gemma | GRPO | 128 | legal_vote8 | 70.31 | 75.78 | -5.47 [-14.06, +2.34] |
| clutrr | gemma | SFT | 128 | vote8 | 72.66 | 75.78 | -3.12 [-10.94, +4.69] |
| clutrr | gemma | SFT | 128 | legal_vote8 | 77.34 | 75.78 | +1.56 [-5.47, +9.38] |
| clutrr | qwen | GRPO | 128 | vote8 | 72.66 | 79.69 | -7.03 [-13.28, -1.56] |
| clutrr | qwen | GRPO | 128 | legal_vote8 | 77.34 | 79.69 | -2.34 [-7.81, +2.34] |
| clutrr | qwen | SFT | 128 | vote8 | 50.78 | 79.69 | -28.91 [-38.28, -20.31] |
| clutrr | qwen | SFT | 128 | legal_vote8 | 56.25 | 79.69 | -23.44 [-32.81, -14.84] |
| superclevr | gemma | SFT | 512 | vote8 | 63.09 | 65.23 | -2.15 [-6.29, +2.07] |
| superclevr | gemma | SFT | 512 | legal_vote8 | 63.09 | 65.23 | -2.15 [-6.29, +2.07] |
| superclevr | qwen | SFT | 512 | vote8 | 64.26 | 67.38 | -3.12 [-7.68, +1.53] |
| superclevr | qwen | SFT | 512 | legal_vote8 | 64.45 | 67.38 | -2.93 [-7.50, +1.73] |
| superclevr | qwen | GRPO | 512 | vote8 | 59.18 | 67.38 | -8.20 [-12.36, -4.08] |
| superclevr | qwen | GRPO | 512 | legal_vote8 | 59.38 | 67.38 | -8.01 [-12.20, -3.89] |
| clutrr | gemma | SFT | 512 | vote8 | 73.63 | 73.83 | -0.20 [-4.49, +4.10] |
| clutrr | gemma | SFT | 512 | legal_vote8 | 75.39 | 73.83 | +1.56 [-2.54, +5.86] |
| clutrr | gemma | GRPO | 512 | vote8 | 69.53 | 73.83 | -4.30 [-8.79, +0.20] |
| clutrr | gemma | GRPO | 512 | legal_vote8 | 74.41 | 73.83 | +0.59 [-3.71, +5.08] |
| clutrr | qwen | GRPO | 512 | vote8 | 72.46 | 80.47 | -8.01 [-11.91, -4.30] |
| clutrr | qwen | GRPO | 512 | legal_vote8 | 77.54 | 80.47 | -2.93 [-6.45, +0.59] |
| superclevr | gemma | GRPO | 128 | vote8 | 47.66 | 64.84 | -17.19 [-24.22, -10.69] |
| superclevr | gemma | GRPO | 128 | legal_vote8 | 49.22 | 64.84 | -15.62 [-22.40, -9.30] |

Each vote uses the first eight frozen draws. Failure is a vote; ties use the earliest draw. The legality filter inspects predicted arguments and public rules only. CLUTRR requires at least one legal binary derivation; Super-CLEVR requires membership in the public skeleton inventory. No legal draws means failure. These are OOD subsets (CLUTRR lengths 5–10, Super-CLEVR test_big), not full-test eight-sample evaluations. All eight task/backbone/method cells have n=128; the six existing n=512 cells are also reported. Qwen CLUTRR SFT and Gemma Super-CLEVR GRPO have no existing n=512 sample set in this analysis. The second source resolves the initially missing Gemma GRPO n=128 cell.

## R4: symmetric ID-validation selection

All three methods selected on the same 128 ID-development questions, with earliest-step tie breaking and a 32768-presentation ceiling. Paired CIs condition on these trained seeds and selections.

| Backbone | Method | Selected presentations | ID-dev | ID test | OOD test | OOD − selected SPACE [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| qwen | SFT | 32768 | 97.66 | 90.99 | 46.97 | -35.71 [-39.47, -31.84] |
| qwen | GRPO | 29832 | 95.31 | 81.08 | 73.12 | -9.56 [-12.83, -6.30] |
| qwen | SPACE | 8192 | 97.66 | 86.49 | 82.69 | +0.00 [+0.00, +0.00] |
| gemma | SFT | 32768 | 98.44 | 83.78 | 72.88 | -0.97 [-4.36, +2.42] |
| gemma | GRPO | 8192 | 92.97 | 78.83 | 66.71 | -7.14 [-10.65, -3.63] |
| gemma | SPACE | 32768 | 97.66 | 89.19 | 73.85 | +0.00 [+0.00, +0.00] |

The individual selection summaries also contain paired changes relative to each method’s fixed final checkpoint, full saved-checkpoint inventories, the frozen development choice, and the scored test artifacts. The ID and OOD test sets contain 222 and 826 questions respectively.

## R5: base-model WikiText perplexity

| Backbone | Split | Perplexity | 95% paragraph-bootstrap CI | Scored tokens |
| --- | --- | --- | --- | --- |
| qwen | validation | 10.96 | [10.13, 11.90] | 21061 |
| qwen | test | 12.75 | [11.53, 14.11] | 24109 |
| gemma | validation | 83.55 | [74.25, 94.50] | 20776 |
| gemma | test | 102.12 | [88.07, 119.21] | 23888 |

The existing protocol selects the first 128 qualifying paragraphs per split, starts fresh paragraph contexts, caps length at 512, and computes token-weighted perplexity. These are base-model PPL intervals. A paired difference against the older adapter PPL cannot be recovered from its aggregate-only output; the new per-paragraph NLLs are saved.

## R6: sampled-adapter collapse

| Backbone | Length | n | Accuracy | Sibling targets | All-test replay disagreements | Soft − Commit [95% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| qwen | 2 | 38 | 0.00 | 0 | 0 | +0.00 [+0.00, +0.00] |
| qwen | 3 | 107 | 28.97 | 31 | 0 | +0.00 [+0.00, +0.00] |
| gemma | 2 | 38 | 0.00 | 0 | 0 | +0.00 [+0.00, +0.00] |
| gemma | 3 | 107 | 28.04 | 31 | 0 | +0.00 [+0.00, +0.00] |

Both sampled adapters predict only brother/sister. There are no sibling targets at length 2 (0/38), versus 31/107 at length 3. Replaying saved beliefs reproduces all 1,048 predictions for each backbone; this is collapse with a changing target mix, not a scoring bug. Keep the existing table entries. The Qwen table averages two seeds; the saved-belief replay diagnoses the available seed-0 dump.

## R9: reduced-budget lexical-prior ablation

Qwen, seed 0, 2,048 answer-only presentations. Remove the fixed lexical cosine/type/mention pointer biases, postfix prior, synonym file, and coverage loss. Retain learned pointer/value corrections, learned ordinal weights over canonical-name mention features, and the canonical-name skeleton-arity mask. This tests the removed bundle, not the absence of all domain priors. Use the fixed final checkpoint and 512 public-ID/template-stratified questions per split, paired with the archived same-budget prior-equipped run.

| Split | Readout | n | Accuracy | Same-budget SPACE Soft | Ablation − SPACE Soft [95% CI] |
| --- | --- | --- | --- | --- | --- |
| test_small | soft | 512 | 17.58 | 65.62 | -48.05 [-52.79, -43.28] |
| test_small | commit | 512 | 18.16 | 65.62 | -47.46 [-52.22, -42.58] |
| test_big | soft | 512 | 11.33 | 62.30 | -50.98 [-55.90, -45.88] |
| test_big | commit | 512 | 11.91 | 62.30 | -50.39 [-55.35, -45.29] |

Training completed all 256 updates and 2,048 presentations. Losses and gradients were finite; mean loss over the first/last 64 updates was 47.70/44.98. Last-quarter training answer-mass coverage was 35.55%. Median last-quarter gradient norms were {'trunk': 0.04799340034065169, 'program': 2.071716639624661, 'parts': 3.0898438917465785e-08}. These are training diagnostics, not held-out metrics. The run preserves the declared recipe and reports its failure to learn well at this budget.

R1 output: `records/cub/gemma/controls/linear_head/summary.json`, `records/cub/gemma/controls/mlp_head/summary.json`, `records/cub/qwen/controls/linear_head/summary.json`, `records/cub/qwen/controls/mlp_head/summary.json`.

R2 output: `records/cub/gemma/controls/random_table/summary.json`, `records/cub/gemma/controls/shuffled_table/summary.json`, `records/cub/qwen/controls/random_table/summary.json`, `records/cub/qwen/controls/shuffled_table/summary.json`.

R3 output: `records/controls/vote/summary.json`, `records/controls/vote_superclevr_gemma_grpo/summary.json`.

R4 output: `records/clutrr/controls/id_selected_pairs/summary.json`.

R5 output: `records/shared/language_baseline_qwen/summary.json`, `records/shared/language_baseline_gemma/summary.json`.

R6 output: `records/clutrr/controls/grpo_replay_diagnosis/summary.json`.

Independence output: `records/controls/r1_r2_independence/summary.json`.

Supervision output: `records/controls/supervision_receipt/summary.json`.

R9 output: `runs/superclevr/qwen/controls/no_lexical_prior_eval/paired_results.json`.

R9_diagnostics output: `records/superclevr/qwen/controls/no_lexical_prior_training/summary.json`.

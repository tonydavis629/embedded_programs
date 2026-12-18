## C1: text answer-frequency confidence and dev-fitted temperature (2026-09-23)

Config: `configs/calibration/vote_and_temperature.json`; full numbers, 95% group-bootstrap intervals and SHA-verified sources: `records/calibration/vote_and_temperature/c1.json` and `c1.csv`.
K=8 empirical confidence is the frequency of the modal valid answer among all eight draws; failures stay in the denominator, and all-failure forecasts receive confidence zero. CORP applies to correctness of that modal answer. Temperature scaling is a separate native-score diagnostic: one T fits the logit of native text confidence on development valid calls, with invalid calls gated to zero. It does not change decoder sampling or the K=8 empirical distribution. All results below use the same 128 test questions, and intervals resample public groups (2,000 replicates).

| Cell | Empirical top-label Brier | Empirical MCB [95% CI] | Dev T | Native T-scaled top-label Brier | Native T-scaled MCB [95% CI] |
|---|---:|---:|---:|---:|---:|
| clutrr_gemma_GRPO | 0.117 | 0.026 [0.014, 0.056] | 3.308 | 0.083 | 0.006 [0.004, 0.030] |
| clutrr_gemma_SFT | 0.112 | 0.025 [0.011, 0.053] | 2.557 | 0.086 | 0.015 [0.004, 0.036] |
| clutrr_qwen_GRPO | 0.122 | 0.022 [0.011, 0.048] | 1.475 | 0.101 | 0.019 [0.006, 0.050] |
| clutrr_qwen_SFT | 0.157 | 0.028 [0.013, 0.056] | 2.838 | 0.148 | 0.032 [0.015, 0.073] |
| cub_gemma_SFT | 0.212 | 0.029 [0.016, 0.066] | 100.000 | 0.235 | 0.012 [0.005, 0.039] |
| cub_qwen_SFT | 0.233 | 0.037 [0.020, 0.079] | 100.000 | 0.239 | 0.010 [0.005, 0.038] |
| gsm8k_gemma_GRPO | 0.106 | 0.009 [0.007, 0.028] | 2.718 | 0.156 | 0.029 [0.017, 0.060] |
| gsm8k_gemma_SFT | 0.169 | 0.049 [0.029, 0.086] | 3.251 | 0.237 | 0.102 [0.076, 0.155] |
| gsm8k_qwen_GRPO | 0.099 | 0.016 [0.007, 0.042] | 1.772 | 0.133 | 0.011 [0.005, 0.036] |
| gsm8k_qwen_SFT | 0.141 | 0.027 [0.014, 0.057] | 4.267 | 0.220 | 0.112 [0.083, 0.158] |
| sat_gemma_GRPO | 0.096 | 0.066 [0.034, 0.109] | 2.250 | 0.030 | 0.006 [0.005, 0.021] |
| sat_gemma_SFT | 0.054 | 0.009 [0.008, 0.028] | 2.809 | 0.013 | 0.008 [0.006, 0.018] |
| sat_qwen_GRPO | 0.018 | 0.007 [0.003, 0.023] | 3.017 | 0.029 | 0.021 [0.017, 0.025] |
| sat_qwen_SFT | 0.030 | 0.019 [0.012, 0.034] | 3.328 | 0.014 | 0.008 [0.007, 0.019] |
| superclevr_gemma_SFT | 0.165 | 0.019 [0.011, 0.046] | 1.431 | 0.173 | 0.031 [0.014, 0.064] |
| superclevr_qwen_GRPO | 0.354 | 0.119 [0.074, 0.188] | 6.061 | 0.240 | 0.021 [0.011, 0.052] |
| superclevr_qwen_SFT | 0.144 | 0.024 [0.012, 0.051] | 1.407 | 0.154 | 0.017 [0.007, 0.050] |

Coverage: 17 cells; missing: superclevr_gemma_GRPO. The CUB T optimum reaches the declared upper bound; it should be read as a limited scalar-map fit, not as model temperature recalibration.

## C3: paired multiclass Brier interval ordering (2026-09-23)

Config as above; exact values and provenance: `records/calibration/vote_and_temperature/c3.json` and `c3.csv`. Differences are SPACE Soft minus the named text arm; negative excludes-zero intervals favor Soft. K=8 throughout; 128-question intervals use 10,000 public-group bootstrap replicates from the paper matrix, and 512-question intervals use the separate extension. The six 512-question cells are an exploratory subset, not full matrix coverage.

| n | Dataset | Backbone | Comparator | Soft − text [95% CI] | Ordering |
|---:|---|---|---|---:|---|
| 128 | clutrr | gemma | GRPO | -0.206 [-0.360, -0.060] | Soft lower |
| 128 | clutrr | gemma | SFT | -0.060 [-0.199, +0.076] | unresolved |
| 128 | clutrr | qwen | GRPO | -0.094 [-0.193, +0.003] | unresolved |
| 128 | clutrr | qwen | SFT | -0.491 [-0.649, -0.338] | Soft lower |
| 128 | cub | gemma | SFT | -0.330 [-0.477, -0.191] | Soft lower |
| 128 | cub | qwen | SFT | -0.422 [-0.554, -0.288] | Soft lower |
| 128 | gsm8k | gemma | GRPO | +0.741 [+0.635, +0.838] | Soft higher |
| 128 | gsm8k | gemma | SFT | +0.583 [+0.513, +0.652] | Soft higher |
| 128 | gsm8k | qwen | GRPO | +0.841 [+0.762, +0.914] | Soft higher |
| 128 | gsm8k | qwen | SFT | +0.597 [+0.525, +0.667] | Soft higher |
| 128 | sat | gemma | GRPO | +0.678 [+0.476, +0.884] | Soft higher |
| 128 | sat | gemma | SFT | +0.753 [+0.560, +0.945] | Soft higher |
| 128 | sat | qwen | GRPO | +0.989 [+0.807, +1.170] | Soft higher |
| 128 | sat | qwen | SFT | +0.961 [+0.793, +1.132] | Soft higher |
| 128 | superclevr | gemma | SFT | +0.053 [-0.046, +0.154] | unresolved |
| 128 | superclevr | qwen | GRPO | -0.132 [-0.271, +0.008] | unresolved |
| 128 | superclevr | qwen | SFT | +0.061 [-0.022, +0.145] | unresolved |
| 512 | clutrr | gemma | GRPO | -0.079 [-0.158, -0.001] | Soft lower |
| 512 | clutrr | gemma | SFT | -0.031 [-0.107, +0.045] | unresolved |
| 512 | clutrr | qwen | GRPO | -0.114 [-0.179, -0.049] | Soft lower |
| 512 | superclevr | gemma | SFT | +0.104 [+0.056, +0.152] | Soft higher |
| 512 | superclevr | qwen | GRPO | -0.077 [-0.156, +0.000] | unresolved |
| 512 | superclevr | qwen | SFT | +0.045 [+0.005, +0.086] | Soft higher |

## C2: unnormalized SPACE mass, Super-CLEVR completed (2026-09-23)

Config: `configs/calibration/failure_mass_pruned.json`; full values and SHA provenance: `records/calibration/vote_and_temperature/c2.json` and `c2.csv`. These saved Super-CLEVR laws already retain all pruned mass as a failure class, so no GPU replay or renormalization was needed. Brier is multicategory; MCB is CORP top-label correctness for the originally emitted answer, with its unconditional mass as confidence. Group-bootstrap intervals use 2,000 draws.

| Backbone | Questions | Multicategory Brier [95% CI] | Top-label MCB [95% CI] | Mean failure mass |
|---|---:|---:|---:|---:|
| qwen | 128 | 0.693 [0.571, 0.807] | 0.040 [0.028, 0.074] | 0.234 |
| qwen | 512 | 0.653 [0.591, 0.714] | 0.042 [0.030, 0.062] | 0.213 |
| gemma | 128 | 0.754 [0.634, 0.878] | 0.051 [0.032, 0.092] | 0.291 |
| gemma | 512 | 0.722 [0.659, 0.785] | 0.045 [0.032, 0.065] | 0.275 |

CUB has no legal/pruned-mass normalizer.

### C1 paired diagnostic: SPACE Soft minus empirical text MCB

These are paired 95% group-bootstrap intervals on the same 128 questions. Negative values favor SPACE on top-label miscalibration. The text confidence is a noisy K=8 frequency and the intervals condition on the eight saved draws, so this is not a latent-law calibration ranking. The native temperature fit uses different single-call predictions and is not the empirical K=8 method.

| Cell | MCB difference [95% CI] | Ordering |
|---|---:|---|
| clutrr_gemma_GRPO | +0.035 [-0.000, +0.079] | unresolved |
| clutrr_gemma_SFT | +0.035 [+0.002, +0.086] | SPACE higher |
| clutrr_qwen_GRPO | +0.032 [+0.001, +0.076] | SPACE higher |
| clutrr_qwen_SFT | +0.027 [-0.011, +0.077] | unresolved |
| cub_gemma_SFT | -0.003 [-0.034, +0.034] | unresolved |
| cub_qwen_SFT | -0.003 [-0.043, +0.035] | unresolved |
| gsm8k_gemma_GRPO | -0.003 [-0.022, +0.001] | unresolved |
| gsm8k_gemma_SFT | -0.043 [-0.080, -0.022] | SPACE lower |
| gsm8k_qwen_GRPO | -0.010 [-0.036, -0.000] | SPACE lower |
| gsm8k_qwen_SFT | -0.021 [-0.051, -0.007] | SPACE lower |
| sat_gemma_GRPO | +0.202 [+0.112, +0.300] | SPACE higher |
| sat_gemma_SFT | +0.259 [+0.171, +0.353] | SPACE higher |
| sat_qwen_GRPO | +0.261 [+0.175, +0.356] | SPACE higher |
| sat_qwen_SFT | +0.249 [+0.165, +0.345] | SPACE higher |
| superclevr_gemma_SFT | +0.032 [-0.004, +0.073] | unresolved |
| superclevr_qwen_GRPO | -0.080 [-0.148, -0.014] | SPACE lower |
| superclevr_qwen_SFT | +0.016 [-0.013, +0.052] | unresolved |

Validation: the 128-question Super-CLEVR Brier means reproduce the paper-matrix exact-law means byte-for-byte (Qwen 0.692576644679181; Gemma 0.7539156000808223).

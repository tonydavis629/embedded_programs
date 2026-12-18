# CUB reader LoRA retrain

Full live backbone → learned category reader → fixed compiled bird identifier. Only training species answers supervise the reader and LoRA. Test predictions are frozen before `score_frozen`; checkpoint selection uses validation Soft accuracy.

| Model / checkpoint | Presentations | Dev Soft | Dev Commit | Test Soft | Test Commit |
|---|---:|---:|---:|---:|---:|
| qwen / epoch 1 (fixed) | 5,395 | 0.2604 | 0.2688 | 0.2855 | 0.2508 |
| qwen / epoch 5 (fixed) | 26,975 | 0.7746 | 0.7613 | 0.7648 | 0.7565 |
| qwen / epoch 10 (fixed) | 53,950 | 0.8197 | 0.8030 | 0.8310 | 0.8224 |
| qwen / epoch 20 (fixed) | 107,900 | 0.8698 | 0.8698 | 0.8630 | 0.8609 |
| qwen / epoch 40 (fixed) | 215,800 | 0.8715 | 0.8731 | 0.8657 | 0.8642 |
| qwen / epoch 25 (dev-selected) | 134,875 | 0.8715 | 0.8631 | 0.8643 | 0.8637 |
| gemma / epoch 1 (fixed) | 5,395 | 0.0534 | 0.0367 | 0.0520 | 0.0461 |
| gemma / epoch 5 (fixed) | 26,975 | 0.6277 | 0.6027 | 0.6301 | 0.6080 |
| gemma / epoch 10 (fixed) | 53,950 | 0.7529 | 0.7245 | 0.7404 | 0.7223 |
| gemma / epoch 20 (fixed) | 107,900 | 0.8097 | 0.8047 | 0.8058 | 0.7986 |
| gemma / epoch 40 (fixed) | 215,800 | 0.8013 | 0.8013 | 0.8172 | 0.8086 |
| gemma / epoch 18 (dev-selected) | 97,110 | 0.8164 | 0.8047 | 0.8029 | 0.7936 |

Paired accuracy differences in percentage points. The fixed checkpoints were declared before training; the development-selected checkpoint is separately marked. Intervals condition on this fitted seed and do not quantify seed variability.

| Model / checkpoint | Pool | Comparison | Difference (pp) | 95% CI (pp) |
|---|---|---|---:|---:|
| qwen / epoch 1 (fixed) | validation | soft − frozen_soft | -60.27 | [-64.61, -55.93] |
| qwen / epoch 1 (fixed) | validation | soft − SFT | -19.03 | [-24.21, -13.69] |
| qwen / epoch 1 (fixed) | validation | commit − frozen_commit | -58.76 | [-63.11, -54.26] |
| qwen / epoch 1 (fixed) | validation | commit − SFT | -18.20 | [-23.21, -13.36] |
| qwen / epoch 1 (fixed) | test | soft − frozen_soft | -57.44 | [-58.85, -56.01] |
| qwen / epoch 1 (fixed) | test | soft − SFT | -15.43 | [-17.12, -13.77] |
| qwen / epoch 1 (fixed) | test | commit − frozen_commit | -60.49 | [-61.86, -59.08] |
| qwen / epoch 1 (fixed) | test | commit − SFT | -18.90 | [-20.45, -17.33] |
| qwen / epoch 5 (fixed) | validation | soft − frozen_soft | -8.85 | [-12.02, -5.84] |
| qwen / epoch 5 (fixed) | validation | soft − SFT | +32.39 | [+27.88, +36.89] |
| qwen / epoch 5 (fixed) | validation | commit − frozen_commit | -9.52 | [-12.85, -6.18] |
| qwen / epoch 5 (fixed) | validation | commit − SFT | +31.05 | [+26.71, +35.56] |
| qwen / epoch 5 (fixed) | test | soft − frozen_soft | -9.51 | [-10.53, -8.47] |
| qwen / epoch 5 (fixed) | test | soft − SFT | +32.50 | [+31.05, +33.97] |
| qwen / epoch 5 (fixed) | test | commit − frozen_commit | -9.92 | [-10.98, -8.85] |
| qwen / epoch 5 (fixed) | test | commit − SFT | +31.67 | [+30.24, +33.12] |
| qwen / epoch 10 (fixed) | validation | soft − frozen_soft | -4.34 | [-7.01, -1.84] |
| qwen / epoch 10 (fixed) | validation | soft − SFT | +36.89 | [+32.55, +41.24] |
| qwen / epoch 10 (fixed) | validation | commit − frozen_commit | -5.34 | [-8.01, -2.67] |
| qwen / epoch 10 (fixed) | validation | commit − SFT | +35.23 | [+31.05, +39.40] |
| qwen / epoch 10 (fixed) | test | soft − frozen_soft | -2.88 | [-3.75, -2.00] |
| qwen / epoch 10 (fixed) | test | soft − SFT | +39.13 | [+37.73, +40.54] |
| qwen / epoch 10 (fixed) | test | commit − frozen_commit | -3.33 | [-4.26, -2.40] |
| qwen / epoch 10 (fixed) | test | commit − SFT | +38.26 | [+36.83, +39.68] |
| qwen / epoch 20 (fixed) | validation | soft − frozen_soft | +0.67 | [-1.50, +2.67] |
| qwen / epoch 20 (fixed) | validation | soft − SFT | +41.90 | [+37.73, +46.08] |
| qwen / epoch 20 (fixed) | validation | commit − frozen_commit | +1.34 | [-1.00, +3.67] |
| qwen / epoch 20 (fixed) | validation | commit − SFT | +41.90 | [+37.73, +46.08] |
| qwen / epoch 20 (fixed) | test | soft − frozen_soft | +0.31 | [-0.45, +1.09] |
| qwen / epoch 20 (fixed) | test | soft − SFT | +42.32 | [+40.94, +43.72] |
| qwen / epoch 20 (fixed) | test | commit − frozen_commit | +0.52 | [-0.29, +1.33] |
| qwen / epoch 20 (fixed) | test | commit − SFT | +42.11 | [+40.75, +43.53] |
| qwen / epoch 40 (fixed) | validation | soft − frozen_soft | +0.83 | [-1.17, +2.84] |
| qwen / epoch 40 (fixed) | validation | soft − SFT | +42.07 | [+37.90, +46.24] |
| qwen / epoch 40 (fixed) | validation | commit − frozen_commit | +1.67 | [-0.33, +3.84] |
| qwen / epoch 40 (fixed) | validation | commit − SFT | +42.24 | [+38.23, +46.24] |
| qwen / epoch 40 (fixed) | test | soft − frozen_soft | +0.59 | [-0.17, +1.35] |
| qwen / epoch 40 (fixed) | test | soft − SFT | +42.60 | [+41.20, +43.99] |
| qwen / epoch 40 (fixed) | test | commit − frozen_commit | +0.85 | [+0.03, +1.66] |
| qwen / epoch 40 (fixed) | test | commit − SFT | +42.44 | [+41.04, +43.84] |
| qwen / epoch 25 (dev-selected) | validation | soft − frozen_soft | +0.83 | [-1.17, +2.84] |
| qwen / epoch 25 (dev-selected) | validation | soft − SFT | +42.07 | [+37.90, +46.24] |
| qwen / epoch 25 (dev-selected) | validation | commit − frozen_commit | +0.67 | [-1.67, +3.01] |
| qwen / epoch 25 (dev-selected) | validation | commit − SFT | +41.24 | [+37.06, +45.41] |
| qwen / epoch 25 (dev-selected) | test | soft − frozen_soft | +0.45 | [-0.33, +1.21] |
| qwen / epoch 25 (dev-selected) | test | soft − SFT | +42.46 | [+41.06, +43.86] |
| qwen / epoch 25 (dev-selected) | test | commit − frozen_commit | +0.79 | [+0.00, +1.61] |
| qwen / epoch 25 (dev-selected) | test | commit − SFT | +42.39 | [+40.99, +43.79] |
| gemma / epoch 1 (fixed) | validation | soft − frozen_soft | -72.62 | [-76.29, -68.61] |
| gemma / epoch 1 (fixed) | validation | soft − SFT | -38.56 | [-42.90, -34.22] |
| gemma / epoch 1 (fixed) | validation | commit − frozen_commit | -72.12 | [-75.79, -68.28] |
| gemma / epoch 1 (fixed) | validation | commit − SFT | -40.23 | [-44.41, -36.06] |
| gemma / epoch 1 (fixed) | test | soft − frozen_soft | -70.54 | [-71.76, -69.28] |
| gemma / epoch 1 (fixed) | test | soft − SFT | -36.61 | [-38.00, -35.19] |
| gemma / epoch 1 (fixed) | test | commit − frozen_commit | -68.80 | [-69.99, -67.55] |
| gemma / epoch 1 (fixed) | test | commit − SFT | -37.19 | [-38.54, -35.85] |
| gemma / epoch 5 (fixed) | validation | soft − frozen_soft | -15.19 | [-18.86, -11.52] |
| gemma / epoch 5 (fixed) | validation | soft − SFT | +18.86 | [+14.19, +23.37] |
| gemma / epoch 5 (fixed) | validation | commit − frozen_commit | -15.53 | [-19.37, -11.85] |
| gemma / epoch 5 (fixed) | validation | commit − SFT | +16.36 | [+11.69, +21.04] |
| gemma / epoch 5 (fixed) | test | soft − frozen_soft | -12.72 | [-13.98, -11.43] |
| gemma / epoch 5 (fixed) | test | soft − SFT | +21.21 | [+19.73, +22.68] |
| gemma / epoch 5 (fixed) | test | commit − frozen_commit | -12.60 | [-13.89, -11.25] |
| gemma / epoch 5 (fixed) | test | commit − SFT | +19.00 | [+17.50, +20.45] |
| gemma / epoch 10 (fixed) | validation | soft − frozen_soft | -2.67 | [-6.18, +0.83] |
| gemma / epoch 10 (fixed) | validation | soft − SFT | +31.39 | [+26.88, +35.89] |
| gemma / epoch 10 (fixed) | validation | commit − frozen_commit | -3.34 | [-7.01, +0.33] |
| gemma / epoch 10 (fixed) | validation | commit − SFT | +28.55 | [+23.87, +33.06] |
| gemma / epoch 10 (fixed) | test | soft − frozen_soft | -1.69 | [-2.83, -0.55] |
| gemma / epoch 10 (fixed) | test | soft − SFT | +32.24 | [+30.81, +33.67] |
| gemma / epoch 10 (fixed) | test | commit − frozen_commit | -1.17 | [-2.35, -0.02] |
| gemma / epoch 10 (fixed) | test | commit − SFT | +30.43 | [+28.94, +31.90] |
| gemma / epoch 20 (fixed) | validation | soft − frozen_soft | +3.01 | [+0.00, +6.01] |
| gemma / epoch 20 (fixed) | validation | soft − SFT | +37.06 | [+32.39, +41.74] |
| gemma / epoch 20 (fixed) | validation | commit − frozen_commit | +4.67 | [+1.50, +7.85] |
| gemma / epoch 20 (fixed) | validation | commit − SFT | +36.56 | [+31.89, +41.07] |
| gemma / epoch 20 (fixed) | test | soft − frozen_soft | +4.85 | [+3.85, +5.89] |
| gemma / epoch 20 (fixed) | test | soft − SFT | +38.78 | [+37.38, +40.18] |
| gemma / epoch 20 (fixed) | test | commit − frozen_commit | +6.45 | [+5.40, +7.54] |
| gemma / epoch 20 (fixed) | test | commit − SFT | +38.06 | [+36.66, +39.45] |
| gemma / epoch 40 (fixed) | validation | soft − frozen_soft | +2.17 | [-0.83, +5.18] |
| gemma / epoch 40 (fixed) | validation | soft − SFT | +36.23 | [+31.72, +40.73] |
| gemma / epoch 40 (fixed) | validation | commit − frozen_commit | +4.34 | [+1.34, +7.35] |
| gemma / epoch 40 (fixed) | validation | commit − SFT | +36.23 | [+31.72, +40.73] |
| gemma / epoch 40 (fixed) | test | soft − frozen_soft | +5.99 | [+4.97, +7.01] |
| gemma / epoch 40 (fixed) | test | soft − SFT | +39.92 | [+38.56, +41.28] |
| gemma / epoch 40 (fixed) | test | commit − frozen_commit | +7.46 | [+6.40, +8.49] |
| gemma / epoch 40 (fixed) | test | commit − SFT | +39.06 | [+37.68, +40.46] |
| gemma / epoch 18 (dev-selected) | validation | soft − frozen_soft | +3.67 | [+0.83, +6.68] |
| gemma / epoch 18 (dev-selected) | validation | soft − SFT | +37.73 | [+33.06, +42.40] |
| gemma / epoch 18 (dev-selected) | validation | commit − frozen_commit | +4.67 | [+1.50, +8.01] |
| gemma / epoch 18 (dev-selected) | validation | commit − SFT | +36.56 | [+31.89, +41.24] |
| gemma / epoch 18 (dev-selected) | test | soft − frozen_soft | +4.56 | [+3.52, +5.59] |
| gemma / epoch 18 (dev-selected) | test | soft − SFT | +38.49 | [+37.07, +39.90] |
| gemma / epoch 18 (dev-selected) | test | commit − frozen_commit | +5.95 | [+4.88, +7.04] |
| gemma / epoch 18 (dev-selected) | test | commit − SFT | +37.56 | [+36.16, +38.97] |

Training configs and exact baseline record hashes are included in `results.json` and the timestamped report config. Attention visualizations and part-hit diagnostics use only the final fixed checkpoint, without selecting examples by attention quality.

Both runs used the full prescribed budget unless marked below-budget in `results.json`. Tests: 46 CUB and frozen-feature/readout checks passed, plus real-backbone preflights. The first original 16-image extraction batch matched the historical cache and zero-LoRA live features bit-for-bit for both backbones. Tiny training-image checks reached 100% accuracy; nonzero LoRA gradients, changed LoRA parameters and changed residuals were measured. The frozen trainer and paper files were not edited.

Attention renderer: the completed `data/20260925_135236_cub_attention_debug/` fix, with corrected half-cell keypoint coordinates and whole-grid cross-image pairing. Part-hit values are diagnostic only; the figures contain panel (a) only.

| Model | Untrained part-hit | Trained part-hit | Shuffled-category floor | Cross-image floor |
|---|---:|---:|---:|---:|
| qwen | 0.1038 | 0.2210 | 0.1109 | 0.1558 |
| gemma | 0.1066 | 0.1705 | 0.1048 | 0.1357 |

[qwen attention PNG](records/figures/cub_attention_reader_lora/fig_cub_attention.png) · [PDF](records/figures/cub_attention_reader_lora/fig_cub_attention.pdf) · [diagnostics](records/figures/cub_attention_reader_lora/diagnostics.json)


[gemma attention PNG](runs/cub/gemma/space/attention/fig_cub_attention.png) · [PDF](runs/cub/gemma/space/attention/fig_cub_attention.pdf) · [diagnostics](runs/cub/gemma/space/attention/diagnostics.json)


Run artifacts: `runs/20260925_143000_cub_lora`.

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

Training configs and exact baseline record hashes are included in `results.json` and the timestamped report config. Attention visualizations and part-hit diagnostics use only the final fixed checkpoint, without selecting examples by attention quality.

[Attention diagnosis and diagnostic floors](attention_diagnosis.md) · [Attention panel](records/figures/cub_attention_reader_lora/fig_cub_attention_maps.png)

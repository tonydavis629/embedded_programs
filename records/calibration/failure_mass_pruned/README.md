## C2 final: CORP top label includes the failure class (2026-09-23)

This **supersedes the C2 CORP columns above**, which held the originally emitted answer fixed. The multicategory Brier values are unchanged. Config: `configs/calibration/failure_mass_pruned.json`; complete values, fixed-answer secondary diagnostic, paired differences, 95% cluster-bootstrap intervals and SHA provenance: `records/calibration/failure_mass_pruned/c2.json` and `c2.csv`. The primary CORP top label is the argmax over all answer classes **and failure/abstain**; an abstention is incorrect. This is the standard full-law top-label convention. Its top-label accuracy is therefore distinct from published emitted-answer accuracy. Super-CLEVR laws already include pruned mass as failure; CLUTRR legal mass was re-exported and not renormalized. CUB has no such mass.

| Task | Backbone | Readout | n | Multicategory Brier [95% CI] | Full-law top-label MCB [95% CI] | Fixed-answer MCB | Failure top / n | Mean failure mass |
|---|---|---|---:|---:|---:|---:|---:|---:|
| clutrr | gemma | Commit | 128 | 1.650 [1.547, 1.740] | 0.738 [0.659, 0.817] | 0.266 | 118/128 | 0.872 |
| clutrr | gemma | Commit | 512 | 1.668 [1.624, 1.714] | 0.755 [0.713, 0.795] | 0.281 | 469/512 | 0.863 |
| clutrr | gemma | Soft | 128 | 1.667 [1.573, 1.753] | 0.770 [0.697, 0.839] | 0.440 | 121/128 | 0.884 |
| clutrr | gemma | Soft | 512 | 1.676 [1.632, 1.721] | 0.766 [0.726, 0.803] | 0.424 | 474/512 | 0.870 |
| clutrr | qwen | Commit | 128 | 1.574 [1.470, 1.665] | 0.707 [0.628, 0.785] | 0.378 | 118/128 | 0.853 |
| clutrr | qwen | Commit | 512 | 1.619 [1.572, 1.664] | 0.732 [0.690, 0.772] | 0.378 | 472/512 | 0.862 |
| clutrr | qwen | Soft | 128 | 1.582 [1.481, 1.669] | 0.731 [0.657, 0.800] | 0.482 | 121/128 | 0.858 |
| clutrr | qwen | Soft | 512 | 1.619 [1.574, 1.666] | 0.739 [0.700, 0.777] | 0.489 | 477/512 | 0.865 |
| superclevr | gemma | Commit | 128 | 0.922 [0.756, 1.079] | 0.212 [0.143, 0.291] | 0.092 | 24/128 | 0.188 |
| superclevr | gemma | Commit | 512 | 0.883 [0.799, 0.963] | 0.195 [0.160, 0.232] | 0.087 | 89/512 | 0.174 |
| superclevr | gemma | Soft | 128 | 0.754 [0.634, 0.878] | 0.094 [0.059, 0.149] | 0.051 | 31/128 | 0.291 |
| superclevr | gemma | Soft | 512 | 0.722 [0.659, 0.785] | 0.077 [0.059, 0.103] | 0.045 | 122/512 | 0.275 |
| superclevr | qwen | Commit | 128 | 0.875 [0.702, 1.048] | 0.191 [0.123, 0.274] | 0.094 | 20/128 | 0.156 |
| superclevr | qwen | Commit | 512 | 0.805 [0.716, 0.891] | 0.162 [0.128, 0.198] | 0.079 | 73/512 | 0.143 |
| superclevr | qwen | Soft | 128 | 0.693 [0.571, 0.807] | 0.075 [0.049, 0.123] | 0.040 | 27/128 | 0.234 |
| superclevr | qwen | Soft | 512 | 0.653 [0.591, 0.714] | 0.055 [0.040, 0.078] | 0.042 | 95/512 | 0.213 |

CLUTRR replay used the same frozen checkpoint on 512 public IDs but a different inference batch grouping. Compared with the archived conditional laws, changed predictions were Qwen Soft 1/512, Commit 2/512; Gemma Soft 3/512, Commit 3/512. On the original 128, Soft changed 0 for both backbones, and Gemma Commit changed 1. The paired unnormalized-minus-conditional differences use the **same replay** and isolate mass treatment. For CLUTRR Soft at n=128, the Brier increase is Qwen +1.214 [1.085, 1.345], Gemma +1.241 [1.105, 1.378].


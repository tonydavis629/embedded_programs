# CLUTRR C2 legal-event correction

Config: `configs/calibration/failure_mass.json` (snapshot: `config_snapshot.json`). No files under `paper/` were edited.

The prior Catalan-average mass is the probability that a uniformly sampled binary bracketing is legal. The requested failure event is different: after drawing one edge-label assignment from the product of the model's edge beliefs, failure occurs only if **no** binary bracketing gives a fully legal derivation. `gold_control.json` tests both definitions on the 512 selected reference-edge assignments. The old definition gives mean failure 0.8202 [0.7988, 0.8413]; the correct no-legal event occurs 0/512 times. Thus all earlier CLUTRR C2 rows are superseded. Super-CLEVR C2 is unchanged.

`scripts/controls/failure_mass_union.py` uses SHA-verified, label-free edge-belief exports from the GPU jobs. It enumerates edge assignments in descending product probability, checks existential legality with a bitset chart, and stops only when the total unvisited probability is at most 1e-7. The remaining probability certifies an interval for each legal-event probability. Within each legal assignment, it divides weight uniformly among that assignment's legal derivations, then conditions the edge-assignment law on legality. It scores the resulting failure-inclusive laws on the same 128 and 512 questions with paired bootstrap intervals. No result is inferred from the gold control for model beliefs.

This union-event law differs from Equation 3's derivation-weighted normalization: Equation 3 counts an assignment once **per legal derivation**, while the requested legal event counts it once **if at least one derivation exists**. Their supports agree, but their normalizers and sometimes their conditional answer probabilities do not. Six of the 512 reference-edge chains admit more than one answer across legal bracketings, so the answer convention must be stated. The corrected C2 analysis uses the requested edge-assignment event throughout.

## Corrected results

Gold-edge control: 0/512 assignments have no legal derivation. The old Catalan-averaged failure mean is 0.8202; the corrected gold failure mean is 0.

| Backbone | Readout | Questions | Failure mass, 95% CI | Multiclass Brier, 95% CI | Top-label MCB, 95% CI | Failure top-label count |
|---|---|---:|---:|---:|---:|---:|
| qwen | Soft | 128 | 0.316 [0.243, 0.390] | 0.701 [0.549, 0.857] | 0.118 [0.073, 0.182] | 37 |
| qwen | Soft | 512 | 0.329 [0.291, 0.368] | 0.737 [0.658, 0.817] | 0.125 [0.099, 0.158] | 158 |
| qwen | Commit | 128 | 0.289 [0.211, 0.367] | 0.719 [0.562, 0.875] | 0.129 [0.079, 0.198] | 37 |
| qwen | Commit | 512 | 0.307 [0.268, 0.350] | 0.764 [0.679, 0.849] | 0.146 [0.117, 0.181] | 157 |
| gemma | Soft | 128 | 0.372 [0.298, 0.447] | 0.865 [0.710, 1.016] | 0.173 [0.118, 0.254] | 44 |
| gemma | Soft | 512 | 0.379 [0.341, 0.417] | 0.895 [0.814, 0.977] | 0.182 [0.148, 0.220] | 184 |
| gemma | Commit | 128 | 0.328 [0.250, 0.406] | 0.938 [0.781, 1.094] | 0.220 [0.153, 0.308] | 42 |
| gemma | Commit | 512 | 0.348 [0.307, 0.391] | 0.957 [0.875, 1.051] | 0.229 [0.190, 0.270] | 178 |

At 512 questions, the superseded Catalan-average CLUTRR C2 values were:
- qwen Soft: old failure 0.865, Brier 1.619, MCB 0.739; corrected failure 0.329, Brier 0.737, MCB 0.125.
- qwen Commit: old failure 0.862, Brier 1.619, MCB 0.732; corrected failure 0.307, Brier 0.764, MCB 0.146.
- gemma Soft: old failure 0.870, Brier 1.676, MCB 0.766; corrected failure 0.379, Brier 0.895, MCB 0.182.
- gemma Commit: old failure 0.863, Brier 1.668, MCB 0.755; corrected failure 0.348, Brier 0.957, MCB 0.229.

The corrected full law still penalizes illegal edge assignments. Relative to its own conditional answer law, it raises 512-question Brier by:
- qwen Soft: 0.383 [0.318, 0.451].
- qwen Commit: 0.307 [0.268, 0.350].
- gemma Soft: 0.446 [0.379, 0.515].
- gemma Commit: 0.348 [0.307, 0.391].

Numerical audit: every Soft legal-event probability was certified within an unvisited-assignment mass below 1e-7. The worst visited assignment count was 8,929 (Qwen) and 65,029 (Gemma). On assignments where the legal event is rarer than the 1e-7 absolute bound, the conditional answer law may be poorly determined, but its contribution to the full law and Brier is bounded by the same unvisited mass. Commit is exact. Re-exported one-hot Commit legality agreed with the frozen prior replay on all 512 questions per backbone.

Artifacts: `c2_corrected.json`, `c2_corrected.csv`, `qwen.legal_probabilities.jsonl`, `gemma.legal_probabilities.jsonl`, the SHA-verified belief exports in `qwen_beliefs/` and `gemma_beliefs/`, and the gold control files in this directory. The config file and snapshot are linked above. All 95% intervals are public-group cluster bootstrap intervals with 2,000 replicates. Super-CLEVR C2 is unchanged.

## Recommendation

Discard the superseded CLUTRR C2 failure-inclusive values and any recommendation based on them. The corrected law still carries a real failure penalty relative to its own conditional law: at 512 questions, paired top-label MCB increases are:
- qwen Soft: 0.091 [0.064, 0.118].
- qwen Commit: 0.137 [0.110, 0.170].
- gemma Soft: 0.134 [0.098, 0.167].
- gemma Commit: 0.203 [0.166, 0.240].

If a failure-inclusive CLUTRR result is proposed for the paper, define the existential legal event and the within-assignment answer convention explicitly, and reconcile Equation 3 with that law. Equation 3 currently normalizes legal derivations, not legal edge assignments. This analysis is a diagnostic; it does not edit the paper or alter the existing conditional Table 1 results.

# CUB numerical replay diagnosis

Config: `configs/result_tokens/full_pool_precision.json`

All controls use the same599 public validation images, fixed seed0 epoch40 reader weights, and the selected frozen speakers. No reference answers or accuracy scores enter this diagnosis.

| Backbone | Published batch16 vs ordinary readback | Published batch16 vs standalone batch1 | Batch1 standalone vs TF32-disabled readback | Max confidence delta in last comparison |
|---|---:|---:|---:|---:|
| qwen | 2 | 0 | 0 | 0.00757569 |
| gemma | 4 | 2 | 0 | 0.03687590 |

The standalone live evaluation disables matrix-multiplication TF32. The readback protocol inherits TF32 enabled from `embedded_programs/utils/runtime.py`. Disabling it resolves the two Qwen validation argmax differences and two of the four Gemma differences. The remaining two Gemma differences also appear when the standalone evaluation changes from batch16 to batch1. Matching batch1 and disabling TF32 therefore gives identical599 argmax answers for both backbones. Confidence values are not bitwise identical; this is an answer-level result, not proof of identical floating-point execution.

Official selected-speaker/full-pool results retain the original readback generation settings. These controls neither select another model nor replace any generated row. A future protocol should pin precision and batching explicitly before fitting/selecting/evaluating speakers. The present figure/table proposals score the actual frozen generated text and disclose program replay differences.

Canonical evidence and input/artifact hashes: `reader_replay_checks.json`. Runtime receipts and reproduction configs: `qwen_tf32_off_validation/runtime.json`, `gemma_tf32_off_validation/runtime.json`, and `{qwen,gemma}_standalone_batch1/summary.json`. Cross-host selected-speaker replay: `deployment_replay.md`.

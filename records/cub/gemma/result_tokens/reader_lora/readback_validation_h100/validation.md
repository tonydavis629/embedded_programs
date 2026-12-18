# Spoken answers from the result token

Config: `configs/cub/gemma/result_tokens/reader_lora/readback_validation_h100.json`

Each row generates greedily on speaker-validation examples and compares the
generated text with the compiled program's own result. Reference answers are not
used in this adherence metric. Numeric answers are compared as exact decimal values;
unresolved or zero-mass programs are excluded from the adherence denominator.

| Task | Backbone | Readback checkpoint | Updates | n | Adherence | No token |
|---|---|---|---:|---:|---:|---:|
| CUB-200 | Gemma-4-E4B-it | `cub_gemma_live_epoch40` | 6344 | 599 | 0.993 | 0 |

## Definitions

- Adherence: the generated text matches the program's answer, right or wrong.

## Runs

### cub_gemma_live_epoch40

Run: `runs/cub/gemma/result_tokens/reader_lora/readback`
Seconds: 210.1

```json
{
  "n": 599,
  "agreement": 0.993322203672788
}
```

## Publication configuration

```json
{
  "device": "cuda:0",
  "cpu_threads": 4,
  "examples": 599,
  "max_new_tokens": 32,
  "pool": 1000000,
  "seed": 351835525,
  "runs": [
    "runs/cub/gemma/result_tokens/reader_lora/readback"
  ],
  "output_dir": "records/cub/gemma/result_tokens/reader_lora/readback_validation_h100",
  "artifact": "records/cub/gemma/result_tokens/reader_lora/readback_validation_h100/summary.json",
  "report": "records/cub/gemma/result_tokens/reader_lora/readback_validation_h100/validation.md",
  "output_tex": "records/cub/gemma/result_tokens/reader_lora/readback_validation_h100/validation.tex",
  "output_table": "records/cub/gemma/result_tokens/reader_lora/readback_validation_h100/validation_table.tex",
  "frozen_selection": {
    "path": "runs/cub/gemma/result_tokens/reader_lora/selection/selection.json",
    "sha256": "18b85afa8730d53d74c380a80fb410f86afc07d54f10f1f24a90dd270ce3c04a"
  },
  "purpose": "Post-selection B200-to-H100 validation replay; cannot alter the frozen speaker choice.",
  "config_path": "configs/cub/gemma/result_tokens/reader_lora/readback_validation_h100.json"
}
```


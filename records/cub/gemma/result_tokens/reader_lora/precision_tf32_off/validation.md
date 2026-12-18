# Spoken answers from the result token

Config: `configs/cub/gemma/result_tokens/reader_lora/precision_tf32_off.json`

Each row generates greedily on speaker-validation examples and compares the
generated text with the compiled program's own result. Reference answers are not
used in this adherence metric. Numeric answers are compared as exact decimal values;
unresolved or zero-mass programs are excluded from the adherence denominator.

| Task | Backbone | Readback checkpoint | Updates | n | Adherence | No token |
|---|---|---|---:|---:|---:|---:|
| CUB-200 | Gemma-4-E4B-it | `cub_gemma_live_epoch40` | 6344 | 599 | 0.990 | 0 |

## Definitions

- Adherence: the generated text matches the program's answer, right or wrong.

## Runs

### cub_gemma_live_epoch40

Run: `runs/cub/gemma/result_tokens/reader_lora/readback`
Seconds: 251.5

```json
{
  "n": 599,
  "agreement": 0.989983305509182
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
  "output_dir": "records/cub/gemma/result_tokens/reader_lora/precision_tf32_off",
  "artifact": "records/cub/gemma/result_tokens/reader_lora/precision_tf32_off/summary.json",
  "report": "records/cub/gemma/result_tokens/reader_lora/precision_tf32_off/validation.md",
  "output_tex": "records/cub/gemma/result_tokens/reader_lora/precision_tf32_off/validation.tex",
  "output_table": "records/cub/gemma/result_tokens/reader_lora/precision_tf32_off/validation_table.tex",
  "matmul_allow_tf32": false,
  "purpose": "Post-selection reference-free diagnostic of the standalone-reader vs readback numerical precision setting. Does not change any selected artifact or publication score.",
  "config_path": "configs/cub/gemma/result_tokens/reader_lora/precision_tf32_off.json"
}
```


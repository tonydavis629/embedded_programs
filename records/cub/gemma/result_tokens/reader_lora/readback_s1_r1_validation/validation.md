# Spoken answers from the result token

Config: `configs/cub/gemma/result_tokens/reader_lora/readback_s1_r1_validation.json`

Each row generates greedily on speaker-validation examples and compares the
generated text with the compiled program's own result. Reference answers are not
used in this adherence metric. Numeric answers are compared as exact decimal values;
unresolved or zero-mass programs are excluded from the adherence denominator.

| Task | Backbone | Readback checkpoint | Updates | n | Adherence | No token |
|---|---|---|---:|---:|---:|---:|
| CUB-200 | Gemma-4-E4B-it | `cub_gemma_live_epoch40` | 4296 | 599 | 0.987 | 0 |

## Definitions

- Adherence: the generated text matches the program's answer, right or wrong.

## Runs

### cub_gemma_live_epoch40

Run: `runs/cub/gemma/result_tokens/reader_lora/readback_s1_r1`
Seconds: 246.6

```json
{
  "n": 599,
  "agreement": 0.986644407345576
}
```

## Publication configuration

```json
{
  "device": "cuda:1",
  "cpu_threads": 4,
  "examples": 599,
  "max_new_tokens": 32,
  "pool": 1000000,
  "seed": 351835525,
  "runs": [
    "runs/cub/gemma/result_tokens/reader_lora/readback_s1_r1"
  ],
  "output_dir": "records/cub/gemma/result_tokens/reader_lora/readback_s1_r1_validation",
  "artifact": "records/cub/gemma/result_tokens/reader_lora/readback_s1_r1_validation/summary.json",
  "report": "records/cub/gemma/result_tokens/reader_lora/readback_s1_r1_validation/validation.md",
  "output_tex": "records/cub/gemma/result_tokens/reader_lora/readback_s1_r1_validation/validation.tex",
  "output_table": "records/cub/gemma/result_tokens/reader_lora/readback_s1_r1_validation/validation_table.tex",
  "config_path": "configs/cub/gemma/result_tokens/reader_lora/readback_s1_r1_validation.json"
}
```


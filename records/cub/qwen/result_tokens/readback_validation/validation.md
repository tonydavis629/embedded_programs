# Spoken answers from the result token

Config: `configs/cub/qwen/result_tokens/readback_validation.json`

Each row generates greedily on speaker-validation examples and compares the
generated text with the compiled program's own result. Reference answers are not
used in this adherence metric. Numeric answers are compared as exact decimal values;
invalid numeric results remain in the denominator as non-adherent.

| Task | Backbone | Readback checkpoint | Updates | n | Adherence |
|---|---|---|---:|---:|---:|
| CUB-200 | Qwen3.5-4B | `cub_qwen_table1` | 6144 | 599 | 0.995 |

## Definitions

- Adherence: the generated text matches the program's answer, right or wrong.

## Runs

### cub_qwen_table1

Run: `runs/cub/qwen/result_tokens/readback_r2`
Seconds: 159.0

```json
{
  "n": 599,
  "agreement": 0.994991652754591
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
  "seed": 345005246,
  "runs": [
    "runs/cub/qwen/result_tokens/readback_r2"
  ],
  "output_dir": "records/cub/qwen/result_tokens/readback_validation",
  "artifact": "records/cub/qwen/result_tokens/readback_validation/summary.json",
  "report": "records/cub/qwen/result_tokens/readback_validation/validation.md",
  "output_tex": "records/cub/qwen/result_tokens/readback_validation/validation.tex",
  "output_table": "records/cub/qwen/result_tokens/readback_validation/validation_table.tex",
  "config_path": "configs/cub/qwen/result_tokens/readback_validation.json"
}
```


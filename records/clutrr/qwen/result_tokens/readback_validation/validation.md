# Spoken answers from the result token

Config: `configs/clutrr/qwen/result_tokens/readback_validation.json`

Each row generates greedily on speaker-validation examples and compares the
generated text with the compiled program's own result. Reference answers are not
used in this adherence metric. Numeric answers are compared as exact decimal values;
invalid numeric results remain in the denominator as non-adherent.

| Task | Backbone | Readback checkpoint | Updates | n | Adherence |
|---|---|---|---:|---:|---:|
| CLUTRR | Qwen3.5-4B | `clutrr_qwen_data32768` | 2688 | 512 | 1.000 |

## Definitions

- Adherence: the generated text matches the program's answer, right or wrong.

## Runs

### clutrr_qwen_data32768

Run: `runs/clutrr/qwen/result_tokens/readback_r2`
Seconds: 79.5

```json
{
  "n": 512,
  "agreement": 1.0
}
```

## Publication configuration

```json
{
  "device": "cuda:1",
  "cpu_threads": 4,
  "examples": 512,
  "max_new_tokens": 32,
  "pool": 1000000,
  "seed": 2961743847,
  "runs": [
    "runs/clutrr/qwen/result_tokens/readback_r2"
  ],
  "output_dir": "records/clutrr/qwen/result_tokens/readback_validation",
  "artifact": "records/clutrr/qwen/result_tokens/readback_validation/summary.json",
  "report": "records/clutrr/qwen/result_tokens/readback_validation/validation.md",
  "output_tex": "records/clutrr/qwen/result_tokens/readback_validation/validation.tex",
  "output_table": "records/clutrr/qwen/result_tokens/readback_validation/validation_table.tex",
  "config_path": "configs/clutrr/qwen/result_tokens/readback_validation.json"
}
```


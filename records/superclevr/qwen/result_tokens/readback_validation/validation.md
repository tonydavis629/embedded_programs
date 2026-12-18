# Spoken answers from the result token

Config: `configs/superclevr/qwen/result_tokens/readback_validation.json`

Each row generates greedily on speaker-validation examples and compares the
generated text with the compiled program's own result. Reference answers are not
used in this adherence metric. Numeric answers are compared as exact decimal values;
invalid numeric results remain in the denominator as non-adherent.

| Task | Backbone | Readback checkpoint | Updates | n | Adherence |
|---|---|---|---:|---:|---:|
| Super-CLEVR | Qwen3.5-4B | `superclevr_qwen_table1` | 10240 | 512 | 0.955 |

## Definitions

- Adherence: the generated text matches the program's answer, right or wrong.

## Runs

### superclevr_qwen_table1

Run: `runs/superclevr/qwen/result_tokens/readback_r3`
Seconds: 254.4

```json
{
  "n": 512,
  "agreement": 0.955078125
}
```

## Publication configuration

```json
{
  "device": "cuda:2",
  "cpu_threads": 4,
  "examples": 512,
  "max_new_tokens": 32,
  "pool": 1000000,
  "seed": 3116297794,
  "runs": [
    "runs/superclevr/qwen/result_tokens/readback_r3"
  ],
  "output_dir": "records/superclevr/qwen/result_tokens/readback_validation",
  "artifact": "records/superclevr/qwen/result_tokens/readback_validation/summary.json",
  "report": "records/superclevr/qwen/result_tokens/readback_validation/validation.md",
  "output_tex": "records/superclevr/qwen/result_tokens/readback_validation/validation.tex",
  "output_table": "records/superclevr/qwen/result_tokens/readback_validation/validation_table.tex",
  "config_path": "configs/superclevr/qwen/result_tokens/readback_validation.json"
}
```


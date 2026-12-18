# Spoken answers from the result token

Config: `configs/sat/qwen/result_tokens/readback_validation.json`

Each row generates greedily on speaker-validation examples and compares the
generated text with the compiled program's own result. Reference answers are not
used in this adherence metric. Numeric answers are compared as exact decimal values;
invalid numeric results remain in the denominator as non-adherent.

| Task | Backbone | Readback checkpoint | Updates | n | Adherence |
|---|---|---|---:|---:|---:|
| SATBench | Qwen3.5-4B | `sat_qwen_table1` | 1024 | 128 | 1.000 |

## Definitions

- Adherence: the generated text matches the program's answer, right or wrong.

## Runs

### sat_qwen_table1

Run: `runs/sat/qwen/result_tokens/readback_r1`
Seconds: 291.6

```json
{
  "n": 128,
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
  "seed": 37730863,
  "runs": [
    "runs/sat/qwen/result_tokens/readback_r1"
  ],
  "output_dir": "records/sat/qwen/result_tokens/readback_validation",
  "artifact": "records/sat/qwen/result_tokens/readback_validation/summary.json",
  "report": "records/sat/qwen/result_tokens/readback_validation/validation.md",
  "output_tex": "records/sat/qwen/result_tokens/readback_validation/validation.tex",
  "output_table": "records/sat/qwen/result_tokens/readback_validation/validation_table.tex",
  "config_path": "configs/sat/qwen/result_tokens/readback_validation.json"
}
```


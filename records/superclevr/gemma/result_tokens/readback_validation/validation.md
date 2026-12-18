# Spoken answers from the result token

Config: `configs/superclevr/gemma/result_tokens/readback_validation.json`

Each row generates greedily on speaker-validation examples and compares the
generated text with the compiled program's own result. Reference answers are not
used in this adherence metric. Numeric answers are compared as exact decimal values;
unresolved or zero-mass programs are excluded from the adherence denominator.

| Task | Backbone | Readback checkpoint | Updates | n | Adherence | No token |
|---|---|---|---:|---:|---:|---:|
| Super-CLEVR | Gemma-4-E4B-it | `superclevr_gemma_table1` | 8392 | 512 | 0.996 | 16 |

## Definitions

- Adherence: the generated text matches the program's answer, right or wrong.

## Runs

### superclevr_gemma_table1

Run: `runs/superclevr/gemma/result_tokens/readback_r4`
Seconds: 267.1

```json
{
  "n": 512,
  "agreement": 0.9959677419354839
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
  "seed": 1140373649,
  "runs": [
    "runs/superclevr/gemma/result_tokens/readback_r4"
  ],
  "output_dir": "records/superclevr/gemma/result_tokens/readback_validation",
  "artifact": "records/superclevr/gemma/result_tokens/readback_validation/summary.json",
  "report": "records/superclevr/gemma/result_tokens/readback_validation/validation.md",
  "output_tex": "records/superclevr/gemma/result_tokens/readback_validation/validation.tex",
  "output_table": "records/superclevr/gemma/result_tokens/readback_validation/validation_table.tex",
  "config_path": "configs/superclevr/gemma/result_tokens/readback_validation.json"
}
```


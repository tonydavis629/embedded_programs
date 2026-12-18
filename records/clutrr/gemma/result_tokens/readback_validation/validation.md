# Spoken answers from the result token

Config: `configs/clutrr/gemma/result_tokens/readback_validation.json`

Each row generates greedily on speaker-validation examples and compares the
generated text with the compiled program's own result. Reference answers are not
used in this adherence metric. Numeric answers are compared as exact decimal values;
invalid numeric results remain in the denominator as non-adherent.

| Task | Backbone | Readback checkpoint | Updates | n | Adherence |
|---|---|---|---:|---:|---:|
| CLUTRR | Gemma-4-E4B-it | `clutrr_gemma_data32768` | 2376 | 512 | 0.998 |

## Definitions

- Adherence: the generated text matches the program's answer, right or wrong.

## Runs

### clutrr_gemma_data32768

Run: `runs/clutrr/gemma/result_tokens/readback_r2`
Seconds: 131.7

```json
{
  "n": 512,
  "agreement": 0.998046875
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
  "seed": 3700168472,
  "runs": [
    "runs/clutrr/gemma/result_tokens/readback_r2"
  ],
  "output_dir": "records/clutrr/gemma/result_tokens/readback_validation",
  "artifact": "records/clutrr/gemma/result_tokens/readback_validation/summary.json",
  "report": "records/clutrr/gemma/result_tokens/readback_validation/validation.md",
  "output_tex": "records/clutrr/gemma/result_tokens/readback_validation/validation.tex",
  "output_table": "records/clutrr/gemma/result_tokens/readback_validation/validation_table.tex",
  "config_path": "configs/clutrr/gemma/result_tokens/readback_validation.json"
}
```


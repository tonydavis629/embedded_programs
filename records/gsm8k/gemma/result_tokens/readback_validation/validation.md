# Spoken answers from the result token

Config: `configs/gsm8k/gemma/result_tokens/readback_validation.json`

Each row generates greedily on speaker-validation examples and compares the
generated text with the compiled program's own result. Reference answers are not
used in this adherence metric. Numeric answers are compared as exact decimal values;
invalid numeric results remain in the denominator as non-adherent.

| Task | Backbone | Readback checkpoint | Updates | n | Adherence |
|---|---|---|---:|---:|---:|
| GSM8K | Gemma-4-E4B-it | `gsm8k_gemma_table1` | 6344 | 446 | 0.998 |

## Definitions

- Adherence: the generated text matches the program's answer, right or wrong.

## Runs

### gsm8k_gemma_table1

Run: `runs/gsm8k/gemma/result_tokens/readback_r2`
Seconds: 193.5

```json
{
  "n": 446,
  "agreement": 0.9977578475336323
}
```

## Publication configuration

```json
{
  "device": "cuda:0",
  "cpu_threads": 4,
  "examples": 512,
  "max_new_tokens": 32,
  "pool": 1000000,
  "seed": 1379898502,
  "runs": [
    "runs/gsm8k/gemma/result_tokens/readback_r2"
  ],
  "output_dir": "records/gsm8k/gemma/result_tokens/readback_validation",
  "artifact": "records/gsm8k/gemma/result_tokens/readback_validation/summary.json",
  "report": "records/gsm8k/gemma/result_tokens/readback_validation/validation.md",
  "output_tex": "records/gsm8k/gemma/result_tokens/readback_validation/validation.tex",
  "output_table": "records/gsm8k/gemma/result_tokens/readback_validation/validation_table.tex",
  "config_path": "configs/gsm8k/gemma/result_tokens/readback_validation.json"
}
```


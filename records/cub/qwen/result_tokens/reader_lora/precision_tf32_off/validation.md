# Spoken answers from the result token

Config: `configs/cub/qwen/result_tokens/reader_lora/precision_tf32_off.json`

Each row generates greedily on speaker-validation examples and compares the
generated text with the compiled program's own result. Reference answers are not
used in this adherence metric. Numeric answers are compared as exact decimal values;
unresolved or zero-mass programs are excluded from the adherence denominator.

| Task | Backbone | Readback checkpoint | Updates | n | Adherence | No token |
|---|---|---|---:|---:|---:|---:|
| CUB-200 | Qwen3.5-4B | `cub_qwen_live_epoch40` | 6144 | 599 | 0.995 | 0 |

## Definitions

- Adherence: the generated text matches the program's answer, right or wrong.

## Runs

### cub_qwen_live_epoch40

Run: `runs/cub/qwen/result_tokens/reader_lora/readback`
Seconds: 202.5

```json
{
  "n": 599,
  "agreement": 0.994991652754591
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
  "seed": 2779165712,
  "runs": [
    "runs/cub/qwen/result_tokens/reader_lora/readback"
  ],
  "output_dir": "records/cub/qwen/result_tokens/reader_lora/precision_tf32_off",
  "artifact": "records/cub/qwen/result_tokens/reader_lora/precision_tf32_off/summary.json",
  "report": "records/cub/qwen/result_tokens/reader_lora/precision_tf32_off/validation.md",
  "output_tex": "records/cub/qwen/result_tokens/reader_lora/precision_tf32_off/validation.tex",
  "output_table": "records/cub/qwen/result_tokens/reader_lora/precision_tf32_off/validation_table.tex",
  "matmul_allow_tf32": false,
  "purpose": "Post-selection reference-free diagnostic of the standalone-reader vs readback numerical precision setting. Does not change any selected artifact or publication score.",
  "config_path": "configs/cub/qwen/result_tokens/reader_lora/precision_tf32_off.json"
}
```


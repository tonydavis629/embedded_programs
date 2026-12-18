# SPACE: Sampling-free Probabilistic Adapters for Calibrated Execution

Code, configurations and result records for the paper

> **Calibrated Tool Use via Learned Adapters to Compiled Neural Programs**
> Tony Davis, Tianmin Shu, Chien-Ming Huang

The paper's LaTeX source (arXiv build, with `main.bbl`) and a compiled PDF are in [`paper/`](paper/)
([`paper/space.pdf`](paper/space.pdf)).

SPACE compiles a symbolic program into
fixed tensor operations and runs it inside a language model's forward pass. An adapter reads a
distribution over each program argument from a middle layer; the program runs on these
distributions, and the answer loss gives an exact gradient to each argument.

Datasets: CLUTRR, CUB-200, Super-CLEVR, GSM8K, SATBench. Backbones: Qwen3.5-4B (`qwen`),
Gemma-4-E4B-it (`gemma`). Baselines: argument SFT, text GRPO, zero-shot tool call.

## Layout

```
embedded_programs/
  compilers/        readable schema -> fixed tensors (no parameters, no data)   [README inside]
  core/             shared pieces: answer laws, soft logic, model loading, token selection
  clutrr/ cub/ superclevr/ gsm8k/ sat/
                    one package per dataset: data, program (compiled executor) and
                    reader (argument adapter), plus space.py, tool.py, text.py where needed
  training/         shared engine for SPACE, SFT and GRPO; text-baseline policies
  evaluation/       frozen-prediction evaluation, calibration metrics, statistics
  result_tokens/    reading the program's answer back into the model (speaker LoRA)
scripts/
  data/<dataset>/   data builds          train/     training entry points
  eval/             evaluation           controls/  appendix controls and seeds
  results/          tables and figures from records
configs/            one file per run, at <dataset>/<backbone>/{data,train,eval,controls,result_tokens}/
records/            per-example scored predictions and result summaries behind the paper
tests/              behavior tests, mirroring the package
```

A run's output path follows from its config path:
`configs/<dataset>/<backbone>/train/<m>.json -> runs/<dataset>/<backbone>/<m>/`,
`configs/<dataset>/<backbone>/eval/<n>.json -> runs/<dataset>/<backbone>/eval/<n>/`
(records in `records/<dataset>/<backbone>/<n>/`), `configs/<dataset>/data/<n>.json -> data/<dataset>/<n>/`.
`records/runs.md` lists the training config, evaluation config and records of every table row.
`data/`, `models/` and `runs/` are not in the repository; each can be a link to a larger disk.

## 1. Set up

```bash
uv sync                                  # Python 3.13, PyTorch 2.10, Transformers 5
uv pip install flash-linear-attention causal-conv1d tilelang   # Qwen3.5 linear-attention kernels; repeat after any uv sync
uv run pytest -q                         # tests that need models/, data/ or a GPU skip without them
```

Without the kernels, Qwen3.5 falls back to a slow PyTorch path that does not fit the paper's batch
sizes in 80 GB. Configs name the GPU they ran on (`"device": "cuda:N"`); change it to match your machine.

| `models/` directory | Hugging Face model | Revision |
|---|---|---|
| `qwen35_4b` | `Qwen/Qwen3.5-4B` | `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` |
| `gemma4_e4b_it` | `google/gemma-4-E4B-it` | `d6436b3d62967e1af08bbb046c6300b2a9ae8e85` |
| `gemma4_e2b_it` | `google/gemma-4-E2B-it` (result-token controls) | `6b7e72c67d3c4556f42b56d5a68b4b8e864c63b4` |

## 2. Recreate the paper's numbers from the records (CPU, no models)

```bash
bash scripts/results/reproduce.sh
```

This script runs two checks. `scripts/results/make_table.py` recomputes the results table. It
computes each one-run cell from its per-example records and takes each three-seed mean from the
matched-seed records, whose seed-0 values must agree with the per-example records. Then
`scripts/results/revision_macros.py` recomputes every number of the appendix controls in Section 5
from the result summaries in `records/`. Each check prints the values that differ from the paper
and stops with an error if there is one.

## 3. Rerun from scratch

Every step is `uv run python <script> <config>`.

**Data.** Put the public sources where the code reads them:

| Source | Location |
|---|---|
| CLUTRR `gen_train234_test2to10` (and `gen_train23_test2to10` for tests) | `data/clutrr/<task>/{train,validation,test}.csv` |
| CLUTRR generator `relations_store.yaml`, `rules_store.yaml` ([facebookresearch/clutrr](https://github.com/facebookresearch/clutrr), `clutrr/store/`) | `data/clutrr/` |
| CUB-200-2011 | `data/raw/cub_200/CUB_200_2011/` |
| Super-CLEVR (images, questions, scenes) | `data/raw/superclevr/` |
| `LLM4Code/SATBench` | any folder, then `scripts/data/sat/prepare_satbench.py` with a config giving `source` and `out_root: data/satbench` |
| `openai/gsm8k` | `uv run python scripts/data/gsm8k/answer_only.py --out data` |
| CLEVR v1.0 (executor tests only) | `data/clevr/CLEVR_v1.0/` |

Then build the shared splits and the per-dataset inputs:

```bash
uv run python scripts/data/splits.py configs/shared/splits.json                     # all datasets
uv run python scripts/data/clutrr/relation_arguments.py configs/clutrr/data/relation_arguments.json
uv run python scripts/data/gsm8k/arguments.py configs/gsm8k/data/common_pool.json
```

The other `configs/<dataset>/data/*.json` files go with the script of the same name in
`scripts/data/<dataset>/` (for example `configs/cub/data/qwen_features.json` with
`scripts/data/cub/cache_features.py`). The GSM8K training and development question lists are in
`records/gsm8k/splits/`. The SATBench training conditions are phrased by GPT-4o
(`scripts/data/sat/generate_training.py`), which is not deterministic, so we release the generated
rows separately.

**Train.** All methods on one dataset and backbone see the same questions in the same order.

```bash
uv run python scripts/train/train.py configs/clutrr/qwen/train/space.json     # also sft.json, grpo.json
uv run python scripts/train/cub_space.py configs/cub/qwen/train/space.json    # CUB SPACE: reader LoRA below the read layer
uv run python scripts/train/result_tokens.py configs/clutrr/qwen/result_tokens/readback.json   # speaker for the result tokens
```

`configs/<dataset>/<backbone>/train/space_s{1,2}.json` are the extra SPACE seeds. The earlier CUB
reader on a frozen backbone is a control: `scripts/controls/cub_frozen_reader.py` with
`configs/cub/<b>/controls/frozen_reader.json`.

**Evaluate.** Predictions are written from inputs only, then scored; a second copy uses
development-fitted confidence.

```bash
uv run python scripts/eval/evaluate.py configs/clutrr/qwen/eval/space.json
```

## 4. Where each part of the paper comes from

| Paper | Script | Configs | Records |
|---|---|---|---|
| Results table, iso-data / iso-clock | `scripts/train/`, `scripts/eval/evaluate.py`, `scripts/results/iso_*_results.py` | `configs/<d>/<b>/{train,eval}/` | `records/<d>/<b>/` |
| CUB-200 SPACE (reader LoRA): seeds, calibration | `scripts/train/cub_space.py`, `scripts/eval/cub_reader_lora/` | `configs/cub/<b>/train/space*.json`, `configs/cub/results.json`, `configs/calibration/cub_reader_lora.json` | `records/cub/`, `records/calibration/cub_reader_lora/` |
| Zero-shot tool call | `scripts/eval/evaluate.py`, `scripts/results/zero_shot_table.py` | `eval/zero_shot*.json`, `configs/tables/zero_shot.json` | `records/<d>/<b>/zero_shot*` |
| Main-results and domain figures | `scripts/results/{main_results,domain}_figure.py`, `scripts/eval/result_tokens/spoken_full_pool_figures.py` | `configs/figures/` | `records/figures/` |
| Brier score, log loss | `scripts/eval/calibration/`, `scripts/results/brier_results.py` | `configs/calibration/` | `records/calibration/` |
| CORP reliability appendix | `scripts/eval/calibration/corp*.py` | `configs/calibration/corp*.json` | `records/calibration/corp/` |
| Result tokens, spoken accuracy, language retention | `scripts/train/result_tokens.py`, `scripts/eval/result_tokens/`, `scripts/eval/language_retention.py` | `configs/<d>/<b>/result_tokens/`, `configs/result_tokens/` | `records/result_tokens/`, `records/<d>/<b>/result_tokens/` |
| Additional controls (A-D) | `scripts/controls/` | `configs/**/controls/`, `configs/seeds/` | `records/**/controls/`, `records/seeds/` |
| Appendix controls C.2-C.4, D.3, E.1, G.1, G.2, H | see Section 5 | see Section 5 | see Section 5 |
| Readout diagnostics | `scripts/eval/readout_diagnostics/` | `configs/readout/` | `records/readout/` |

Speakers are chosen on validation adherence only; every candidate's training and validation config
is under `configs/<d>/<b>/result_tokens/`. The readout diagnostics compare argument beliefs with
gold CLUTRR edges and CUB attributes. They are analysis only: gold labels never enter training,
checkpoint selection or the reported task metrics.

## 5. Appendix controls added in this version

Each control below has its configs under `configs/`, its scripts under `scripts/controls/` and its
results under `records/`. The training and decoding steps need a GPU and the analysis steps run on a
CPU. `scripts/results/revision_macros.py` reads only the record files named here, so Section 2
checks every number of these appendices without a model. Commands show one backbone and one seed;
the other configs sit next to them.

**Results table, CUB-200 SFT at the iso-clock budget.** The cell uses the first SFT checkpoint that
was saved after the SPACE training clock.

```bash
uv run python scripts/eval/evaluate.py configs/cub/qwen/eval/sft_live_clock.json
```

**C.2 Constrained decoding of the text baselines.** The published SFT and GRPO checkpoints decode
their tool call again under the call grammar, and in the legal variant the call must also have at
least one legal reading. The config names the cohorts (`clutrr_qwen_sft`, `superclevr_gemma_grpo`
and so on).

```bash
uv run python scripts/controls/constrained_decoding.py configs/controls/constrained_decoding.json --cohort clutrr_qwen_sft
uv run python scripts/controls/constrained_decoding.py configs/controls/constrained_decoding.json --analyze
```

Records: `records/controls/constrained_decoding/` (`analysis.json`, `tables.md`, one summary per
cohort and the CLUTRR per-example rows).

**C.3 Adapter ablation.** The adapter GRPO arm trains the same adapter with a sampled reward in
place of the exact gradient, on the same questions as SPACE. On CLUTRR, the recipe is chosen by
development accuracy from a grid at seed 0 (`configs/clutrr/<b>/controls/adapter_grpo/`), and
`untuned_g8_center_ent0p01_lr1x` is the original recipe.

```bash
uv run python scripts/train/train.py configs/superclevr/qwen/controls/adapter_grpo_s0.json
uv run python scripts/eval/evaluate.py configs/superclevr/qwen/controls/adapter_grpo_s0_eval.json
uv run python scripts/train/train.py configs/clutrr/qwen/controls/adapter_grpo/g32_std_ent0p03_lr0p3x_s0.json
uv run python scripts/controls/adapter_ablation_tuning.py qwen
uv run python scripts/eval/evaluate.py configs/clutrr/qwen/controls/adapter_grpo/g32_std_ent0p03_lr0p3x_s0_eval.json
uv run python scripts/controls/adapter_ablation.py g32_std_ent0p03_lr0p3x g64_std_ent0p03_lr0p3x
```

Records: `records/controls/adapter_ablation/` and one directory per run under
`records/<dataset>/<b>/controls/adapter_grpo*`.

**C.4 Matched seeds of the text baselines.** Seeds 1 and 2 of SFT and GRPO on CLUTRR and
Super-CLEVR and of SFT on CUB-200 use the published recipes with only the seed changed. The CUB-200
SPACE seeds get their Brier scores from the reader-LoRA attention, export and calibration steps.

```bash
uv run python scripts/train/train.py configs/clutrr/qwen/train/sft_s1.json
uv run python scripts/eval/evaluate.py configs/clutrr/qwen/eval/sft_s1.json
uv run python scripts/eval/calibration/brier_sampling.py --config configs/seeds/baselines_brier.json --device cuda:0
uv run python scripts/eval/cub_reader_lora/attention.py configs/cub/qwen/eval/space_attention_s1.json
uv run python scripts/eval/cub_reader_lora/exports.py configs/cub/qwen/eval/space_answer_laws_s1.json
uv run python scripts/eval/cub_reader_lora/calibration.py configs/calibration/cub_reader_lora_s1.json
uv run python scripts/controls/baseline_seeds.py configs/seeds/baselines.json
```

Records: `records/seeds/baselines/results.json`, `records/seeds/baselines_brier/` and
`records/<dataset>/<b>/{sft,grpo}_s{1,2}/`.

**D.3 GRPO Brier score with legal sampling.** Each CLUTRR test story gets 8 sampled calls from the
published GRPO checkpoint, with and without the legal-reading constraint.

```bash
uv run python scripts/controls/grpo_legal_sampling_brier.py configs/calibration/grpo_legal_sampling.json --cohort clutrr_qwen_grpo_published --device cuda:0
uv run python scripts/controls/grpo_legal_sampling_brier.py configs/calibration/grpo_legal_sampling.json --analyze
```

Records: `records/calibration/grpo_legal_sampling/`.

**E.1 CLUTRR spread and training on the best legal reading.** The spread runs add an entropy bonus or
a belief floor to SPACE training. The best-reading runs replace the sum over legal readings in the
loss with the best legal reading. `clutrr_readouts.py` scores the SPACE answer and the Commit and
Legal MAP ablation readouts on each checkpoint at 2,048 steps.

```bash
uv run python scripts/train/train.py configs/clutrr/qwen/controls/spread_floor0p2.json
uv run python scripts/train/train.py configs/clutrr/qwen/controls/best_reading_s0.json
uv run python scripts/controls/clutrr_readouts.py records/controls/clutrr_readouts/results.json --step 2048 --device cuda:0 \
    runs/clutrr/*/space runs/clutrr/*/space_s1 runs/clutrr/*/space_s2 runs/clutrr/*/controls/best_reading_s* runs/clutrr/qwen/controls/spread_*
```

Records: `records/controls/clutrr_readouts/results.json`. Its keys are the run directory names of
the original runs.

**G.1 Exact Legal MAP on Super-CLEVR.** The stages replay the beliefs of the results-table SPACE
checkpoints, run the unchanged executor on sharpened beliefs and certify the exact Legal MAP answer.

```bash
for stage in export temper analyze; do
  uv run python scripts/controls/superclevr_legal_map.py configs/controls/superclevr_legal_map.json $stage
done
uv run python scripts/controls/superclevr_summing.py configs/controls/superclevr_legal_map.json run
uv run python scripts/controls/superclevr_summing.py configs/controls/superclevr_legal_map.json report
```

Records: `records/controls/superclevr_legal_map/`. The exported beliefs (about 545 MB for each
backbone) are not included; the `export` stage writes them again.

**G.2 Super-CLEVR SPACE without lexical priors.** The program head trains without the fixed lexical
scores, at the equal-data budget of 8,192 questions.

```bash
uv run python scripts/controls/superclevr_no_lexical_prior.py configs/superclevr/qwen/controls/no_lexical_prior_8192.json
uv run python scripts/controls/superclevr_no_lexical_prior.py configs/superclevr/qwen/controls/no_lexical_prior_8192_eval.json
uv run python scripts/controls/superclevr_no_lexical_prior.py configs/superclevr/qwen/controls/no_lexical_prior_8192_eval_at_2048.json
uv run python scripts/controls/superclevr_no_lexical_prior_analysis.py qwen gemma qwen2048
```

Records: `records/controls/superclevr_no_lexical_priors/`.

**H. GSM8K with a known operation order.** `oracle_programs.py` builds a reference program from the GSM8K
solution text for each validation and test question where the program gives the reference answer
(669 of the 1,319 test questions). The `clamp` arm receives the reference
operation order in training and at test time, so its score is a diagnostic and not a benchmark
result. The `ce` arm uses the order only as a training target and reads every test question without
it.

```bash
uv run python scripts/data/gsm8k/oracle_programs.py
uv run python scripts/train/train.py configs/gsm8k/qwen/controls/operation_order_clamp.json
uv run python scripts/train/train.py configs/gsm8k/qwen/controls/operation_order_ce.json
uv run python scripts/controls/gsm8k_operation_order.py records/gsm8k/operation_order
```

Records: `records/gsm8k/oracle_programs/` and `records/gsm8k/operation_order/scores.json`.

The analysis scripts write into the `records/` directories above, so a rerun replaces the released
records with new ones. The per-example rows of the Super-CLEVR and CUB-200 runs of this section are
not included because of their size; their summaries are.

## Notes

- The results table reports the mean of three seeds for each method, except the cells that the
  table marks as one run. Intervals are paired bootstraps over test examples.

## Citation

```bibtex
@misc{davis2026space,
  title  = {Calibrated Tool Use via Learned Adapters to Compiled Neural Programs},
  author = {Davis, Tony and Shu, Tianmin and Huang, Chien-Ming},
  year   = {2026},
  note   = {Preprint}
}
```

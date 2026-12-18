# Runs behind the reported tables

Each row is one evaluation whose per-example records reproduce printed table cells (`records/table_cells.json` lists the cells). For a zero-shot row the training config only provides the untrained step-0 checkpoint.

| Dataset | Backbone | Method | Budget | Evaluation config | Training config | Records |
|---|---|---|---|---|---|---|
| clutrr | gemma | GRPO | iso-clock | `configs/clutrr/gemma/eval/grpo_clock.json` | `configs/clutrr/gemma/train/grpo.json` | `records/clutrr/gemma/grpo_clock` |
| clutrr | gemma | GRPO | iso-data | `configs/clutrr/gemma/eval/grpo.json` | `configs/clutrr/gemma/train/grpo.json` | `records/clutrr/gemma/grpo` |
| clutrr | gemma | SFT | iso-clock | `configs/clutrr/gemma/eval/sft_clock.json` | `configs/clutrr/gemma/train/sft.json` | `records/clutrr/gemma/sft_clock` |
| clutrr | gemma | SFT | iso-data | `configs/clutrr/gemma/eval/sft.json` | `configs/clutrr/gemma/train/sft.json` | `records/clutrr/gemma/sft` |
| clutrr | gemma | SPACE | iso-data | `configs/clutrr/gemma/eval/space.json` | `configs/clutrr/gemma/train/space.json` | `records/clutrr/gemma/space` |
| clutrr | gemma | zero-shot | zero-shot | `configs/clutrr/gemma/eval/zero_shot.json` | `configs/clutrr/gemma/train/grpo_plain_text.json` | `records/clutrr/gemma/zero_shot` |
| clutrr | qwen | GRPO | iso-clock | `configs/clutrr/qwen/eval/grpo_clock.json` | `configs/clutrr/qwen/train/grpo.json` | `records/clutrr/qwen/grpo_clock` |
| clutrr | qwen | GRPO | iso-data | `configs/clutrr/qwen/eval/grpo.json` | `configs/clutrr/qwen/train/grpo.json` | `records/clutrr/qwen/grpo` |
| clutrr | qwen | SFT | iso-clock | `configs/clutrr/qwen/eval/sft_clock.json` | `configs/clutrr/qwen/train/sft.json` | `records/clutrr/qwen/sft_clock` |
| clutrr | qwen | SFT | iso-data | `configs/clutrr/qwen/eval/sft.json` | `configs/clutrr/qwen/train/sft.json` | `records/clutrr/qwen/sft` |
| clutrr | qwen | SPACE | iso-data | `configs/clutrr/qwen/eval/space.json` | `configs/clutrr/qwen/train/space.json` | `records/clutrr/qwen/space` |
| clutrr | qwen | zero-shot | zero-shot | `configs/clutrr/qwen/eval/zero_shot.json` | `configs/clutrr/qwen/train/grpo_plain_text.json` | `records/clutrr/qwen/zero_shot` |
| cub | gemma | GRPO | iso-clock | `configs/cub/gemma/eval/grpo_clock.json` | `configs/cub/gemma/train/grpo.json` | `records/cub/gemma/grpo_clock` |
| cub | gemma | SFT | iso-clock | `configs/cub/gemma/eval/sft_live_clock.json` | `configs/cub/gemma/train/sft.json` | `records/cub/gemma/sft_live_clock` |
| cub | gemma | SFT | iso-data | `configs/cub/gemma/eval/sft.json` | `configs/cub/gemma/train/sft.json` | `records/cub/gemma/sft` |
| cub | gemma | SPACE | iso-data | `configs/cub/gemma/train/space.json` | `configs/cub/gemma/train/space.json` | `records/cub/gemma/space` |
| cub | gemma | zero-shot | zero-shot | `configs/cub/gemma/eval/zero_shot.json` | `configs/cub/gemma/train/sft_plain_text.json` | `records/cub/gemma/zero_shot` |
| cub | qwen | GRPO | iso-clock | `configs/cub/qwen/eval/grpo_clock.json` | `configs/cub/qwen/train/grpo.json` | `records/cub/qwen/grpo_clock` |
| cub | qwen | SFT | iso-clock | `configs/cub/qwen/eval/sft_live_clock.json` | `configs/cub/qwen/train/sft.json` | `records/cub/qwen/sft_live_clock` |
| cub | qwen | SFT | iso-data | `configs/cub/qwen/eval/sft.json` | `configs/cub/qwen/train/sft.json` | `records/cub/qwen/sft` |
| cub | qwen | SPACE | iso-data | `configs/cub/qwen/train/space.json` | `configs/cub/qwen/train/space.json` | `records/cub/qwen/space` |
| cub | qwen | zero-shot | zero-shot | `configs/cub/qwen/eval/zero_shot.json` | `configs/cub/qwen/train/sft.json` | `records/cub/qwen/zero_shot` |
| gsm8k | gemma | GRPO | iso-clock | `configs/gsm8k/gemma/eval/grpo_clock.json` | `configs/gsm8k/gemma/train/grpo.json` | `records/gsm8k/gemma/grpo_clock` |
| gsm8k | gemma | GRPO | iso-data | `configs/gsm8k/gemma/eval/grpo.json` | `configs/gsm8k/gemma/train/grpo.json` | `records/gsm8k/gemma/grpo` |
| gsm8k | gemma | SFT | iso-clock | `configs/gsm8k/gemma/eval/sft_clock.json` | `configs/gsm8k/gemma/train/sft.json` | `records/gsm8k/gemma/sft_clock` |
| gsm8k | gemma | SFT | iso-data | `configs/gsm8k/gemma/eval/sft.json` | `configs/gsm8k/gemma/train/sft.json` | `records/gsm8k/gemma/sft` |
| gsm8k | gemma | SPACE | iso-data | `configs/gsm8k/gemma/eval/space.json` | `configs/gsm8k/gemma/train/space.json` | `records/gsm8k/gemma/space` |
| gsm8k | gemma | zero-shot | zero-shot | `configs/gsm8k/gemma/eval/zero_shot.json` | `configs/gsm8k/gemma/train/grpo_plain_text.json` | `records/gsm8k/gemma/zero_shot` |
| gsm8k | qwen | GRPO | iso-clock | `configs/gsm8k/qwen/eval/grpo_clock.json` | `configs/gsm8k/qwen/train/grpo.json` | `records/gsm8k/qwen/grpo_clock` |
| gsm8k | qwen | GRPO | iso-data | `configs/gsm8k/qwen/eval/grpo.json` | `configs/gsm8k/qwen/train/grpo.json` | `records/gsm8k/qwen/grpo` |
| gsm8k | qwen | SFT | iso-clock | `configs/gsm8k/qwen/eval/sft_clock.json` | `configs/gsm8k/qwen/train/sft.json` | `records/gsm8k/qwen/sft_clock` |
| gsm8k | qwen | SFT | iso-data | `configs/gsm8k/qwen/eval/sft.json` | `configs/gsm8k/qwen/train/sft.json` | `records/gsm8k/qwen/sft` |
| gsm8k | qwen | SPACE | iso-data | `configs/gsm8k/qwen/eval/space.json` | `configs/gsm8k/qwen/train/space.json` | `records/gsm8k/qwen/space` |
| gsm8k | qwen | zero-shot | zero-shot | `configs/gsm8k/qwen/eval/zero_shot.json` | `configs/gsm8k/qwen/train/grpo_plain_text.json` | `records/gsm8k/qwen/zero_shot` |
| sat | gemma | GRPO | iso-data | `configs/sat/gemma/eval/grpo.json` | `configs/sat/gemma/train/grpo.json` | `records/sat/gemma/grpo` |
| sat | gemma | SFT | iso-data | `configs/sat/gemma/eval/sft.json` | `configs/sat/gemma/train/sft.json` | `records/sat/gemma/sft` |
| sat | gemma | SPACE | iso-data | `configs/sat/gemma/eval/space.json` | `configs/sat/gemma/train/space.json` | `records/sat/gemma/space` |
| sat | gemma | zero-shot | zero-shot | `configs/sat/gemma/eval/zero_shot.json` | `configs/sat/gemma/train/sft.json` | `records/sat/gemma/zero_shot` |
| sat | qwen | GRPO | iso-clock | `configs/sat/qwen/eval/grpo_clock.json` | `configs/sat/qwen/train/grpo.json` | `records/sat/qwen/grpo_clock` |
| sat | qwen | GRPO | iso-data | `configs/sat/qwen/eval/grpo.json` | `configs/sat/qwen/train/grpo.json` | `records/sat/qwen/grpo` |
| sat | qwen | SFT | iso-clock | `configs/sat/qwen/eval/sft_clock.json` | `configs/sat/qwen/train/sft.json` | `records/sat/qwen/sft_clock` |
| sat | qwen | SFT | iso-data | `configs/sat/qwen/eval/sft.json` | `configs/sat/qwen/train/sft.json` | `records/sat/qwen/sft` |
| sat | qwen | SPACE | iso-data | `configs/sat/qwen/eval/space.json` | `configs/sat/qwen/train/space.json` | `records/sat/qwen/space` |
| sat | qwen | zero-shot | zero-shot | `configs/sat/qwen/eval/zero_shot.json` | `configs/sat/qwen/train/grpo_plain_text.json` | `records/sat/qwen/zero_shot` |
| superclevr | gemma | GRPO | iso-clock | `configs/superclevr/gemma/eval/grpo_clock.json` | `configs/superclevr/gemma/train/grpo.json` | `records/superclevr/gemma/grpo_clock` |
| superclevr | gemma | GRPO | iso-data | `—` | `—` | `records/superclevr/gemma/grpo` |
| superclevr | gemma | SFT | iso-clock | `configs/superclevr/gemma/eval/sft_clock.json` | `configs/superclevr/gemma/train/sft.json` | `records/superclevr/gemma/sft_clock` |
| superclevr | gemma | SFT | iso-data | `—` | `—` | `records/superclevr/gemma/sft` |
| superclevr | gemma | SPACE | iso-data | `configs/superclevr/gemma/eval/space.json` | `configs/superclevr/gemma/train/space.json` | `records/superclevr/gemma/space` |
| superclevr | gemma | zero-shot | zero-shot | `configs/superclevr/gemma/eval/zero_shot.json` | `configs/superclevr/gemma/train/sft.json` | `records/superclevr/gemma/zero_shot` |
| superclevr | gemma | zero-shot | zero-shot | `configs/superclevr/gemma/eval/zero_shot_id.json` | `configs/superclevr/gemma/train/sft.json` | `records/superclevr/gemma/zero_shot_id` |
| superclevr | qwen | GRPO | iso-clock | `configs/superclevr/qwen/eval/grpo_clock.json` | `configs/superclevr/qwen/train/grpo.json` | `records/superclevr/qwen/grpo_clock` |
| superclevr | qwen | GRPO | iso-data | `configs/superclevr/qwen/eval/grpo.json` | `configs/superclevr/qwen/train/grpo.json` | `records/superclevr/qwen/grpo` |
| superclevr | qwen | SFT | iso-clock | `configs/superclevr/qwen/eval/sft_clock.json` | `configs/superclevr/qwen/train/sft.json` | `records/superclevr/qwen/sft_clock` |
| superclevr | qwen | SFT | iso-data | `configs/superclevr/qwen/eval/sft.json` | `configs/superclevr/qwen/train/sft.json` | `records/superclevr/qwen/sft` |
| superclevr | qwen | SPACE | iso-data | `configs/superclevr/qwen/eval/space.json` | `configs/superclevr/qwen/train/space.json` | `records/superclevr/qwen/space` |
| superclevr | qwen | zero-shot | zero-shot | `configs/superclevr/qwen/eval/zero_shot.json` | `configs/superclevr/qwen/train/grpo_plain_text.json` | `records/superclevr/qwen/zero_shot` |
| superclevr | qwen | zero-shot | zero-shot | `configs/superclevr/qwen/eval/zero_shot_id.json` | `configs/superclevr/qwen/train/grpo_plain_text.json` | `records/superclevr/qwen/zero_shot_id` |

"""CLUTRR adapter-GRPO tuning table: development accuracy at 32,768 presentations (selection) and training traces.

    uv run python scripts/controls/adapter_ablation_tuning.py BACKBONE
 Uses development predictions only (no test file is opened).
"""
import json
from pathlib import Path
import statistics
import sys

R = Path('runs/')
backbone = sys.argv[1]
rows = []
for run in sorted(R.glob(f'clutrr/{backbone}/controls/adapter_grpo/*_s0')):
    dev = run / 'checkpoints/step_0002048/validation.summary.json'
    if not dev.exists():
        continue
    metrics = json.loads(dev.read_text())['metrics']
    history = [json.loads(line) for line in (run / 'history.jsonl').read_text().splitlines()]
    steps = [h for h in history if 'reward' in h]
    tail = lambda key, a, b: statistics.mean(h[key] for h in steps[a:b])
    rows.append({'run': run.name, 'dev_soft': metrics['soft']['acc'], 'dev_commit': metrics['commit']['acc'],
                 'n_dev': metrics['soft']['n'], 'reward_first50': tail('reward', 0, 50), 'reward_last200': tail('reward', -200, None),
                 'uniform_first50': tail('uniform_groups', 0, 50), 'entropy_last200': tail('entropy', -200, None)})
rows.sort(key=lambda r: -r['dev_soft'])
for r in rows:
    print(f"{r['run']:40s} dev soft {r['dev_soft']:.3f} commit {r['dev_commit']:.3f} (n={r['n_dev']})  "
          f"reward {r['reward_first50']:.2f}->{r['reward_last200']:.2f}  uniform@start {r['uniform_first50']:.2f}  "
          f"entropy end {r['entropy_last200']:.3f}")
(Path('records/controls/adapter_ablation') / f'clutrr_tuning_{backbone}.json').write_text(json.dumps(rows, indent=1))

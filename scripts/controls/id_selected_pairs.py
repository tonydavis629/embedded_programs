"""Pair R4's independently ID-selected text checkpoints with ID-selected SPACE.

Selection is already frozen by the GPU jobs. This CPU report reads their saved
correctness only and never uses test results to choose a checkpoint.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl
from scripts.controls.common import atomic_json, append_result, paired_accuracy


def run(cfg):
    outputs, evidence = {}, {}
    for backbone, entries in cfg['sources'].items():
        summaries, scores = {}, {}
        for method, entry in entries.items():
            assert file_digest(entry['path']) == entry['sha256']
            summary = json.loads(Path(entry['path']).read_text())
            assert summary['status'] == 'complete'
            scored = summary['selected_test_scored']
            assert file_digest(scored['path']) == scored['sha256']
            mode = 'soft' if method == 'SPACE' else 'text'
            scores[method] = [r for r in read_jsonl(scored['path']) if r['readout'] == mode]
            summaries[method] = summary
        assert len({s['validation_ids_sha256'] for s in summaries.values()}) == 1
        assert len({frozenset(r['id'] for r in rows) for rows in scores.values()}) == 1
        evidence[backbone] = {m: {
            'checkpoint': s['selected']['checkpoint'],
            'development_accuracy': s['selected']['dev_accuracy'],
            'test_scored': s['selected_test_scored'],
        } for m, s in summaries.items()}
        outputs[backbone] = {}
        for method, rows in scores.items():
            outputs[backbone][method] = {}
            for split, selected in [('all', rows), ('ID', [r for r in rows if r['length'] <= 4]),
                                    ('OOD', [r for r in rows if r['length'] >= 5])]:
                outputs[backbone][method][split] = paired_accuracy(selected, scores['SPACE'], cfg)
    result = {'status': 'complete', 'config': cfg, 'comparisons': outputs, 'evidence': evidence,
              'source_sha256': file_digest(__file__),
              'scope': 'All three methods selected on the same 128 ID-development questions, with earliest-step tie breaking and a 32768-presentation ceiling. Paired CIs condition on these trained seeds and selections.'}
    atomic_json(Path(cfg['output_dir']) / 'summary.json', result)
    lines = [result['scope']]
    for backbone, methods in outputs.items():
        for method in ['SFT', 'GRPO']:
            r = methods[method]['OOD']
            ci = r['delta_vs_space_soft']
            lines.append(f"{backbone} {method} OOD {100*r['accuracy']:.2f}% vs selected SPACE Soft "
                         f"{100*r['reference_accuracy']:.2f}%; paired delta {100*ci['mean']:+.2f} pp, "
                         f"95% CI [{100*ci['low']:+.2f},{100*ci['high']:+.2f}] pp (n={r['n']}).")
    append_result(cfg, ' '.join(lines))
    print(json.dumps(outputs), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())})

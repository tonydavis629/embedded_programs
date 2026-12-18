"""Reconstruct SAT training eligibility without invoking any held-out metric helper."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from transformers import AutoTokenizer
from embedded_programs.evaluation.paper_study.data import digest, file_digest, read_jsonl, write_jsonl
from embedded_programs.evaluation.paper_study.engine import dump
from embedded_programs.sat.reader.training import ExtractorConfig, _gen_cfg, prepare


def run(cfg):
    began = time.monotonic()
    out = Path(cfg['output_dir'])
    if (out / 'summary.json').exists():
        raise ValueError('eligibility audit already completed')
    result = {'config': cfg, 'started_at_utc': datetime.now(timezone.utc).isoformat(),
              'families': {}, 'source_sha256': file_digest(__file__)}
    for family, path in cfg['sources'].items():
        original = json.loads(Path(path).read_text())
        settings = ExtractorConfig(**original)
        tokenizer = AutoTokenizer.from_pretrained(settings.base_model_name_or_path, local_files_only=True)
        rows = read_jsonl(settings.train_data)
        # This is deliberately training-only: prepare reads clause supervision.
        items = prepare(rows, tokenizer, _gen_cfg(settings), settings.max_seq_len)
        ids = {item['id'] for item in items}
        if len(ids) != len(items):
            raise ValueError('duplicate SAT training IDs')
        metadata = [{'id': item['id'], 'tokens': len(item['ids']), 'clauses': item['C']} for item in items]
        metrics = json.loads((Path(path).parent / 'final_metrics.json').read_text())
        buckets = metrics['per_clause']['by_bucket']
        final_balanced = sum(buckets.values()) / len(buckets)
        final_selected = final_balanced >= metrics['best_overall']
        result['families'][family] = {'training_config': original,
            'training_config_sha256': file_digest(path), 'training_data_sha256': file_digest(settings.train_data),
            'canonical_training_preparation_sha256': file_digest('embedded_programs/sat/reader/training.py'),
            'raw_training_rows': len(rows), 'eligible_training_rows': len(items),
            'dropped_training_ids': [row['id'] for row in rows if row['id'] not in ids],
            'eligible': write_jsonl(out / f'{family}.eligible.jsonl', metadata),
            'ordered_training_ids_sha256': digest([item['id'] for item in items]),
            'nominal_complete_training_presentations': len(items) * settings.epochs,
            'final_balanced_development_score': final_balanced,
            'recorded_best_balanced_development_score': metrics['best_overall'],
            'final_selected_by_recorded_training_rule': final_selected,
            'selected_checkpoint_presentations': len(items) * settings.epochs if final_selected else None,
            'selection_provenance': 'Original trainer saves final weights when final balanced score >= best inline score. Otherwise selected inline step requires separate evidence.',
            'scope': 'Reconstruction with current canonical tokenizer/span preparation and archived training configuration; training annotations only.'}
        dump(out / 'run.json', result | {'status': 'auditing'})
        print(json.dumps({family: {k: v for k, v in result['families'][family].items()
              if k in ('raw_training_rows', 'eligible_training_rows', 'selected_checkpoint_presentations',
                       'final_selected_by_recorded_training_rule')}}), flush=True)
    result.update(status='complete', wall_seconds=time.monotonic() - began,
                  finished_at_utc=datetime.now(timezone.utc).isoformat())
    dump(out / 'summary.json', result)
    dump(out / 'run.json', result)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('config', type=Path)
    args = ap.parse_args()
    run(json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())})

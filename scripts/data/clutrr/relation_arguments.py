"""Rewrite the CLUTRR training argument targets as a relation list.

The chain's names and order are public inputs, so the argument target keeps only the relation of
each edge: `relations = ["daughter", "brother"]`. Writes the new arguments file and a copy of the
split manifest that points to it; inputs and answers are unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from embedded_programs.evaluation.paper_study.data import read_jsonl, write_jsonl


def main(cfg, config_path):
    rows = [row | {'tool_target': 'relations = ' + json.dumps(row['edge_relations'])}
            for row in read_jsonl(cfg['source_arguments'])]
    manifest = json.loads(Path(cfg['source_manifest']).read_text())
    manifest['provenance'] |= {'argument_format_config': str(Path(config_path).resolve()),
                               'argument_format': cfg['tool_format']}
    manifest['splits']['train']['arguments'] = write_jsonl(cfg['target_arguments'], rows)
    Path(cfg['target_manifest']).write_text(json.dumps(manifest, indent=2))
    print(f"{len(rows)} argument targets -> {cfg['target_arguments']}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    main(json.loads(args.config.read_text()), args.config)

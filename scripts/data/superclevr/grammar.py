"""Freeze the public program vocabulary; this command never opens example labels."""
import argparse
import json
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.evaluation.paper_study.engine import dump
from embedded_programs.superclevr.data.grammar import extension_keys, template_key
from embedded_programs.superclevr.program.belief_executor import plan_of
from embedded_programs.superclevr.program.program_inventory import Inventory, save_inventory


def prepare(cfg):
    out = Path(cfg['output_dir'])
    if (out / 'manifest.json').exists():
        raise ValueError('public grammar already frozen; do not overwrite its provenance')
    out.mkdir(parents=True, exist_ok=True)
    keys, sources, n_templates = extension_keys(), [], 0
    for name in cfg['template_files']:
        url = f"https://raw.githubusercontent.com/{cfg['repository']}/{cfg['commit']}/question_generation/CLEVR_1.0_templates/{name}.json"
        path = out / (name + '.json')
        if not path.exists():
            path.write_bytes(urllib.request.urlopen(url).read())
        templates = json.loads(path.read_text())
        keys.update(template_key(t['nodes']) for t in templates)
        n_templates += len(templates)
        sources.append({'url': url, 'path': str(path), 'sha256': file_digest(path), 'templates': len(templates)})
    keys = sorted(keys)
    inventory = Inventory(keys, [0] * len(keys))
    for key in keys:
        plan_of(key)  # certify that the static vocabulary uses supported executor forms
    path = out / 'inventory.json'
    save_inventory(inventory, path)
    manifest = {'config': cfg, 'sources': sources, 'n_public_templates': n_templates,
        'n_skeletons': len(keys), 'inventory': {'path': str(path), 'sha256': file_digest(path)},
        'reference_examples_accessed': False, 'empirical_program_counts_used': False,
        'shared_prior': 'public generator syntax only; free typed argument values; no question-to-template mapping',
        'extension_sources': {str(p): file_digest(p) for p in (
            Path('embedded_programs/superclevr/data/generator.py'),
            Path('embedded_programs/superclevr/data/grammar.py'))}}
    dump(out / 'manifest.json', manifest)
    print(json.dumps({k: manifest[k] for k in ('n_public_templates', 'n_skeletons', 'inventory')}, indent=1))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    prepare(json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())})

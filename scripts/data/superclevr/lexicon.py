"""Freeze the public surface forms of DSL values; this command never opens example labels.

Sources: the public Super-CLEVR ``synonyms.json`` (size and material words), the declared
generator's category nouns (the same generator whose syntax defines the public grammar), and
its English plural rule. Values keep their own name as a form; the program adapter adds these.
"""
import argparse
import json
from pathlib import Path
import sys
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.evaluation.paper_study.engine import dump
from embedded_programs.superclevr.data.dataset import FILTER_VALUES
from embedded_programs.superclevr.data.generator import CATEGORY_WORDS, plural


def prepare(cfg):
    out = Path(cfg['output_dir'])
    if (out / 'manifest.json').exists():
        raise ValueError('public lexicon already frozen; do not overwrite its provenance')
    out.mkdir(parents=True, exist_ok=True)
    url = f"https://raw.githubusercontent.com/{cfg['repository']}/{cfg['commit']}/question_generation/synonyms.json"
    source = out / 'synonyms.json'
    if not source.exists():
        source.write_bytes(urllib.request.urlopen(url).read())
    synonyms = json.loads(source.read_text())
    forms = {}
    for attribute in ('size', 'material'):
        for value in FILTER_VALUES[attribute]:
            forms[value] = [w for w in synonyms.get(value, []) if w != value]
    for value in FILTER_VALUES['shape']:
        nouns = [value] + [w for w in CATEGORY_WORDS.get(value, ()) if w != value]
        forms[value] = nouns[1:] + [plural(n) for n in nouns]
    path = out / 'lexicon.json'
    path.write_text(json.dumps(forms, indent=1, sort_keys=True))
    dump(out / 'manifest.json', {'config': cfg, 'sources': [{'url': url, 'path': str(source),
        'sha256': file_digest(source)}], 'generator_category_nouns': {k: list(v) for k, v in CATEGORY_WORDS.items()},
        'plural_rule': 'noun + es if it ends in s, else noun + s', 'lexicon': {'path': str(path),
        'sha256': file_digest(path)}, 'reference_examples_accessed': False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    prepare(cfg | {'config_path': str(args.config.resolve())})

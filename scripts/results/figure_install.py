"""Install rendered figures, refusing to replace one that a different config produced.

`paper/figures/` is not in Git, so a figure installed from the wrong config leaves no trace:
the file is simply replaced and the paper builds cleanly with the wrong artwork. This happened
on 2026-09-21, when Figure 4 was rebuilt from a stale config whose panels were CLUTRR only and
the Super-CLEVR panel disappeared from the PDF.

Each destination directory keeps a `provenance.json` naming the config that installed every
file in it. Installing from another config raises, unless the config says `replace_source`,
which is the deliberate way to hand a figure to a new source.
"""
import json
from pathlib import Path

LEDGER = 'provenance.json'


def install(cfg, out):
    """Copy each rendered file named by `cfg['install']` to its destination in the paper."""
    source = cfg.get('config_path')
    source = str(Path(source).resolve()) if source else None
    for name, destination in cfg['install'].items():
        destination = Path(destination)
        destination.parent.mkdir(parents=True, exist_ok=True)
        ledger = destination.parent / LEDGER
        record = json.loads(ledger.read_text()) if ledger.exists() else {}
        previous = (record.get(destination.name) or {}).get('config')
        # Configs are timestamped and immutable, so the ordinary way to update a figure is a new
        # config derived from the installed one. That succession is allowed when the new config
        # declares its ancestor; an unrelated config is what this refuses.
        ancestors = {str(Path(cfg[key]).resolve()) for key in ('source_config', 'previous_config')
                     if cfg.get(key)}
        if previous and source and previous != source and previous not in ancestors \
                and not cfg.get('replace_source'):
            raise ValueError(
                f'{destination.name} was installed from {previous}, not {source}. '
                'Render from that config, name it in "source_config" if this one supersedes it, '
                'or set "replace_source": true.')
        rendered = (out / name).read_bytes()
        if not destination.exists() or destination.read_bytes() != rendered:
            destination.write_bytes(rendered)
        record[destination.name] = {'config': source, 'output_dir': str(out)}
        content = json.dumps(record, indent=2, sort_keys=True) + '\n'
        if not ledger.exists() or ledger.read_text() != content:
            ledger.write_text(content)

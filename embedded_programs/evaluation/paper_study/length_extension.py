"""Continue completed constant-rate studies without changing their scientific recipe."""
import json
from pathlib import Path

from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.evaluation.paper_study.protocol import verify_resume


def load_extension(cfg):
    """Return the terminal checkpoint and its ledger; never modify the source run.

    The source summary is an explicit hash-pinned input. Optimizer/RNG state and
    accumulated costs come from its terminal checkpoint, not its development winner.
    """
    descriptor = cfg['extend_from']
    source = Path(descriptor['path'])
    if source.name != 'summary.json' or file_digest(source) != descriptor['sha256']:
        raise ValueError('length-only extension requires a verified completed summary')
    summary = json.loads(source.read_text())
    old = summary['config']
    mutable = {'output_dir', 'device', 'config_path', 'resume', 'extend_from',
               'max_steps', 'data_marks', 'stop_after_presentations', 'cap_seconds',
               'equal_data_target', 'checkpoint_selection', 'equal_data_design',
               'accounting_note', 'extension_note', 'clock_marks_file', 'clock_marks', 'snapshot_steps'}
    recipe = lambda c: {k: v for k, v in c.items() if k not in mutable}
    if (cfg.get('resume') or old.get('time_schedule') or cfg.get('time_schedule')
            or old.get('update_schedule') or cfg.get('update_schedule')
            or recipe(cfg) != recipe(old)):
        raise ValueError('length-only extension changed the frozen constant-rate recipe')
    if Path(cfg['output_dir']).resolve() == source.parent.resolve():
        raise ValueError('length-only extension must preserve the completed source directory')
    budget = summary['budget']
    if (cfg['max_steps'] <= summary['step']
            or cfg.get('stop_after_presentations', float('inf')) <= budget['examples']
            or cfg['cap_seconds'] < old['cap_seconds']):
        raise ValueError('length-only extension must increase the horizon without reducing its cap')
    ledger_path = source.parent / 'accounting.json'
    ledger = json.loads(ledger_path.read_text())
    terminal = json.loads((source.parent / 'latest_checkpoint.json').read_text())
    verify_resume(ledger, checkpoint_step=terminal['step'])
    directory = Path(terminal['path'])
    metadata = json.loads((directory / 'metadata.json').read_text())
    if terminal['step'] != summary['step'] or metadata['budget'] != budget:
        raise ValueError('length-only extension source is not its completed terminal checkpoint')
    lineage = {'summary': descriptor, 'step': terminal['step'], 'checkpoint': str(directory),
               'accounting_sha256': file_digest(ledger_path), 'budget': budget,
               'checkpoint_files': {p.name: file_digest(p) for p in directory.iterdir()
                                    if p.suffix == '.pt' or p.name == 'metadata.json'},
               'scope': 'Terminal weights, optimizer and RNG retained; training length only changed.'}
    # Development selections under the old cap are provenance, not selections
    # under the new cap. Their time remains included in the ledger's totals.
    lineage['previous_selection'] = ledger['selection']
    ledger['selection'] = []
    return directory, ledger, lineage

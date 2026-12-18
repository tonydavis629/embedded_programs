"""A late validation result cannot enter the deadline-frozen speaker choice."""
import json

import pytest


def test_cutoff_uses_completed_validation_clock(tmp_path):
    from scripts.eval.result_tokens.cub_reader_lora_select import eligible_candidates
    candidates = []
    for name, finished in [('early', '18:39:59'), ('boundary', '18:40:00'),
                           ('late', '18:40:01'), ('unfinished', None)]:
        directory = tmp_path / name
        directory.mkdir()
        if finished:
            (directory / 'clock.json').write_text(json.dumps({
                'status': 'complete', 'finished_at_utc': f'2026-09-25T{finished}+00:00'}))
        candidates.append({'training_dir': name, 'validation_dir': str(directory)})
    ready, excluded = eligible_candidates(candidates, '2026-09-25T18:40:00+00:00')
    assert [c['training_dir'] for c in ready] == ['early', 'boundary']
    assert [c['training_dir'] for c in excluded] == ['late', 'unfinished']


def test_remote_completion_clock_must_match_verified_hash(tmp_path):
    from scripts.eval.result_tokens.cub_reader_lora_select import eligible_candidates
    clock = tmp_path / 'clock.json'
    clock.write_text('{}')
    candidate = {'training_dir': 'remote', 'validation_dir': str(tmp_path),
                 'validation_clock': {'path': str(clock), 'sha256': 'wrong'}}
    with pytest.raises(ValueError, match='clock changed'):
        eligible_candidates([candidate], '2026-09-25T18:40:00+00:00')

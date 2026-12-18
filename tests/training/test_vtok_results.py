import hashlib
import json

from scripts.results.result_token_table import readback_record, retention_tex, retention_values


def write_summary(tmp_path, name, *, before, final, stages, resume_from=None):
    directory = tmp_path / name
    directory.mkdir()
    result = {
        'config': {'entry': {'task': 'cub', 'family': 'gemma'}},
        'before_general': {'perplexity': before, 'scored_tokens': 10},
        'final_general_validation': {'perplexity': final, 'scored_tokens': 10},
        'final_general_test': {'perplexity': final + 1, 'scored_tokens': 10},
        'history': [{'stage': stage} for stage in stages],
    }
    if resume_from:
        result['config']['resume_from'] = str(resume_from.parent)
    path = directory / 'summary.json'
    path.write_text(json.dumps(result))
    return path


def test_retention_follows_all_resumes_but_counts_inherited_history_once(tmp_path):
    mixed = ['mixed_recovery_1', 'mixed_recovery_1']
    root = write_summary(tmp_path, 'root', before=83.56, final=12, stages=mixed)
    middle = write_summary(tmp_path, 'middle', before=12, final=11,
                           stages=mixed + ['readback_training'], resume_from=root)
    final = write_summary(tmp_path, 'final', before=11, final=11.48,
                          stages=mixed + ['readback_training', 'result_replay'],
                          resume_from=middle)
    record = readback_record(final)
    assert retention_values(record) == ([83.56, 11.48, 12.48], 2)
    assert record['result']['before_general']['perplexity'] == 11
    tex = retention_tex([record])
    assert 'CUB 83.56/11.48/12.48 (2 mixed-recovery updates)' in tex
    for path in (root, middle, final):
        assert str(path) in tex
        assert hashlib.sha256(path.read_bytes()).hexdigest() in tex


def test_retention_without_resume_uses_own_baseline(tmp_path):
    path = write_summary(tmp_path, 'fresh', before=10, final=11, stages=['readback_training'])
    assert retention_values(readback_record(path)) == ([10, 11, 12], 0)

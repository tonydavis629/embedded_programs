"""Paired comparisons align public identities rather than JSONL row positions."""
import pytest

from scripts.eval.cub_reader_lora.report import compare


def test_pairing_is_order_invariant_and_preserves_discordance():
    rows = [{'id': str(i), 'group': f'cub_image:{i}', 'correct': c}
            for i, c in enumerate([True, False, True, False])]
    result = compare(rows, list(reversed(rows)), n_boot=100)
    assert result['delta_ci']['low'] == result['delta_ci']['high'] == 0
    assert result['n'] == 4
    with pytest.raises(ValueError, match='pool'):
        compare(rows, rows[:-1], n_boot=100)

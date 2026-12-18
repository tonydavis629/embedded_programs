"""Publication builds contain attention visualizations only, for either backbone."""

import pytest

from scripts.eval.cub_attention.build_attention_figure import render_figure


@pytest.mark.parametrize('backbone', ['gemma4_e4b_it', 'qwen35_4b'])
def test_figure_is_visualization_only(backbone):
    tex = render_figure({'config': {'vlm': f'/models/{backbone}'}, 'arms': {
        'exact': {'accuracy': .218, 'rank': .669, 'species_accuracy': .757}}})
    assert 'fig_cub_attention_maps.png' in tex
    assert '(b)' not in tex and '(c)' not in tex
    assert '0.218' not in tex and '0.669' not in tex and '0.757' not in tex
    assert 'part-assignment' not in tex and 'species accuracy' not in tex

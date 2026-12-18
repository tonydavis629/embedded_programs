"""Queued plotters accept launcher metadata but never overwrite a finished render."""
import json

import pytest


def test_supervised_space_curve_cannot_use_an_answer_only_label():
    from scripts.results.main_results_figure import readout_label
    training = {'method': 'SPACE', 'supervision': {'program': 'direct', 'answers': True,
                'program_sources': ['training programs'], 'inherited': []}}
    assert readout_label(training, 'soft') == 'SPACE, program-supervised Soft'
    assert readout_label(training, 'commit') == 'SPACE, program-supervised Commit'
    training['supervision']['program'] = 'none'
    assert readout_label(training, 'soft') == 'SPACE Soft'


def test_explicit_data_view_keeps_terminal_baselines_without_data_save_tag(tmp_path, monkeypatch):
    from scripts.results import main_results_figure as make_training_time
    scored = tmp_path / 'scored.jsonl'
    scored.write_text(json.dumps({'id': '1', 'group': 'scene:1', 'readout': 'text',
                                  'correct': True, 'conf': .8}) + '\n')
    summary = tmp_path / 'summary.json'
    payload = {'training_config': {'method': 'SFT'}, 'evaluations': [
        {'checkpoint': {'examples': 8192, 'seconds': 120., 'marks': ['pilot_final']},
         'views': ['data_8192'], 'splits': {'test_big': {'raw_scored': {'path': str(scored)}}}}]}
    summary.write_text(json.dumps(payload))
    monkeypatch.setattr(make_training_time, 'pool_metrics', lambda rows, rule: {'ood_accuracy': 1.})
    entry = {'summary': str(summary), 'backbone': 'Qwen3.5-4B'}
    points = make_training_time.series(entry, {'split': 'test_big'}, [])
    assert points['SFT'][0]['examples'] == 8192
    payload['evaluations'][0]['views'] = ['compute_100']
    summary.write_text(json.dumps(payload))
    assert make_training_time.series(entry, {'split': 'test_big'}, []) == {}


def test_independent_relaunch_is_not_connected_to_the_original_learning_curve(monkeypatch):
    from scripts.results import main_results_figure as plotter
    import matplotlib.pyplot as plt
    rows = [{'examples': n, 'minutes': n, 'ood_accuracy': .3, 'low': .2, 'high': .4,
             'ece': .1, 'trajectory': run}
            for n, run in [(1, 'original'), (2, 'original'), (3, 'relaunch'), (4, 'relaunch')]]
    monkeypatch.setattr(plotter, 'series', lambda *_: {'SPACE Soft': rows})
    fig, axes = plt.subplots(2, 1)
    plotter.draw_curves(*axes, {'title': 'Test', 'ood': {}, 'evaluations': [
        {'backbone': 'Qwen3.5-4B'}]}, [])
    for axis in axes:
        traces = [list(line.get_xdata()) for line in axis.lines
                  if line.get_color() == plotter.STYLES['SPACE Soft'][0] and len(line.get_xdata()) > 1]
        assert [1, 2] in traces and [3, 4] in traces
        assert [1, 2, 3, 4] not in traces
    plt.close(fig)


@pytest.mark.parametrize('kind', ['training', 'domain'])
def test_render_in_preallocated_queue_directory_and_preserve_finished_results(tmp_path, kind):
    from scripts.results import main_results_figure as make_training_time, domain_figure as make_domain_figure
    out = tmp_path / 'render'
    out.mkdir()
    (out / 'launcher.json').write_text('{"pid": 123}\n')
    if kind == 'training':
        render = make_training_time.run
        panels = [{'title': 'Toy test', 'ood': {}, 'evaluations': [], 'references': []}]
    else:
        source = tmp_path / 'accuracy.json'
        source.write_text(json.dumps({'acc': .5}))
        render = make_domain_figure.run
        panels = [{'key': 'toy', 'title': 'Toy test', 'groups': [
            {'key': 'toy_qwen', 'backbone': 'Qwen3.5-4B', 'arms': [
                {'kind': 'json', 'label': 'SPACE Soft', 'path': str(source), 'keys': ['acc']}]}]}]
    cfg = {'output_dir': str(out), 'panels': panels, 'install': {}}
    render(cfg)
    assert json.loads((out / 'launcher.json').read_text())['pid'] == 123
    before = (out / 'summary.json').read_bytes()
    with pytest.raises(ValueError, match='already rendered'):
        render(cfg)
    assert (out / 'summary.json').read_bytes() == before

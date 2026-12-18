"""Training part labels bind only to geometrically matched public listing slots."""
import json

from embedded_programs.superclevr.data.arguments import part_targets, tool_target


def test_reordered_objects_bind_by_box_and_shape_without_inventing_unmatched_labels():
    objects = [{'shape': 'sedan'}, {'shape': 'truck'}, {'shape': 'sedan'}]
    listing = {'objects': objects, 'boxes': [[20, 0, 30, 10], [40, 0, 50, 10], [0, 0, 10, 10]]}
    attrs = {'color': 'blue', 'material': 'metal', 'size': 'small'}
    scene = {'objects': [
        {'shape': 'sedan', 'bbox': [0, 0, 10, 10], 'parts': {'hood': attrs}},
        {'shape': 'sedan', 'bbox': [20, 0, 10, 10], 'parts': {'roof': attrs}},
        {'shape': 'sedan', 'bbox': [40, 0, 10, 10], 'parts': {'hood': attrs}}]}
    overrides, matches, stats = part_targets(listing, scene, min_iou=.25)
    assert matches == [[0, 1], [2, 0]]
    assert overrides == [[0, 'roof', 'blue', 'metal', 'small'], [2, 'hood', 'blue', 'metal', 'small']]
    assert stats['unmatched_listing_objects'] == 1 and stats['unmatched_reference_objects'] == 1
    target = json.loads(tool_target(['scene', 'count'], overrides))
    assert set(target) == {'program', 'parts'}


def test_empty_or_distant_listings_keep_program_only_targets():
    scene = {'objects': [{'shape': 'sedan', 'bbox': [100, 100, 10, 10], 'parts': {}}]}
    for listing in ({'objects': [], 'boxes': []}, {'objects': [{'shape': 'sedan'}], 'boxes': [[0, 0, 1, 1]]}):
        overrides, matches, _ = part_targets(listing, scene, min_iou=.25)
        assert overrides == matches == []
        assert json.loads(tool_target(['scene', 'count'], overrides))['program'] == ['scene', 'count']


def test_preparation_records_completed_train_only_targets_from_fresh_listings(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from embedded_programs.evaluation.paper_study.data import file_digest, write_jsonl, read_jsonl
    from scripts.data.superclevr import arguments as module

    def frozen_json(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return str(path)

    inputs = write_jsonl(tmp_path / 'inputs.jsonl', [
        {'id': 'q1', 'input': {'image_index': 1}, 'metadata': {'group': '1'}}])
    arguments = write_jsonl(tmp_path / 'programs.jsonl', [{'id': 'q1', 'program': ['scene', 'count']}])
    scenes = write_jsonl(tmp_path / 'scenes.jsonl', [{'image_index': 1, 'objects': [
        {'shape': 'sedan', 'bbox': [0, 0, 10, 10],
         'parts': {'hood': {'color': 'blue', 'material': 'metal', 'size': 'small'}}}]}])
    listings = frozen_json('fresh_listings.json', {'1': {'objects': [{'shape': 'sedan'}],
                                                       'boxes': [[0, 0, 10, 10]]}})
    audit = frozen_json('input_audit.json', {'splits': {'train': {'listings': {
        'path': listings, 'sha256': file_digest(listings)}}, 'validation': {'path': '/absent/evaluation'}}})
    manifest = {'provenance': {}, 'splits': {'train': {'inputs': inputs, 'arguments': arguments,
        'answers': {'path': '/absent/answers'}}, 'validation': {'inputs': {'path': '/absent/validation'}}}}
    cfg = {'output_dir': str(tmp_path / 'out'), 'manifest': frozen_json('manifest.json', manifest),
        'training_scenes': scenes['path'], 'public_grammar': frozen_json('grammar.json', {}),
        'input_audit': audit, 'min_iou': .25, 'device': 'cpu'}
    monkeypatch.setattr(module, 'load_public_inventory', lambda _: SimpleNamespace(encode=lambda program: None))
    module.prepare(cfg)
    target = json.loads(read_jsonl(tmp_path / 'out/train.arguments.jsonl')[0]['tool_target'])
    assert target['parts'] == [[0, 'hood', 'blue', 'metal', 'small']]
    result = json.loads((tmp_path / 'out/summary.json').read_text())
    assert result['status'] == 'complete' and result['wall_seconds'] >= 0
    assert result['training_questions'] == result['covered_training_programs'] == 1
    assert not result['reference_answers_accessed'] and not result['evaluation_reference_arguments_accessed']
    assert result['sources'][listings] == file_digest(listings)

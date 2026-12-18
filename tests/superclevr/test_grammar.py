"""Program vocabulary comes from public generator schemas, not example annotations."""
from embedded_programs.superclevr.data.grammar import template_key, extension_keys
from embedded_programs.superclevr.program.program_inventory import parse_skeleton


def test_public_macro_expansion_preserves_relation_and_terminal():
    nodes = [{'type': 'scene', 'inputs': []}, {'type': 'filter_unique', 'inputs': [0]},
             {'type': 'relate_filter_unique', 'inputs': [1]}, {'type': 'query_size', 'inputs': [2]}]
    assert template_key(nodes) == 'scene unique relate unique query_size'


def test_shared_scene_nodes_expand_into_independent_program_tree_branches():
    nodes = [{'type': 'scene', 'inputs': []}, {'type': 'filter_count', 'inputs': [0]},
             {'type': 'filter_count', 'inputs': [0]}, {'type': 'less_than', 'inputs': [1, 2]}]
    assert template_key(nodes) == 'scene count scene count less_than'


def test_public_extensions_cover_declared_parts_and_five_hop_shapes():
    keys = extension_keys()
    deep = 'scene unique ' + 'relate unique ' * 5 + 'query_color'
    assert deep in keys
    assert 'scene parts_role owners count' in keys
    assert 'scene unique part_of query_pcolor scene unique part_of query_pcolor equal_color' in keys
    assert all(parse_skeleton(k).n_blocks <= 6 for k in keys)

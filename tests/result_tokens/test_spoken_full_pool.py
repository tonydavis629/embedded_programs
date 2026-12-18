"""Continuation must preserve the full public pool and reject invalid sample reuse."""
import pytest
from embedded_programs.result_tokens.end_to_end import generation_rows, replay_differences, merge_generations


def test_explicit_generation_ids_preserve_order_and_exclude_reused_rows():
    rows=[{'id':str(i)} for i in range(4)]
    assert generation_rows(rows, {'row_ids':['3','1']}) == [rows[3],rows[1]]
    with pytest.raises(ValueError): generation_rows(rows, {'row_ids':['1','1']})
    with pytest.raises(ValueError): generation_rows(rows, {'row_ids':['5']})


def test_reuse_requires_identical_spoken_program_and_emission_state():
    old=[{'id':'1','spoken_answer':'red','solver_answer':'red','solver_total_mass':1.}]
    assert replay_differences(old,old)==[]
    assert replay_differences(old,[dict(old[0],spoken_answer='blue')])==['1']
    assert replay_differences(old,[dict(old[0],solver_total_mass=0.)])==['1']


def test_merge_covers_each_full_pool_id_exactly_once():
    assert [r['id'] for r in merge_generations(['b','a'],[{'id':'a'}],[{'id':'b'}])]==['b','a']
    with pytest.raises(ValueError):merge_generations(['a','b'],[{'id':'a'}],[])
    with pytest.raises(ValueError):merge_generations(['a'],[{'id':'a'}],[{'id':'a'}])

"""Text calls execute only predicted programs and part arguments against public inputs."""
import json
from types import SimpleNamespace

from embedded_programs.superclevr.tool import SuperClevrTool
from embedded_programs.superclevr.program.program_inventory import Inventory
from embedded_programs.superclevr.reader.listing_belief import listing_belief


def tool():
    listing = {'text': 'public generated listing', 'objects': [{'shape': 'sedan', 'color': 'red',
        'size': 'small', 'material': 'metal', 'centre': [10, 10], 'bottom': 20, 'belief': {}}]}
    inputs = SimpleNamespace(n_slots=10, listing=lambda i: listing,
                             base_scene=lambda i: listing_belief(listing))
    inventory = Inventory(['scene count', 'scene unique part_of query_pcolor'], [0, 0])
    return SuperClevrTool(inventory, inputs, 'cpu')


def test_predicted_part_override_changes_answer_and_unknown_calls_fail():
    executor = tool()
    row = {'id': 'x', 'input': {'image_index': 0, 'question': 'What color is the hood?'}}
    program = ['scene', 'unique', 'part_of=hood', 'query_pcolor']
    bodies = [json.dumps({'program': program, 'parts': p}) for p in ([], [[0, 'hood', 'blue', 'metal', 'small']],
        [[1, 'hood', 'blue', 'metal', 'small']], [[0, 'hood', 'magenta', 'metal', 'small']])]
    assert executor.execute_many([row] * 4, bodies) == ['red', 'blue', None, None]
    assert executor.execute_many([row], ['{"answer": "blue"}']) == [None]


def test_body_contains_common_listing_beliefs_and_tool_target_never_adds_answer():
    executor = tool()
    row = {'input': {'image_index': 0, 'question': 'How many vehicles?'}}
    body = executor.body(row)
    assert 'How many vehicles?' in body and 'sedan' in body and 'hood' in body
    assert 'probabilities' in body
    assert executor.execute_many([row], [json.dumps({'program': ['scene', 'count'], 'parts': []})]) == ['1']


def test_public_syntax_examples_are_executable_without_question_program_pairs():
    from embedded_programs.superclevr.tool import interface_examples

    executor = tool()
    row = {'input': {'image_index': 0, 'question': 'An unrelated public question'}}
    examples = interface_examples()
    assert all(set(example) == {'program', 'parts'} for example in examples)
    assert executor.execute_many([row] * len(examples), [json.dumps(x) for x in examples]) == ['1', '1', 'blue']

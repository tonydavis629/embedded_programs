"""Native plain tools: one call in the backbone's own format, with values, run on the compiled program."""
from decimal import Decimal

import pytest
from transformers import AutoTokenizer

from embedded_programs.gsm8k.calculator import Calculator
from embedded_programs.evaluation.paper_study.native_tool import (
    NativeCalls, NativeFormat, call_arguments, cub_codes, read_call, render_call, tool_schema)
from embedded_programs.core.lm_family import MODEL_PATHS
from embedded_programs.training.text_tasks import get_task
from tests.byte_tokenizer import ByteTokenizer
from tests.resources import needs_clutrr_rules, needs_gemma, needs_models, needs_qwen

CALC = tool_schema('gsm8k')
TOKENIZERS = {}


def native(backbone):
    if backbone not in TOKENIZERS:
        TOKENIZERS[backbone] = AutoTokenizer.from_pretrained(MODEL_PATHS[backbone])
    return NativeFormat(backbone, TOKENIZERS[backbone])


def qwen_call(expression):
    return (f'<tool_call>\n<function=calculate>\n<parameter=expression>\n{expression}\n</parameter>\n'
            '</function>\n</tool_call>')


def test_multiple_calls_are_invalid_even_after_free_reasoning():
    reply = 'First the halves.\n' + qwen_call('48 / 2') + '\nThen the sum.\n' + qwen_call('24 + 48')
    assert read_call(NativeFormat('qwen'), reply, CALC) is None


def test_calculator_training_targets_use_values_and_prior_expressions():
    args = call_arguments('gsm8k', {'program': [['div', 0, 1], ['add', 0, 2]]},
                          values=['48', '2'])
    assert Calculator(device='cpu').evaluate_many([args['expression']]) == [Decimal(72)]


@pytest.mark.parametrize('arguments', ['{expression:<|"|>48 / 2 + 48<|"|>}', '{expression:"48 / 2 + 48"}'])
def test_gemma_calls_are_read_as_its_shipped_response_parser_reads_them(arguments):
    reply = f'<|channel>thought\nplan<channel|><|tool_call>call:calculate{arguments}<tool_call|>'
    assert read_call(NativeFormat('gemma'), reply, CALC) == {'expression': '48 / 2 + 48'}


@pytest.mark.parametrize('reply', [
    'The answer is 7.',
    qwen_call('1 + 1').replace('calculate', 'other_tool'),
    qwen_call('1 + 1').replace('expression', 'formula'),
    qwen_call('1 + 1').removesuffix('</tool_call>'),
])
def test_missing_block_wrong_name_wrong_parameter_or_open_block_is_an_error(reply):
    assert read_call(NativeFormat('qwen'), reply, CALC) is None


def test_calculator_runs_exact_arithmetic_on_the_compiled_solver():
    calc = Calculator(device='cpu')
    values = calc.evaluate_many(['(48 / 2) + 48', '-3 + 5', '-(2 * 3) + 10', '0.5 * 12', '7 / 0',
                                 'x + 1', '2 ** 3', '1,200 + 1', None])
    assert values[:4] == [Decimal(72), Decimal(2), Decimal(4), Decimal(6)]
    assert values[4:] == [None] * 5


def test_expanded_reference_dag_shares_repeated_subexpressions():
    expression = '(3 * 20)'
    for _ in range(6):
        expression = f'({expression} + {expression})'
    assert Calculator(device='cpu').evaluate_many([expression]) == [Decimal(3840)]


@needs_models
@pytest.mark.parametrize('task,arguments,rules', [
    ('gsm8k', {'expression': '(48 / 2) + 48'}, None),
    ('clutrr', {'relations': ['father', 'son']}, None),
    ('sat', {'clauses': [['not ana_dish2', 'bo_dish0'], ['ana_dish2']]}, None),
    ('cub', {'bill_shape': 'hooked', 'wing_color': 'unknown'},
     {'bill_shape': ['curved', 'dagger', 'hooked'], 'wing_color': ['blue']}),
    ('superclevr', {'program': ['scene', 'filter_color=red', 'count'], 'parts': [[0, 'hood', 'blue', 'metal', 'small']]},
     'Operations: ...')])
@pytest.mark.parametrize('backbone', ['qwen', 'gemma'])
def test_template_rendered_call_reads_back(task, arguments, rules, backbone):
    """SFT targets are the template's own serialization, so parsing must invert it exactly."""
    schema = tool_schema(task, rules=rules)
    target = render_call(native(backbone), schema, arguments)
    assert target.endswith(native(backbone).close)
    assert read_call(native(backbone), target, schema) == arguments


@needs_qwen
def test_gsm8k_call_answers_with_the_compiled_value():
    host = NativeCalls()
    host.native, host.schema, host.tokenizer = native('qwen'), CALC, TOKENIZERS['qwen']
    host.cfg, host.calculator = {'task': 'gsm8k'}, Calculator(device='cpu')
    replies = [qwen_call('(48 / 2) + 48'), qwen_call('two plus two'), 'It is 72.']
    tokens = [host.tokenizer.encode(r, add_special_tokens=False) for r in replies]
    assert host.execute_many([{}] * 3, tokens) == ['72', None, None]


@needs_clutrr_rules
def test_clutrr_relations_compose_along_the_supplied_chain():
    task, context = get_task('clutrr'), {'query': ('A', 'C'), 'edge_pairs': (('A', 'B'), ('B', 'C'))}
    assert task.compose_relations(['father', 'father'], context) == 'grandfather'
    assert task.compose_relations(['father'], context) is None
    assert task.compose_relations(['father', 'cousin'], context) is None


def test_sat_named_literals_solve_on_dpll():
    from embedded_programs.sat.tool import SatTool
    tool = SatTool(ByteTokenizer(), device='cpu')
    rows = [{'input': {'conditions': ['a', 'b']}}] * 5
    calls = [[['a_x', 'b_y'], ['not a_x']],          # satisfiable: b_y true
             [['a_x'], ['not a_x']],                 # unsatisfiable
             [['a_x']],                              # one clause for two conditions
             [['a_x'], []],                          # empty clause
             None]
    assert tool.execute_named(rows, calls) == [True, False, None, None, None]


def test_cub_value_names_map_to_codes_and_other_names_or_missing_categories_are_invalid():
    db = type('DB', (), {'categories': ['bill_shape', 'wing_color'],
                         'values': [['curved', 'dagger'], ['blue', 'red']]})
    assert cub_codes(db, {'wing_color': 'unknown', 'bill_shape': 'dagger'}) == [2, 0]
    assert cub_codes(db, {'bill_shape': 'dagger'}) is None
    assert cub_codes(db, {'bill_shape': 'dagger', 'wing_color': 'green'}) is None
    assert cub_codes(db, {'bill_shape': 'blue', 'wing_color': 'dagger'}) is None
    assert cub_codes(db, ['dagger', 'unknown']) is None
    assert call_arguments('cub', {'attribute_values': [2, 0]}, db=db) == {
        'bill_shape': 'dagger', 'wing_color': 'unknown'}


@needs_gemma
def test_cub_schema_and_gemma_call_use_named_attributes():
    rules = {'bill_shape': ['curved', 'dagger'], 'wing_color': ['blue', 'red']}
    schema = tool_schema('cub', rules=rules)
    parameters = schema['function']['parameters']
    assert parameters['required'] == list(rules)
    assert parameters['properties']['wing_color']['enum'] == ['blue', 'red', 'unknown']
    reply = '<|tool_call>call:bird_attributes{wing_color:"red",bill_shape:"dagger"}<tool_call|>'
    assert read_call(NativeFormat('gemma'), reply, schema) == {'wing_color': 'red', 'bill_shape': 'dagger'}
    old = '<|tool_call>call:bird_attributes{values:["dagger","red"]}<tool_call|>'
    assert read_call(NativeFormat('gemma'), old, schema) is None
    # Every category is required, so a call that drops one is not a call at all.
    missing = render_call(native('gemma'), schema, {'bill_shape': 'dagger'})
    assert read_call(native('gemma'), missing, schema) is None


def test_optional_parameters_may_be_omitted_but_unknown_ones_are_errors():
    schema = tool_schema('superclevr', rules='')
    call = '<|tool_call>call:scene_program{%s}<tool_call|>'
    gemma = NativeFormat('gemma')
    assert read_call(gemma, call % 'program:["scene","count"]', schema) == {'program': ['scene', 'count']}
    assert read_call(gemma, call % 'program:["scene"],answer:3', schema) is None
    assert read_call(gemma, call % 'parts:[]', schema) is None


def test_sft_labels_become_the_same_arguments():
    assert call_arguments('clutrr', {'edge_relations': ['son', 'wife']}) == {'relations': ['son', 'wife']}
    sat = {'tool_target': '<SAT_PROGRAM>\nCLAUSE -0.2.2 -2.1.1\nCLAUSE -2.2.1\n</SAT_PROGRAM>'}
    assert call_arguments('sat', sat) == {'clauses': [['not x0.2.2', 'not x2.1.1'], ['not x2.2.1']]}
    assert call_arguments('superclevr', {'tool_target': '{"program": ["scene", "count"], "parts": []}'}) == {
        'program': ['scene', 'count'], 'parts': []}


def test_continued_image_prompts_are_left_padded_again():
    import torch
    from embedded_programs.evaluation.paper_study.native_image_tool import continue_left_padded
    inputs = {'input_ids': torch.tensor([[0, 5, 6], [7, 8, 9]]), 'attention_mask': torch.tensor([[0, 1, 1], [1, 1, 1]]),
              'mm_token_type_ids': torch.tensor([[0, 1, 0], [1, 0, 0]]), 'pixel_values': torch.ones(2, 4)}
    out = continue_left_padded(inputs, [[1, 2, 3], [4]], pad_id=0)
    assert out['input_ids'].tolist() == [[5, 6, 1, 2, 3], [0, 7, 8, 9, 4]]
    assert out['attention_mask'].tolist() == [[1, 1, 1, 1, 1], [0, 1, 1, 1, 1]]
    assert out['mm_token_type_ids'].tolist() == [[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]]
    assert out['pixel_values'] is inputs['pixel_values']

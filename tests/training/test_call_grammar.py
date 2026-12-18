"""Grammar-constrained greedy tool calls: always a well-formed call; no effect when nothing is excluded."""
import itertools
import json
import random

import pytest
import torch
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM

from embedded_programs.evaluation.paper_study.call_grammar import (
    FORMATS, GreedyCallConstraint, Grammar, LegalChains, SampledCallConstraint, accepts, clutrr_alphabet,
    clutrr_grammar, program_grammar, program_values, superclevr_grammar)
from embedded_programs.gsm8k.data.answer_only import pad_ids
from embedded_programs.evaluation.paper_study.native_tool import NativeFormat, read_call, render_call, tool_schema
from embedded_programs.superclevr.program.programs import parse
from embedded_programs.clutrr.algebra import EDGE_RELATIONS
from embedded_programs.core.lm_family import MODEL_PATHS, eos_ids
from embedded_programs.training.grpo_text import generate, seq_logprobs
from tests.resources import needs, needs_clutrr_rules, needs_models

GRAMMAR = 'data/superclevr/public_grammar/manifest.json'
needs_grammar = needs(GRAMMAR)
PART_VALUES = [['blue', 'red'], ['metal', 'rubber'], ['large', 'small']]
TOKENIZERS = {}


def tokenizer(backbone):
    if backbone not in TOKENIZERS:
        TOKENIZERS[backbone] = AutoTokenizer.from_pretrained(MODEL_PATHS[backbone])
    return TOKENIZERS[backbone]


def inventory():
    from embedded_programs.superclevr.data.grammar import load_public_inventory
    return load_public_inventory(GRAMMAR)


def algebra():
    from embedded_programs.clutrr.algebra import KinshipAlgebra
    return KinshipAlgebra()


class Anything(Grammar):
    """Accepts every text: the permissive control."""
    start = 0

    def indexed(self, state):
        return type('AnyChar', (), {'get': lambda self, c, default: [(c, 0)]})()

    def final(self, state):
        return True


def tiny_model(tok, seed):
    torch.manual_seed(seed)
    config = LlamaConfig(vocab_size=len(tok), hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                         num_attention_heads=2, num_key_value_heads=2, pad_token_id=tok.pad_token_id,
                         eos_token_id=sorted(eos_ids(tok)))
    return LlamaForCausalLM(config).eval()


def greedy(model, tok, prompts, rows, grammar_of, *, max_new, stop):
    constraint = None
    if grammar_of is not None:
        constraint = GreedyCallConstraint(tok, eos_ids(tok, model), grammar_of)
        constraint.bind(rows)
    out = generate(model, tok, prompts, max_new=max_new, batch=2, device='cpu', sample=False, include_eos=True,
                   stop_strings=[stop], constraint=constraint)
    return [tok.decode(c, skip_special_tokens=False) for c in out]


@needs_models
@needs_clutrr_rules
@needs_grammar
@pytest.mark.parametrize('backbone', ['qwen', 'gemma'])
def test_the_templates_own_calls_are_accepted_and_malformed_ones_are_not(backbone):
    native, fmt = NativeFormat(backbone, tokenizer(backbone)), FORMATS[backbone]
    relations = render_call(native, tool_schema('clutrr'), {'relations': ['father', 'son']})
    assert accepts(clutrr_grammar(fmt, 2, EDGE_RELATIONS), relations)
    assert accepts(clutrr_grammar(fmt, 2, EDGE_RELATIONS, LegalChains(algebra())), relations)
    assert not accepts(clutrr_grammar(fmt, 3, EDGE_RELATIONS), relations)
    assert not accepts(clutrr_grammar(fmt, 2, EDGE_RELATIONS), relations.replace('son', 'cousin'))
    keys = inventory().keys
    program = {'program': ['scene', 'filter_color=red', 'filter_size=large', 'count'],
               'parts': [[0, 'hood', 'blue', 'metal', 'small']]}
    grammar = superclevr_grammar(fmt, keys, program_values(), [['hood', 'roof']], PART_VALUES)
    schema = tool_schema('superclevr', rules='')
    assert accepts(grammar, render_call(native, schema, program))
    assert accepts(grammar, render_call(native, schema, {'program': program['program']}))
    for bad in ({'program': ['scene', 'filter_color=red', 'filter_color=blue', 'count']},    # repeated filter
                {'program': ['scene', 'count', 'count']},                                    # not a skeleton
                {'program': program['program'], 'parts': [[1, 'hood', 'blue', 'metal', 'small']]},  # no slot 1
                {'program': program['program'], 'parts': [[0, 'hood', 'blue', 'metal', 'small']] * 2}):
        assert not accepts(grammar, render_call(native, schema, bad))


@needs_clutrr_rules
def test_legal_prefixes_are_exactly_those_with_a_legal_completion():
    from embedded_programs.training.text_tasks import get_task
    task, legal = get_task('clutrr'), LegalChains(algebra())
    random.seed(0)
    for n in (2, 3, 5):
        pairs = tuple((f'p{i}', f'p{i + 1}') for i in range(n))
        context = {'query': ('p0', f'p{n}'), 'edge_pairs': pairs}
        for _ in range(40):
            labels = tuple(random.choice(EDGE_RELATIONS) for _ in range(n))
            assert legal.viable(labels, n) == (task.compose_relations(list(labels), context) is not None)
    for prefix in itertools.product(EDGE_RELATIONS, repeat=1):
        assert legal.viable(prefix, 3) == any(legal.viable(prefix + rest, 3)
                                              for rest in itertools.product(EDGE_RELATIONS, repeat=2))


@needs_grammar
def test_the_program_grammar_is_exactly_the_parseable_inventory_programs():
    import json
    from embedded_programs.superclevr.program.program_inventory import SLOT_SIZES
    from embedded_programs.superclevr.program.programs import linearize
    inv, fmt = inventory(), FORMATS['qwen']
    grammar = program_grammar(fmt, inv.keys, program_values())
    random.seed(0)
    for _ in range(300):    # every program the grammar completes parses into the inventory
        state, text = grammar.start, ''
        while not grammar.final(state):
            piece, state = random.choice(grammar.options(state))
            text += piece
        inv.encode(parse(json.loads(text)))
    for skeleton in range(len(inv.keys)):    # and every inventory program, with any slot values, is accepted
        slots = [random.randrange(size) for size in SLOT_SIZES]
        assert accepts(grammar, json.dumps(list(linearize(inv.materialize(skeleton, slots)))))


@needs_models
@needs_clutrr_rules
@needs_grammar
@pytest.mark.parametrize('backbone', ['qwen', 'gemma'])
def test_constrained_greedy_always_writes_a_legal_call_and_a_permissive_grammar_changes_nothing(backbone):
    from embedded_programs.training.text_tasks import get_task
    tok, task = tokenizer(backbone), get_task('clutrr')
    native = NativeFormat(backbone, tok)
    legal = LegalChains(algebra())
    lengths = [2, 4, 6]
    rows = [{'edge_pairs': tuple((f'p{i}', f'p{i + 1}') for i in range(n))} for n in lengths]
    prompts = [tok.encode(f'chain of {n} edges', add_special_tokens=False) for n in lengths]
    for seed in range(2):
        model = tiny_model(tok, seed)
        free = greedy(model, tok, prompts, rows, None, max_new=40, stop=native.close)
        same = greedy(model, tok, prompts, rows, lambda r: Anything(), max_new=40, stop=native.close)
        assert same == free
        calls = greedy(model, tok, prompts, rows, lambda r: clutrr_grammar(
            FORMATS[backbone], len(r['edge_pairs']), EDGE_RELATIONS, legal), max_new=600, stop=native.close)
        for row, text in zip(rows, calls):
            arguments = read_call(native, text, tool_schema('clutrr'))
            assert arguments is not None and len(arguments['relations']) == len(row['edge_pairs'])
            context = {'query': (row['edge_pairs'][0][0], row['edge_pairs'][-1][1]), 'edge_pairs': row['edge_pairs']}
            assert task.compose_relations(arguments['relations'], context) is not None
    # Super-CLEVR: a parseable program in the inventory, values from the allowed vocabulary only.
    inv = inventory()
    keys = ['scene count', 'scene exist', 'scene unique query_color', 'scene unique relate count']
    values = program_values() | {'filter_color': ['red'], 'relate': ['left']}
    grammar_of = lambda r: superclevr_grammar(FORMATS[backbone], keys, values, [['hood', 'roof']], PART_VALUES)
    for text in greedy(tiny_model(tok, 0), tok, prompts, rows, grammar_of, max_new=1500, stop=native.close):
        arguments = read_call(native, text, tool_schema('superclevr', rules=''))
        assert arguments is not None
        skeleton, _ = inv.encode(parse(arguments['program']))
        assert inv.keys[skeleton] in keys
        assert all(t.split('=')[1] in ('red', 'left') for t in arguments['program']
                   if t.startswith(('filter_color', 'relate')))


@needs_models
@needs_clutrr_rules
@pytest.mark.parametrize('backbone', ['qwen', 'gemma'])
def test_constrained_sampling_writes_legal_calls_and_scores_them_under_the_sampling_policy(backbone):
    """GRPO rollouts under the legal grammar: every sampled call is a legal labeling of the right
    length, and the policy log-probability used for the gradient is the one the sampler drew from
    (the model's distribution renormalized over the allowed tokens), not the unconstrained one."""
    from embedded_programs.training.text_tasks import get_task
    tok, task, fmt = tokenizer(backbone), get_task('clutrr'), FORMATS[backbone]
    native, legal = NativeFormat(backbone, tok), LegalChains(algebra())
    model = tiny_model(tok, 0)
    lengths = [2, 3, 4, 6]
    rows = [{'edge_pairs': tuple((f'p{i}', f'p{i + 1}') for i in range(n))} for n in lengths]
    prompts = [tok.encode(f'chain of {n} edges', add_special_tokens=False) for n in lengths]
    constraint = SampledCallConstraint(tok, eos_ids(tok, model),
                                       lambda r: clutrr_grammar(fmt, len(r['edge_pairs']), EDGE_RELATIONS, legal),
                                       clutrr_alphabet(fmt, EDGE_RELATIONS))
    constraint.bind(rows, prompts)
    torch.manual_seed(0)
    out, sampled_lp = generate(model, tok, prompts, max_new=600, batch=2, device='cpu', sample=True,
                               include_eos=True, stop_strings=[native.close], constraint=constraint,
                               return_logprobs=True)
    for row, completion in zip(rows, out):
        arguments = read_call(native, tok.decode(completion, skip_special_tokens=False), tool_schema('clutrr'))
        assert arguments is not None and len(arguments['relations']) == len(row['edge_pairs'])
        context = {'query': (row['edge_pairs'][0][0], row['edge_pairs'][-1][1]), 'edge_pairs': row['edge_pairs']}
        assert task.compose_relations(arguments['relations'], context) is not None
    ids, mask = pad_ids([p + c for p, c in zip(prompts, out)], int(tok.pad_token_id))
    with torch.no_grad():
        lp, _ = seq_logprobs(model, ids, mask, [len(p) for p in prompts], constraint=constraint)
        free, _ = seq_logprobs(model, ids, mask, [len(p) for p in prompts])
    assert torch.allclose(lp.sum(1).double(), torch.tensor(sampled_lp, dtype=torch.double), atol=1e-3)
    assert (lp.sum(1) > free.sum(1) + 1).all()    # renormalized: far above the unconstrained log-probability


# ---------------------------------------------------------------- execution-guided Super-CLEVR calls

AUDIT = 'data/superclevr/frozen_inputs/input_audit.json'
MANIFEST = 'data/superclevr/fresh_arguments/manifest.json'
# Frozen grammar-constrained replies of the SFT checkpoints (every one is a well-formed call).
REPLIES = 'records/controls/constrained_decoding/superclevr_{}_sft/test_small.grammar.predictions.jsonl'
TOOL = {}


def scene_tool():
    if not TOOL:
        from embedded_programs.superclevr.data.inputs import SuperClevrInputs
        from embedded_programs.superclevr.tool import SuperClevrTool
        TOOL['tool'] = SuperClevrTool(inventory(), SuperClevrInputs(AUDIT, splits=('test_small',)), 'cpu')
    return TOOL['tool']


def frozen_replies(backbone, n):
    """``n`` replies that execute to an answer and ``n`` that do not, by public id order."""
    import json as json_
    from embedded_programs.evaluation.paper_study.data import digest, load_inputs
    rows = {r['id']: r for r in load_inputs(json_.loads(open(MANIFEST).read()), 'test_small')}
    replies = sorted((json_.loads(line) for line in open(REPLIES.format(backbone))), key=lambda r: digest(r['id']))
    answered = [r for r in replies if r['pred'] is not None][:n]
    failed = [r for r in replies if r['pred'] is None][:n]
    return [(rows[r['id']], r['text'], r['pred'] is not None) for r in answered + failed]


@needs_grammar
@needs(AUDIT, MANIFEST, REPLIES.format('qwen'), REPLIES.format('gemma'))
@pytest.mark.parametrize('backbone', ['qwen', 'gemma'])
def test_the_execution_grammar_accepts_exactly_the_calls_that_execute(backbone):
    """Sound prefix check (a call that executes is never cut off) and an exact final check (an
    accepted call executes to an answer on the committed listing scene the tool runs on)."""
    from embedded_programs.evaluation.paper_study.call_grammar import Executes, scene_grammar
    tool = scene_tool()
    execute = Executes(tool)
    early = 0
    for row, text, answered in frozen_replies(backbone, 40):
        grammar = scene_grammar(tool, FORMATS[backbone], row, tool.inventory.keys, program_values(), execute)
        assert accepts(grammar, text) == answered
        program = read_call(NativeFormat(backbone, tokenizer(backbone)), text, tool_schema('superclevr', rules=''))['program']
        checks = execute.prefixes(row, [tuple(program[:k]) for k in range(1, len(program))])
        if answered:
            assert all(checks)
        early += not all(checks)
    assert early >= 10    # most failures are visible before the call is finished (e.g. at `unique`)


@needs_models
@needs_grammar
@needs(AUDIT, MANIFEST, REPLIES.format('qwen'), REPLIES.format('gemma'))
@pytest.mark.parametrize('backbone', ['qwen', 'gemma'])
def test_execution_constrained_greedy_writes_calls_that_execute_or_stops(backbone):
    from embedded_programs.evaluation.paper_study.call_grammar import Executes, scene_grammar
    tok, tool = tokenizer(backbone), scene_tool()
    execute, native = Executes(tool), NativeFormat(backbone, tok)
    keys = ['scene count', 'scene unique query_color', 'scene unique relate count', 'scene unique part_of query_pcolor']
    rows = [row for row, _, _ in frozen_replies(backbone, 2)]
    prompts = [tok.encode(row['input']['question'], add_special_tokens=False) for row in rows]
    grammar_of = lambda r: scene_grammar(tool, FORMATS[backbone], r, keys, program_values(), execute)
    finished = 0
    for text, row in zip(greedy(tiny_model(tok, 0), tok, prompts, rows, grammar_of, max_new=1500, stop=native.close), rows):
        call = read_call(native, text, tool_schema('superclevr', rules=''))
        if call is not None:   # a reply with no executing completion stops early instead
            finished += 1
            assert tool.execute_many([row], [json.dumps({'parts': []} | call)])[0] is not None
    assert finished

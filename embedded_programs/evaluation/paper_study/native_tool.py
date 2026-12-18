"""Plain tools called once through each backbone's own tool-call format.

The tool schema goes through the chat template (`tools=[schema]`) and the user turn is the
public body only. Each tool takes plain values (numbers, relation names, literals), never
positions in a list we prepared. Replies use the template's native call block:

- Qwen3.5: `<tool_call><function=NAME><parameter=P>VALUE</parameter></function></tool_call>`,
  VALUE is raw text for string parameters and JSON otherwise.
- Gemma 4: `<|tool_call>call:NAME{P:VALUE}<tool_call|>`, read by the converter that the model's
  own `response_schema` names (`gemma4-tool-call`), which also accepts plain JSON strings.

The reply ends at the first call; that call runs on the dataset's compiled program and its
result is the prediction. The result is not returned to the model. A missing block, wrong
name, missing or unknown parameter, or unreadable value is an invalid call (no prediction).
Nothing is repaired.
"""
from __future__ import annotations

import json
import re
from decimal import Decimal

from transformers.utils.chat_parsing_utils import _gemma4_json_to_json

from embedded_programs.clutrr.algebra import EDGE_RELATIONS
from embedded_programs.training.grpo_text import generate
from embedded_programs.evaluation.paper_study.backends import CLUTRR_RULES, TextTool, clutrr_edges
from embedded_programs.gsm8k.calculator import Calculator

CALCULATOR = ('calculate', 'Evaluate one arithmetic expression exactly. Write the whole computation that '
    'answers the question as one expression.',
    {'expression': {'type': 'string', 'description': 'Numbers, + - * /, and parentheses, for example (48 / 2) + 48.'}})


def tool_schema(task, *, rules=None):
    """One JSON-schema function per dataset. Every parameter takes plain values.

    `rules` carries run-dependent public text: the Super-CLEVR operation and skeleton
    inventory (`SuperClevrTool.rules`) or the CUB category -> value names mapping.
    """
    if task == 'gsm8k':
        return function(*CALCULATOR)
    if task == 'clutrr':
        return function('compose_relations',
            'Compose the relations along the supplied chain of directed edges and return how the last '
            'person is related to the first.',
            {'relations': {'type': 'array', 'items': {'type': 'string', 'enum': list(EDGE_RELATIONS)},
                'description': CLUTRR_RULES + ' Exactly one relation per numbered edge, in order.'}})
    if task == 'sat':
        return function('cnf',
            'Solve the numbered conditions as one CNF formula and return whether all of them can hold together.',
            {'clauses': {'type': 'array', 'items': {'type': 'array', 'items': {'type': 'string'}},
                'description': SAT_RULES}})
    if task == 'superclevr':
        return function('scene_program',
            'Execute a program over the listed objects of the image and return the answer. ' + rules,
            {'program': {'type': 'array', 'items': {'type': 'string'},
                         'description': 'Postfix list of function or function=value strings, starting with "scene".'},
             'parts': {'type': 'array', 'items': {'type': 'array'},
                       'description': '[object_slot, part_key, color, material, size] overrides; optional.'}},
            required=['program'])
    if task == 'cub':
        return function('bird_attributes',
            'Identify the bird species in the image from its visible attributes. Report attributes, '
            'not a species name.',
            # One keyword argument per category: a positional list of 28 names loses its alignment.
            {category: {'type': 'string', 'enum': list(values) + ['unknown'],
                        'description': f'{category.replace("_", " ")}; use unknown if not visible.'}
             for category, values in rules.items()})
    raise NotImplementedError(f'no native tool schema for {task}')


SAT_RULES = ('One clause per numbered condition, in order. Each clause is a list of literals joined by OR. '
    'A literal is a short name for one fact, or "not " followed by that name for its negation. The same '
    'fact must always get the same name. Example: "Either Ana does not serve dish 2 in round 1, or Bo serves '
    'dish 0 in round 1." is ["not ana_dish2_round1", "bo_dish0_round1"].')


ONE_CALL = ' You get exactly one call, and its result is your final answer.'


def function(name, description, properties, required=None):
    return {'type': 'function', 'function': {'name': name, 'description': description + ONE_CALL, 'parameters': {
        'type': 'object', 'properties': properties, 'required': required or list(properties)}}}


def call_arguments(task, label, *, db=None, values=None):
    """Native call arguments from the stored argument labels of the text arms.

    Calculator labels are training-only position programs expanded against public values.
    """
    if task == 'gsm8k':
        expressions = list(values)
        operators = {'add': '+', 'sub': '-', 'mul': '*', 'div': '/'}
        for op, left, right in label['program']:
            expressions.append(f'({expressions[left]} {operators[op]} {expressions[right]})')
        return {'expression': expressions[-1]}
    if task == 'clutrr':
        return {'relations': list(label['edge_relations'])}
    if task == 'sat':
        # Coordinate atoms become fact names; the same coordinates give the same name.
        lines = label['tool_target'].removeprefix('<SAT_PROGRAM>\n').removesuffix('\n</SAT_PROGRAM>').split('\n')
        return {'clauses': [[('not x' + atom[1:]) if atom.startswith('-') else 'x' + atom
                             for atom in line.removeprefix('CLAUSE ').split()] for line in lines]}
    if task == 'cub':
        return {category: values[code - 1] if code else 'unknown'
                for category, values, code in zip(db.categories, db.values, label['attribute_values'])}
    if task == 'superclevr':
        return json.loads(label['tool_target'])
    raise NotImplementedError(task)


class NativeFormat:
    """Call and think markers of one backbone. Every marker is a single token in its vocabulary."""
    def __init__(self, backbone, tokenizer=None):
        self.backbone, self.tokenizer = backbone, tokenizer
        # `closer` is what the template writes after a finished thought, used at the think budget.
        self.open, self.close, self.think_close, self.closer = {
            'qwen': ('<tool_call>', '</tool_call>', '</think>', '</think>\n\n'),
            'gemma': ('<|tool_call>', '<tool_call|>', '<channel|>', '<channel|>')}[backbone]

    def prompt(self, body, schema, *, thinking):
        return self.tokenizer.apply_chat_template([{'role': 'user', 'content': body}], tools=[schema],
            add_generation_prompt=True, enable_thinking=thinking, tokenize=False)


def render_call(native, schema, arguments):
    """The template's own serialization of one call: the reply after the generation prompt."""
    user = [{'role': 'user', 'content': 'x'}]
    call = {'role': 'assistant', 'content': '', 'tool_calls': [
        {'type': 'function', 'function': {'name': schema['function']['name'], 'arguments': arguments}}]}
    full = native.tokenizer.apply_chat_template(user + [call], tools=[schema], tokenize=False, enable_thinking=False)
    prompt = native.prompt('x', schema, thinking=False)
    if not full.startswith(prompt):
        raise ValueError('chat template history does not extend its generation prompt')
    reply = full[len(prompt):]
    return reply[:reply.index(native.close) + len(native.close)]


def read_call(native, text, schema):
    """Arguments of exactly one closed call block, or None for any invalid call."""
    if text.count(native.open) != 1 or text.count(native.close) != 1:
        return None
    end = text.rfind(native.close)
    start = text.rfind(native.open, 0, end)
    if end < 0 or start < 0:
        return None
    block = text[start + len(native.open):end]
    spec = schema['function']
    try:
        name, arguments = (read_qwen if native.backbone == 'qwen' else read_gemma)(block, spec['parameters'])
    except (ValueError, IndexError, json.JSONDecodeError):
        return None
    keys, parameters = set(arguments), spec['parameters']
    if name != spec['name'] or not set(parameters['required']) <= keys <= set(parameters['properties']):
        return None
    return arguments


def read_qwen(block, parameters):
    match = re.fullmatch(r'\s*<function=([^>\n]+)>(.*)</function>\s*', block, re.S)
    if match is None:
        raise ValueError('no function block')
    values = re.findall(r'<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>', match[2], re.S)
    if re.sub(r'<parameter=([^>\n]+)>.*?</parameter>', '', match[2], flags=re.S).strip():
        raise ValueError('unparsed function content')
    arguments = {}
    for key, value in values:
        if key in arguments or key not in parameters['properties']:
            raise ValueError('unknown or repeated parameter')
        typed = parameters['properties'][key]['type'] != 'string'
        arguments[key] = json.loads(value) if typed else value
    return match[1], arguments


def read_gemma(block, parameters):
    """Gemma's shipped response parser: `<|"|>` strings and bare keys become JSON, then JSON."""
    match = re.fullmatch(r'call:(\w+)(\{.*\})', block.strip(), re.S)
    if match is None:
        raise ValueError('no call')
    arguments = json.loads(_gemma4_json_to_json(match[2]))
    if not isinstance(arguments, dict):
        raise ValueError('arguments are not an object')
    return match[1], arguments


def cub_codes(db, names):
    """Keyword value names to the interpreter's 1-based codes, 0 for unknown; any other name is invalid.

    Argument order never changes their meaning, so the codes come back in database order.
    """
    if not isinstance(names, dict) or set(names) != set(db.categories):
        return None
    codes = []
    for category, values in zip(db.categories, db.values):
        name = names[category]
        if name != 'unknown' and name not in values:
            return None
        codes.append(0 if name == 'unknown' else values.index(name) + 1)
    return codes


class NativeCalls:
    """Native-call behaviour shared by the text and image backends.

    `native_tool` config: mode `think` (thinking on) or `call` (thinking off), `max_new` tokens
    after any thinking, `thinking_budget` think tokens before the think block is closed. Hosts define `extend(item, tokens)`
    (a prompt item continued by reply tokens) and `batcher` (None for token-list prompts,
    else a `prepare_batch` for image prompts).
    """
    def setup_native(self, cfg, **context):
        self.native_cfg = cfg['native_tool']
        self.native = NativeFormat(cfg['backbone'], self.tokenizer)
        self.schema = tool_schema(cfg['task'], **context)
        self.instruction = None
        self.thinking = self.native_cfg['mode'] == 'think'
        # Both inherited training loops consume these fields for sampled rollouts.
        self.cfg = dict(cfg, max_new=self.native_cfg['max_new'], response_prefix='',
                        stop_strings=[self.native.close])
        if cfg['task'] == 'gsm8k':
            self.calculator = Calculator(device=self.device)
        # SFT ends the target on the token the template writes after a call.
        self.end_id = self.tokenizer.convert_tokens_to_ids({'qwen': '<|im_end|>', 'gemma': '<|tool_response>'}[cfg['backbone']])

    def step(self, rows, labels):
        # SFT has no reasoning targets and GRPO shares its prompt; thinking is for zero-shot evaluation only.
        if self.thinking:
            raise ValueError('native training requires thinking off')
        return super().step(rows, labels)

    def runtime_metadata(self):
        return super().runtime_metadata() | {'native_tool': self.native_cfg, 'tool_schema': self.schema,
            'rollout_grammar': self.cfg.get('rollout_grammar'),
            'response_prefix': '', 'stop_strings': [self.native.close],
            'call_rule': 'one call; its compiled result is the prediction; invalid calls are errors, nothing repaired'}

    def complete(self, items, rows, *, sample=False, temperature=1., batch=None):
        """One native reply; thinking keeps its original separate cap and forced closure."""
        cap, stop = self.native_cfg['max_new'], [self.native.close]
        batch = batch or self.cfg.get('inference_gen_batch', self.cfg['gen_batch'])
        # An optional greedy call grammar (call_grammar.GreedyCallConstraint), a control.
        grammar = getattr(self, 'call_grammar', None)
        run = lambda p, n, s: generate(self.model, self.tokenizer, p, max_new=n, batch=batch, device=self.device,
                                       sample=sample, temperature=temperature, include_eos=True,
                                       stop_strings=s, prepare_batch=self.batcher, constraint=grammar)
        if grammar is not None:
            if sample or self.thinking:
                raise ValueError('the call grammar is exact for greedy calls without thinking only')
            grammar.bind(rows)
        if not self.thinking:
            return run(items, cap, stop)
        thought = run(items, self.native_cfg['thinking_budget'], [self.native.think_close] + stop)
        closer = self.tokenizer.encode(self.native.closer, add_special_tokens=False)
        finished, pending = [], []
        for i, tokens in enumerate(thought):
            text = self.decode(tokens)
            if self.native.close in text or (tokens and tokens[-1] in self.stops):
                finished.append(tokens)
                continue
            if self.native.think_close not in text:
                tokens = tokens + closer
            finished.append(tokens)
            pending.append(i)
        if pending:
            for i, tail in zip(pending, run([self.extend(items[i], finished[i]) for i in pending], cap, stop)):
                finished[i] = finished[i] + tail
        return finished

    def sft_targets(self, rows, labels):
        """The same argument labels, serialized by the chat template as one native call."""
        context = {'db': self.db} if self.cfg['task'] == 'cub' else {}
        task = self.cfg['task']
        values = [None] * len(rows)
        if task == 'gsm8k':
            m, e, counts = [x.tolist() for x in self.arithmetic.leaves_many(rows)]
            values = [[format(Decimal(m[i][j]).scaleb(e[i][j]), 'f') for j in range(n)]
                      for i, n in enumerate(counts)]
        return [render_call(self.native, self.schema,
                           call_arguments(task, labels[r['id']], values=v, **context))
                for r, v in zip(rows, values)]

    def truncated(self, completion):
        return not (completion and completion[-1] in self.stops) and self.native.close not in self.decode(completion)

    def decode(self, tokens):
        return self.tokenizer.decode(tokens, skip_special_tokens=False)

    def execute_many(self, rows, completions):
        """The prediction is the compiled result of the reply's call."""
        return self.execute_calls(rows, [read_call(self.native, self.decode(c), self.schema) for c in completions])

    def execute_calls(self, rows, calls):
        task = self.cfg['task']
        if task == 'gsm8k':
            values = self.calculator.evaluate_many([c and c['expression'] for c in calls])
            return [None if v is None else str(v.normalize()) for v in values]
        if task == 'sat':
            return self.sat.execute_named(rows, [c and c['clauses'] for c in calls])
        if task == 'cub':
            return self.tool.execute_values(rows, [cub_codes(self.db, c) if c else None for c in calls])
        if task == 'superclevr':
            return self.tool.execute_many(rows, [json.dumps({'parts': []} | c) if c else '' for c in calls])
        if task == 'clutrr':
            return [c and self.task.compose_relations(c['relations'], {'query': tuple(r['input']['query']),
                        'edge_pairs': tuple(tuple(p) for p in r['input']['edge_pairs'])})
                    for r, c in zip(rows, calls)]
        raise NotImplementedError(task)


class NativeTool(NativeCalls, TextTool):
    """Text-only datasets: the public question text is the user turn, the schema goes in `tools`."""
    batcher = None

    def __init__(self, cfg):
        # Shared executors initialize before setup_native; native calls have no fixed prefix.
        super().__init__(dict(cfg, response_prefix=''))
        self.setup_native(cfg)
        if cfg.get('rollout_grammar'):
            # GRPO samples only legal CLUTRR calls and its gradient is that policy's.
            from embedded_programs.evaluation.paper_study.call_grammar import FORMATS, SampledCallConstraint, clutrr_alphabet, clutrr_row_grammar
            if (cfg['task'], cfg['rollout_grammar']) != ('clutrr', 'grammar_legal'):
                raise ValueError('rollout_grammar is implemented for CLUTRR grammar_legal only')
            algebra = self.task.executor().algebra
            self.rollout_constraint = SampledCallConstraint(
                self.tokenizer, self.stops, clutrr_row_grammar(cfg['backbone'], algebra, legal=True),
                clutrr_alphabet(FORMATS[cfg['backbone']], algebra.edge_relations))

    def bodies(self, rows):
        if self.cfg['task'] == 'gsm8k':
            return [r['input']['question'] for r in rows]
        if self.cfg['task'] == 'clutrr':
            # The text arm's body ends with a reply-format sentence that contradicts a tool call.
            return [clutrr_edges(r['input']) for r in rows]
        return super().bodies(rows)

    def prompts(self, rows):
        return [self.tokenizer.encode(self.native.prompt(body, self.schema, thinking=self.thinking),
                                      add_special_tokens=False) for body in self.bodies(rows)]

    def extend(self, item, tokens):
        return item + tokens

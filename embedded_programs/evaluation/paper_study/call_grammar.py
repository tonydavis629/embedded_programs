"""Grammar-constrained greedy decoding of one native tool call (an inference-only control).

The SFT and GRPO text baselines write one native tool call. An unreadable call, a call of the
wrong length or one the compiled program rejects counts as an error. This module removes the
format errors at inference time and changes nothing else: a call grammar accepts exactly the
well-formed calls, and a logits processor makes greedy decoding pick, at every step, the most
probable token that keeps the reply a prefix of some accepted call.

A grammar is a graph of literal text pieces. ``options(state)`` lists ``(piece, next state)``
pairs and ``final(state)`` marks a complete call. A *frontier* is the set of
``(state, consumed part of the next piece)`` pairs that the reply so far can reach; the reply is a
viable prefix while the frontier is not empty. Only public inputs build a grammar: the number of
edges of a CLUTRR chain, the Super-CLEVR listing and question, the frozen skeleton inventory and
the value vocabularies. Reference answers never enter.

Greedy shortcut: viability is prefix-closed, so a greedy reply that already satisfies a grammar
is also the constrained greedy reply under that grammar (every step's argmax was allowed).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import lru_cache, partial
import json
from types import SimpleNamespace
from typing import Callable

import torch

from embedded_programs.superclevr.program.programs import FUNCTIONS, OBJECT, OBJECT_SET, PART, PART_SET, RELATIONS, VALUE_DOMAINS
from embedded_programs.superclevr.program.program_inventory import PART_FILTER_VALUES, Inventory
from embedded_programs.superclevr.data.dataset import FILTER_ATTRIBUTES, FILTER_VALUES
from embedded_programs.superclevr.data.parts import PART_ATTRIBUTES, PART_KEYS
from embedded_programs.clutrr.algebra import INVALID


# ---------------------------------------------------------------- grammar engine

class Grammar:
    """Subclasses define ``start``, ``options(state)`` and ``final(state)``; states are hashable."""

    def indexed(self, state):
        """Options by first character, cached per state."""
        cache = self.__dict__.setdefault('_index', {})
        if state not in cache:
            table = {}
            for piece, following in self.options(state):
                table.setdefault(piece[0], []).append((piece, following))
            cache[state] = table
        return cache[state]


def start(grammar):
    return frozenset({(grammar.start, '')})


def advance(grammar, frontier, text):
    """Frontier after reading ``text``; empty when no accepted call has this prefix."""
    out, work = set(), [(state, consumed + text) for state, consumed in frontier]
    while work:
        state, rest = work.pop()
        if not rest:
            out.add((state, ''))
            continue
        for piece, following in grammar.indexed(state).get(rest[0], ()):
            if len(rest) < len(piece):
                if piece.startswith(rest):
                    out.add((state, rest))
            elif rest.startswith(piece):
                work.append((following, rest[len(piece):]))
    return frozenset(out)


def complete(grammar, frontier):
    return any(not consumed and grammar.final(state) for state, consumed in frontier)


def terminal(grammar, frontier):
    """Complete with nothing left to write."""
    return complete(grammar, frontier) and all(not c and not grammar.indexed(s) for s, c in frontier)


def dead(grammar, frontier):
    """Incomplete with nothing that may follow: a grammar with a semantic check can reach this."""
    return not complete(grammar, frontier) and all(not c and not grammar.indexed(s) for s, c in frontier)


def accepts(grammar, text):
    return complete(grammar, advance(grammar, start(grammar), text))


@dataclass(frozen=True)
class CallFormat:
    """One backbone's native call serialization (checked against its chat template in tests)."""
    head: str                    # call opening, formatted with the function name
    open: str                    # parameter opening, formatted with the key
    close: str                   # parameter closing
    sep: str                     # between parameters
    tail: str                    # call closing
    quote: Callable[[str], str]  # a string value
    item_sep: str                # between list items


FORMATS = {
    # Qwen3.5: array values are JSON (`tojson`), so items are separated by ", ".
    'qwen': CallFormat('<tool_call>\n<function={name}>\n', '<parameter={key}>\n', '\n</parameter>\n', '',
                       '</function>\n</tool_call>', json.dumps, ', '),
    # Gemma 4: bare keys, `<|"|>`-quoted strings, no spaces.
    'gemma': CallFormat('<|tool_call>call:{name}{{', '{key}:', '', ',', '}<tool_call|>',
                        lambda s: f'<|"|>{s}<|"|>', ','),
}


class CallGrammar(Grammar):
    """One call: each parameter at most once, in any order; the required ones must appear.

    ``check(finished)``, if given, must also hold to close the call; ``finished`` maps each
    written parameter to its grammar's final state.
    """

    def __init__(self, fmt, name, params, required, check=None):
        self.fmt, self.name, self.params, self.required, self.check = fmt, name, params, frozenset(required), check
        self.start = ('start',)

    def options(self, state):
        f = self.fmt
        if state[0] == 'start':
            return [(f.head.format(name=self.name) + f.open.format(key=k), ('in', (), k, g.start))
                    for k, g in self.params.items()]
        if state[0] == 'end':
            return []
        _, done, key, inner = state    # done: ((parameter, final state), ...) in writing order
        grammar = self.params[key]
        out = [(piece, ('in', done, key, n)) for piece, n in grammar.options(inner)]
        if grammar.final(inner):
            done = done + ((key, inner),)
            written = {k for k, _ in done}
            out += [(f.close + f.sep + f.open.format(key=k), ('in', done, k, self.params[k].start))
                    for k in self.params if k not in written]
            if self.required <= written and (self.check is None or self.check(dict(done))):
                out.append((f.close + f.tail, ('end',)))
        return out

    def final(self, state):
        return state == ('end',)


class StringList(Grammar):
    """A list of quoted strings: ``step(inner)`` gives each allowed item with its next inner state,
    ``done(inner)`` allows the closing bracket."""

    def __init__(self, fmt, inner, step, done):
        self.fmt, self.step, self.done = fmt, step, done
        self.start = (inner, 0, False)

    def options(self, state):
        inner, count, closed = state
        if closed:
            return []
        out = [(('[' if count == 0 else self.fmt.item_sep) + self.fmt.quote(item), (n, count + 1, False))
               for item, n in self.step(inner)]
        if self.done(inner):
            out.append(('[]' if count == 0 else ']', (inner, count, True)))
        return out

    def final(self, state):
        return state[2]


# ---------------------------------------------------------------- CLUTRR

class LegalChains:
    """Whether an edge-label prefix extends to a labeling with at least one legal bracketing.

    A full labeling is legal when some binary bracketing composes without an undefined step: the
    rule under which the compiled executor gives the call an answer. Unlabelled edges may take any
    label; within one bracketing every edge is a separate leaf, so the CKY union over free leaves
    decides existence exactly.
    """

    def __init__(self, algebra):
        names, table = algebra.relations, algebra.table.tolist()
        self.compose = {(a, b): names[table[i][j]] for i, a in enumerate(names) for j, b in enumerate(names)}
        self.free = frozenset(algebra.edge_relations)

    @lru_cache(maxsize=None)
    def combine(self, left, right):
        return frozenset(self.compose[a, b] for a in left for b in right) - {INVALID}

    @lru_cache(maxsize=None)
    def viable(self, labels, n):
        span = {(i, i + 1): frozenset((labels[i],)) if i < len(labels) else self.free for i in range(n)}
        for width in range(2, n + 1):
            for i in range(n - width + 1):
                span[i, i + width] = frozenset().union(
                    *(self.combine(span[i, k], span[k, i + width]) for k in range(i + 1, i + width)))
        return bool(span[0, n])


def clutrr_grammar(fmt, n, relations, legal=None):
    """``relations = [r_1, ..., r_n]`` for the n public edges; with ``legal``, only legal labelings."""
    def step(labels):
        if len(labels) == n:
            return []
        return [(r, labels + (r,)) for r in relations if legal is None or legal.viable(labels + (r,), n)]
    return CallGrammar(fmt, 'compose_relations', {'relations': StringList(fmt, (), step, lambda x: len(x) == n)},
                       ['relations'])


def clutrr_row_grammar(backbone, algebra, legal):
    """Row -> CLUTRR call grammar from the public edge count, one grammar object per length."""
    fmt, rule = FORMATS[backbone], LegalChains(algebra) if legal else None
    by_length = lru_cache(maxsize=None)(lambda n: clutrr_grammar(fmt, n, algebra.edge_relations, rule))
    return lambda row: by_length(len(row['input']['edge_pairs']))


def clutrr_alphabet(fmt, relations):
    """Every character a CLUTRR call can contain."""
    return set(fmt.head.format(name='compose_relations') + fmt.open.format(key='relations') + '[]' + fmt.item_sep
               + ''.join(map(fmt.quote, relations)) + fmt.close + fmt.sep + fmt.tail)


# ---------------------------------------------------------------- Super-CLEVR

def program_values():
    """Values each valued function accepts in both the parser and the inventory codec."""
    values = {f'filter_{a}': [v for v in VALUE_DOMAINS[f'filter_{a}'] if v in FILTER_VALUES[a]]
              for a in FILTER_ATTRIBUTES}
    values |= {f'filter_p{a}': [v for v in VALUE_DOMAINS[f'filter_p{a}'] if v in PART_FILTER_VALUES[a]]
               for a in PART_ATTRIBUTES}
    return values | {'relate': list(RELATIONS), 'parts_role': list(VALUE_DOMAINS['parts_role']),
                     'part_of': list(PART_KEYS)}


def completable(keys, values):
    """Skeletons whose every valued node has at least one allowed value (filters are optional)."""
    return [k for k in keys if all(values[f] for f in k.split() if FUNCTIONS[f].takes_value)]


def program_grammar(fmt, keys, values, check=None):
    """Postfix programs whose non-filter functions spell one of ``keys``, with at most one filter
    per attribute in each filter chain: exactly what ``parse`` and ``Inventory.encode`` accept.

    With ``check(programs) -> [bool]``, states also carry the written tokens and a token is
    allowed only if ``check`` passes the program prefix it ends."""
    split = [tuple(k.split()) for k in keys]
    full = set(split)
    nxt = {}
    for k in split:
        for i in range(len(k)):
            nxt.setdefault(k[:i], set()).add(k[i])

    def tokens(function):
        return [f'{function}={v}' for v in values[function]] if FUNCTIONS[function].takes_value else [function]

    def step(inner):
        skeleton, stack, written = inner
        out = []
        after = (lambda t: written + (t,)) if check else (lambda t: ())
        for function in sorted(nxt.get(skeleton, ())):
            arity = len(FUNCTIONS[function].inputs)
            pushed = stack[:len(stack) - arity] + ((FUNCTIONS[function].output, frozenset()),)
            out += [(t, (skeleton + (function,), pushed, after(t))) for t in tokens(function)]
        if stack and stack[-1][0] in (OBJECT_SET, PART_SET):
            kind, used = stack[-1]
            prefix, attributes = ('filter_', FILTER_ATTRIBUTES) if kind == OBJECT_SET else ('filter_p', PART_ATTRIBUTES)
            for a in attributes:
                if a not in used:
                    out += [(t, (skeleton, stack[:-1] + ((kind, used | {a}),), after(t))) for t in tokens(prefix + a)]
        if check and out:
            out = [o for o, ok in zip(out, check([n[2] for _, n in out])) if ok]
        return out

    return StringList(fmt, ((), (), ()), step, lambda inner: inner[0] in full)


class PartsList(Grammar):
    """``[[slot, key, color, material, size], ...]``: listed slots, each object's own part keys,
    part-space values, no repeated (slot, key)."""

    def __init__(self, fmt, part_keys, attribute_values):
        self.fmt, self.keys, self.values = fmt, part_keys, attribute_values
        self.start = ('between', ())

    def options(self, state):
        f = self.fmt
        if state[0] == 'closed':
            return []
        written = state[1]    # ((slot, key, color, material, size), ...)
        used = {o[:2] for o in written}
        if state[0] == 'between':
            out = [(('[' if not written else f.item_sep) + '[' + str(slot), ('field', written, (slot,)))
                   for slot, keys in enumerate(self.keys) if any((slot, k) not in used for k in keys)]
            return out + [('[]' if not written else ']', ('closed', written))]
        _, _, item = state
        if len(item) == 1:
            return [(f.item_sep + f.quote(k), ('field', written, item + (k,))) for k in self.keys[item[0]]
                    if (item[0], k) not in used]
        if len(item) < 2 + len(self.values):
            return [(f.item_sep + f.quote(v), ('field', written, item + (v,))) for v in self.values[len(item) - 2]]
        return [(']', ('between', written + (item,)))]

    def final(self, state):
        return state[0] == 'closed'


def superclevr_grammar(fmt, keys, values, part_keys, part_values, execution=None):
    """``scene_program(program, parts?)`` with the given skeletons and program values.

    With ``execution`` (``Executes.bound(row)``), program prefixes must pass its prefix check and
    the finished call must execute to an answer."""
    check = call = None
    if execution is not None:
        check = execution.prefixes
        call = lambda done: execution.call(done['program'][0][2], done['parts'][1] if 'parts' in done else ())
    return CallGrammar(fmt, 'scene_program', {'program': program_grammar(fmt, keys, values, check),
                                              'parts': PartsList(fmt, part_keys, part_values)}, ['program'], call)


def scene_grammar(tool, fmt, row, keys, values, execute=None):
    """One row's call grammar from its public listing: listed slots, their part keys, part values."""
    from embedded_programs.superclevr.tool import object_parts
    objects = tool.inputs.listing(row['input']['image_index'])['objects'][:tool.inputs.n_slots]
    attributes = dict(tool.part_space.attributes)
    return superclevr_grammar(fmt, keys, values, [list(object_parts(o)) for o in objects],
                              [list(attributes[a]) for a in ('color', 'material', 'size')],
                              execute and execute.bound(row))


class Executes:
    """Execution checks through the Super-CLEVR text tool itself (its decoder, its committed
    listing scene ``argmax_scene(base_scene)`` and its compiled executor).

    Whole call: the tool's prediction is not None. Program prefix: the newest complete
    subprogram (the top of the postfix stack) must execute when closed into an answer program
    (a set is counted, an object or part is queried). A failed subprogram fails every program
    that contains it, so this check never rejects a prefix of a call that executes. Subprograms
    with a part-attribute filter are not checked: part overrides written later can change them.
    """

    CLOSE = {OBJECT_SET: ('count',), OBJECT: ('query_shape',), PART_SET: ('owners', 'count'), PART: ('query_pcolor',)}

    def __init__(self, tool):
        self.tool = tool
        keys = set(tool.inventory.keys)
        for key in tool.inventory.keys:
            functions = key.split()
            for i in range(1, len(functions) + 1):
                keys.add(' '.join(self.closed(functions[:i])))
        # Same tool, with the closed subprogram skeletons added to the program codec.
        self.prefix_tool = copy.copy(tool)
        self.prefix_tool.inventory = Inventory(sorted(keys), [0] * len(keys))
        self.cache = {}

    def closed(self, tokens):
        """The top subprogram of a postfix prefix, closed into an answer program."""
        stack = []
        for i, token in enumerate(tokens):
            spec = FUNCTIONS[token.partition('=')[0]]
            begin = stack[-len(spec.inputs)][0] if spec.inputs else i
            del stack[len(stack) - len(spec.inputs):]
            stack.append((begin, spec.output))
        begin, kind = stack[-1]
        return list(tokens[begin:]) + list(self.CLOSE.get(kind, ()))

    def prefixes(self, row, programs):
        closed = [self.closed(p) for p in programs]
        todo = sorted({tuple(c) for c in closed if not any(t.startswith('filter_p') for t in c)
                       and (row['id'], tuple(c)) not in self.cache})
        found = self.prefix_tool.execute_many([row] * len(todo), [json.dumps({'program': list(c), 'parts': []}) for c in todo]) if todo else []
        self.cache.update({(row['id'], c): p is not None for c, p in zip(todo, found)})
        return [self.cache.get((row['id'], tuple(c)), True) for c in closed]

    def call(self, row, program, parts):
        payload = json.dumps({'program': list(program), 'parts': [list(o) for o in parts]})
        return self.tool.execute_many([row], [payload])[0] is not None

    def bound(self, row):
        if len(self.cache) > 1_000_000:
            self.cache.clear()
        return SimpleNamespace(prefixes=partial(self.prefixes, row), call=partial(self.call, row))


class LexicalRule:
    """SPACE's hard question-only rule, computed by its own lexical program head.

    Skeletons must pass the head's arity mask (one relate per relation word, one part key/role per
    part word, at least as many attribute slots as attribute words) and program values must be
    words with an exact surface-form mention in the question. The head reads the question tokens
    alone, through the frozen input embedding of the same base model.
    """

    def __init__(self, embedding, tokenizer, keys, lexicon):
        from embedded_programs.superclevr.reader.heads import LexicalProgramHead
        self.keys, self.tokenizer = list(keys), tokenizer
        self.head = LexicalProgramHead(n_skeletons=len(self.keys), hidden=embedding.weight.shape[-1],
                                       embedding=embedding, tokenizer=tokenizer, skeleton_keys=self.keys,
                                       lexicon=lexicon).to(embedding.weight.device).eval()

    def __call__(self, question):
        """(skeletons passing the mask, mentioned value words)."""
        batch = self.tokenizer([question], return_tensors='pt').to(self.head.arity.device)
        passing, mentioned = self.head.lexical_rule(batch['input_ids'], batch['attention_mask'].float())
        return ([k for k, ok in zip(self.keys, passing[0].tolist()) if ok],
                {w for w, ok in zip(self.head.vocab, mentioned[0].tolist()) if ok})


def lexical_program(rule, question, keys):
    """Skeletons and values under the lexical rule, with SPACE's fallback when nothing passes.

    SPACE's mask is a finite penalty, so a question no skeleton passes falls back to all of them.
    Returns (keys, values, level): level 0 both rules, 1 values only, 2 neither.
    """
    passing, words = rule(question)
    values = {f: [v for v in vs if v in words] for f, vs in program_values().items()}
    for level, candidates in ((0, passing), (1, keys)):
        allowed = completable(candidates, values)
        if allowed:
            return allowed, values, level
    return list(keys), program_values(), 2


# ---------------------------------------------------------------- decoding

class GreedyCallConstraint:
    """``generate(constraint=...)`` hook: greedy decoding restricted to each row's call grammar.

    ``bind(rows)`` builds one grammar per prompt before generation; ``processor(width, offset)``
    serves the generation batch starting at prompt ``offset``. Candidates are checked in descending
    score order and only the best allowed token keeps its score, so this is exact for greedy
    decoding only (not for sampling or for scoring a constrained policy).
    """

    def __init__(self, tokenizer, stops, grammar_of, top=64):
        self.tokenizer, self.stops, self.grammar_of, self.top = tokenizer, sorted(stops), grammar_of, top
        self.grammars, self._by_char = [], None

    def by_first_char(self):
        """Vocabulary as decoded alone, by first character: candidates when the top scores all fail."""
        if self._by_char is None:
            self._by_char = {}
            for token in range(len(self.tokenizer)):
                text = self.tokenizer.decode([token], skip_special_tokens=False)
                if text:
                    self._by_char.setdefault(text[0], []).append((token, text))
        return self._by_char

    def bind(self, rows):
        self.grammars = [self.grammar_of(row) for row in rows]

    def processor(self, prompt_width, offset=0):
        return _Processor(self, self.grammars[offset:], prompt_width)


class _Processor:
    def __init__(self, owner, grammars, width):
        self.owner, self.grammars, self.width = owner, grammars, width
        self.rows = None

    def decode(self, tokens):
        return self.owner.tokenizer.decode(tokens, skip_special_tokens=False)

    def reach(self, row, text):
        """Frontier of the reply ``text``; a decode that rewrites earlier text is read from scratch."""
        grammar = row['grammar']
        if text.startswith(row['text']):
            return advance(grammar, row['frontier'], text[len(row['text']):])
        return advance(grammar, start(grammar), text)

    def allowed(self, row, token):
        if token in self.owner.stops and complete(row['grammar'], row['frontier']):
            return True
        text = self.decode(row['tokens'] + [token])
        # A token must change the reply; otherwise empty decodes could fill the budget.
        return text != row['text'] and bool(self.reach(row, text))

    def accept(self, row, token):
        if token in self.owner.stops and complete(row['grammar'], row['frontier']):
            row['done'] = True
            return
        row['tokens'].append(token)
        text = self.decode(row['tokens'])
        row['frontier'], row['text'] = self.reach(row, text), text
        if not row['frontier']:
            raise RuntimeError('constrained decoding accepted a token outside the grammar')
        row['done'] = terminal(row['grammar'], row['frontier']) or dead(row['grammar'], row['frontier'])

    def fallback(self, row, scores):
        """Best allowed token outside the top scores: tokens whose own text extends the reply, then
        the exact in-context check in score order; the full vocabulary only as a last resort."""
        grammar, frontier = row['grammar'], row['frontier']
        firsts = {piece[len(c)] for s, c in frontier for piece, _ in grammar.options(s)
                  if len(piece) > len(c) and piece.startswith(c)}
        table = self.owner.by_first_char()
        candidates = [t for ch in firsts for t, text in table.get(ch, ()) if advance(grammar, frontier, text)]
        candidates += [t for t in self.owner.stops if complete(grammar, frontier)]
        values = scores[torch.tensor(candidates, dtype=torch.long, device=scores.device)].tolist() if candidates else []
        order = [t for _, t in sorted(zip(values, candidates), key=lambda x: -x[0])]
        choice = next((t for t in order if self.allowed(row, t)), None)
        if choice is None:
            choice = next((t for t in scores.argsort(descending=True).tolist() if self.allowed(row, t)), None)
        return choice

    def __call__(self, input_ids, scores):
        if self.rows is None:
            self.rows = [{'grammar': g, 'frontier': start(g), 'tokens': [], 'text': '', 'done': False}
                         for g in self.grammars[:len(input_ids)]]
        else:
            for row, token in zip(self.rows, input_ids[:, -1].tolist()):
                if not row['done']:
                    self.accept(row, token)
        top = scores.topk(min(self.owner.top, scores.shape[1]), -1).indices.tolist()
        out = torch.full_like(scores, -torch.inf)
        for b, row in enumerate(self.rows):
            if row['done']:
                # The call is closed: end the row (a stopped row's token is replaced by padding).
                out[b, self.owner.stops[0]] = 0.
                continue
            choice = next((t for t in top[b] if self.allowed(row, t)), None)
            if choice is None:
                choice = self.fallback(row, scores[b])
            if choice is None:    # no accepted call extends the reply: stop it unfinished
                row['done'] = True
                out[b, self.owner.stops[0]] = 0.
                continue
            out[b, choice] = scores[b, choice]
        return out


class SampledCallConstraint:
    """Sampling restricted to each row's call grammar, and the log-probability of that sampler.

    For GRPO rollouts and their policy gradient (``generate(constraint=...)`` and
    ``train_step(constraint=...)``). The allowed set at each step is exact: every token whose text
    keeps the reply a prefix of some accepted call, plus the stop tokens once the call is complete.
    It is found by walking a character trie of the vocabulary (tokens made only of ``alphabet``
    characters) alongside the grammar. Sampling from the masked scores renormalizes the model's
    distribution over that set, and ``logprobs`` recomputes the same set from the teacher-forced
    reply, so the gradient is that of the constrained policy. Token texts are decoded alone; this
    assumes decoding concatenates over the call's characters (checked by the behavior test).
    """

    def __init__(self, tokenizer, stops, grammar_of, alphabet):
        self.stops, self.grammar_of = sorted(stops), grammar_of
        self.text, self.trie = {}, {}
        for token in range(len(tokenizer)):
            text = tokenizer.decode([token], skip_special_tokens=False)
            if text and set(text) <= alphabet:
                self.text[token] = text
                node = self.trie
                for ch in text:
                    node = node.setdefault(ch, {})
                node.setdefault(None, []).append(token)
        self.cache, self.grammars, self.by_prompt = {}, [], {}

    def bind(self, rows, prompts):
        """Grammars of one rollout batch, in prompt order; training looks them up by prompt ids."""
        self.grammars = [self.grammar_of(r) for r in rows]
        self.by_prompt = {tuple(p): g for p, g in zip(prompts, self.grammars)}

    def allowed(self, grammar, text):
        """Sorted token ids allowed after the reply ``text``."""
        key = (id(grammar), text)
        if key not in self.cache:
            frontier = advance(grammar, start(grammar), text)
            if not frontier:
                raise ValueError(f'reply outside the call grammar: {text!r}')
            out, work = [], [(self.trie, frontier)]
            while work:
                node, reached = work.pop()
                for ch, child in node.items():
                    if ch is not None and (following := advance(grammar, reached, ch)):
                        out += child.get(None, ())
                        work.append((child, following))
            out += self.stops if complete(grammar, frontier) else []
            self.cache[key] = (sorted(set(out)), terminal(grammar, frontier))
        return self.cache[key]

    def processor(self, prompt_width, offset=0):
        return _SampledProcessor(self, self.grammars[offset:])

    def logprobs(self, logits, ids, n_prompt, *, first, completion_mask):
        """Teacher-forced completion tokens under the same allowed sets."""
        choices = [[[] for _ in range(logits.shape[1])] for _ in range(len(ids))]
        for b, n in enumerate(n_prompt):
            grammar, text = self.by_prompt[tuple(ids[b, :n].tolist())], ''
            for column in completion_mask[b].nonzero().flatten().tolist():
                token = int(ids[b, first + column])
                allowed, _ = self.allowed(grammar, text)
                if token not in allowed:
                    raise ValueError('rollout token outside the call grammar')
                choices[b][column] = allowed
                text += self.text.get(token, '')
        width = max(1, max(len(c) for row in choices for c in row))
        allowed = torch.full((*completion_mask.shape, width), -1, dtype=torch.long)
        for b, row in enumerate(choices):
            for column, c in enumerate(row):
                allowed[b, column, :len(c)] = torch.tensor(c, dtype=torch.long)
        allowed = allowed.to(logits.device)
        candidate = logits.gather(2, allowed.clamp_min(0)).masked_fill(allowed < 0, -torch.inf)
        chosen = logits.gather(2, ids[:, first:, None]).squeeze(-1)
        return torch.where(completion_mask, chosen - candidate.logsumexp(-1), 0.)


class _SampledProcessor:
    def __init__(self, owner, grammars):
        self.owner, self.grammars, self.rows = owner, grammars, None

    def __call__(self, input_ids, scores):
        owner = self.owner
        if self.rows is None:
            self.rows = [{'grammar': g, 'text': '', 'closed': False, 'done': False}
                         for g in self.grammars[:len(input_ids)]]
        else:
            for row, token in zip(self.rows, input_ids[:, -1].tolist()):
                # After a closed call the only token is a stop, or padding once a stop string ended the row.
                row['done'] = row['done'] or row['closed'] or token in owner.stops
                row['text'] += '' if row['done'] else owner.text[token]
        out = torch.full_like(scores, -torch.inf)
        for b, row in enumerate(self.rows):
            if not row['done']:
                allowed, row['closed'] = owner.allowed(row['grammar'], row['text'])
            if row['done']:
                out[b, owner.stops[0]] = 0.   # finished rows are padded by generate
                continue
            index = torch.tensor(allowed, device=scores.device)
            out[b, index] = scores[b, index]
        return out

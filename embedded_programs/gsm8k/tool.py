"""External text-tool baseline: bounded arguments to the shared compiled arithmetic.

Text parsing is confined to the external baseline. SPACE obtains its arguments directly
from learned tensor distributions in its forward pass. Both use the same compiled
number extractor, constant values, operator kernels and program bounds.
"""
from __future__ import annotations

import ast
from decimal import Decimal

import torch

from embedded_programs.gsm8k.program.arithmetic_solver import ArithmeticSolver, STATUS_OK
from embedded_programs.gsm8k.program.number_extractor import ArithNumberExtractor
from embedded_programs.gsm8k.reader.constant_bank import (
    DEFAULT_CONSTANTS, constant_me, place_constant_values,
)
from embedded_programs.gsm8k.program.number_extractor import tokenize_prompt
from embedded_programs.gsm8k.data.answer_only import pad_ids
from embedded_programs.gsm8k.arguments import OPERATIONS


def arithmetic_instruction(max_ops=10):
    return (f"Write an arithmetic program with at most {max_ops} steps. "
        'Write only program = [["op", left_index, right_index], ...]. '
        'Use add, sub, mul or div. Arguments must be indices into the supplied input list '
        'or earlier step results, never literal answer values. Step 0 writes the next index '
        'after the input list; each subsequent step writes the next index. The result is '
        'the last step value. An empty program returns the last input value. '
        'Invalid references and division by zero fail. Do not write the final answer.')


def parse_program(text, *, n_inputs, max_ops):
    """Read an exact list/assignment without repairing model-written references."""
    text = text.strip()
    if text.startswith('```') and text.endswith('```'):
        text = text.split('\n', 1)[-1].rsplit('```', 1)[0].strip()
    try:
        body = ast.parse(text, mode='exec').body
        if len(body) != 1:
            return None
        node = body[0]
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id != 'program':
                return None
            node = node.value
        elif isinstance(node, ast.Expr):
            node = node.value
        else:
            return None
        program = ast.literal_eval(node)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None
    if not isinstance(program, list) or len(program) > max_ops:
        return None
    for t, step in enumerate(program):
        if not isinstance(step, list) or len(step) != 3 or step[0] not in OPERATIONS:
            return None
        if any(type(ref) is not int or not 0 <= ref < n_inputs + t for ref in step[1:]):
            return None
    return program


class ArithmeticTool:
    def __init__(self, tokenizer, *, device, max_ops=10):
        self.tokenizer, self.device, self.max_ops = tokenizer, device, max_ops
        self.solver = ArithmeticSolver(16 + len(DEFAULT_CONSTANTS) + max_ops, max_ops, top_k=1).to(device)
        self.extractor = ArithNumberExtractor(tokenizer, max_operands=16, n_slots=self.solver.n_slots).to(device)
        self.constant_m, self.constant_e = [x.to(device) for x in constant_me()]

    @torch.no_grad()
    def leaves(self, row):
        return self.leaves_many([row])

    @torch.no_grad()
    def leaves_many(self, rows):
        # Only public question text enters extraction. No training/evaluation labels
        # or annotation-based support filters are accepted by this interface.
        ids, _ = pad_ids([tokenize_prompt(self.tokenizer, row['input']['question']) for row in rows],
                         self.tokenizer.pad_token_id, side='right')
        _, m, e, n = self.extractor(ids.to(self.device))
        return place_constant_values(m, e, n, self.constant_m, self.constant_e)

    def body(self, row):
        return self.bodies([row])[0]

    def bodies(self, rows):
        m, e, n = [x.tolist() for x in self.leaves_many(rows)]
        bodies = []
        for i, row in enumerate(rows):
            values = [format(Decimal(m[i][j]).scaleb(e[i][j]), 'f') for j in range(n[i])]
            inputs = '\n'.join(f'{j}: {value}' for j, value in enumerate(values))
            bodies.append(row['input']['question'] + '\n\nInput values (index: value):\n' + inputs)
        return bodies

    @torch.no_grad()
    def execute(self, row, text):
        return self.execute_many([row], [text])[0]

    @torch.no_grad()
    def execute_many(self, rows, texts):
        m, e, n = self.leaves_many(rows)
        counts = n.tolist()
        programs = [parse_program(text, n_inputs=count, max_ops=self.max_ops) for text, count in zip(texts, counts)]
        ops = torch.zeros(len(rows), self.max_ops, 4, dtype=torch.long)
        ops[:, :, 0] = -1
        for b, program in enumerate(programs):
            for t, (op, left, right) in enumerate(program or []):
                ops[b, t] = torch.tensor([OPERATIONS.index(op), left, right, counts[b] + t])
        m, e, status = [x.tolist() for x in self.solver.solve_program(m, e, ops.to(self.device), n)]
        return [str(Decimal(m[i]).scaleb(e[i])) if programs[i] is not None and status[i] == STATUS_OK else None
                for i in range(len(rows))]

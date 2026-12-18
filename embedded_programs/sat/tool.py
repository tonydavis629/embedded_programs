"""Generated coordinate arguments interpreted and solved entirely with tensor programs.

The public condition count fixes the number of required clauses. Neither reference
clauses nor answers enter this interface. Solver overflow is an abstention.
"""
import torch

from embedded_programs.sat.program import DPLL
from embedded_programs.gsm8k.data.answer_only import pad_ids
from embedded_programs.sat.program.coord_interpreter import SatCoordInterpreter



class SatTool:
    def __init__(self, tokenizer, *, device, prefix='<SAT_PROGRAM>\n', n_max=130,
                 m_max=130, k_max=9, d_max=5, solver_steps=31,
                 max_program_bytes=32768, max_line_bytes=256, execution_batch=8):
        self.device, self.tokenizer = device, tokenizer
        self.prefix = tokenizer.encode(prefix, add_special_tokens=False)
        self.execution_batch = execution_batch
        self.interpreter = SatCoordInterpreter(tokenizer, n_max=n_max, m_max=m_max,
            k_max=k_max, max_program_bytes=max_program_bytes, max_lines=m_max + 4,
            max_line_bytes=max_line_bytes).to(device)
        self.solver = DPLL(n_max=n_max, m_max=m_max, k_max=k_max,
                           d_max=d_max, max_steps=solver_steps).to(device)

    @torch.no_grad()
    def execute_named(self, rows, calls):
        """Native call arguments: clauses of named literals (`name` or `not name`) straight into DPLL.

        Distinct names become variables 1..V in first-appearance order; the same name is the
        same fact. The clause count must equal the condition count. Anything else is invalid.
        """
        m_max, k_max = self.solver.m_max, self.solver.k_max
        clauses = torch.zeros(len(rows), m_max, k_max, dtype=torch.long)
        n_vars, n_clauses = torch.ones(len(rows), dtype=torch.long), torch.ones(len(rows), dtype=torch.long)
        ok = [False] * len(rows)
        for b, (row, call) in enumerate(zip(rows, calls)):
            clauses[b, 0, 0] = 1  # trivially satisfiable placeholder for invalid rows
            if not (isinstance(call, list) and len(call) == len(row['input']['conditions']) <= m_max and all(
                    isinstance(c, list) and 0 < len(c) <= k_max and all(isinstance(x, str) and x.strip() for x in c)
                    for c in call)):
                continue
            names = {}
            for j, clause in enumerate(call):
                for k, literal in enumerate(clause):
                    negated = literal.startswith('not ')
                    name = literal.removeprefix('not ').strip()
                    clauses[b, j, k] = (-1 if negated else 1) * names.setdefault(name, len(names) + 1)
            if len(names) <= self.solver.n_max:
                n_vars[b], n_clauses[b], ok[b] = len(names), len(call), True
            else:
                clauses[b] = 0
                clauses[b, 0, 0] = 1
        predictions = []
        for start in range(0, len(rows), self.execution_batch):
            part = slice(start, start + self.execution_batch)
            output = self.solver({'clauses': clauses[part].to(self.device), 'n_vars': n_vars[part].to(self.device),
                                  'n_clauses': n_clauses[part].to(self.device)})
            solved = ~output['overflow_flag'] & (output['sat_flag'] | output['unsat_flag'])
            predictions.extend(bool(sat) if good and done else None for good, done, sat in
                               zip(ok[part], solved.tolist(), output['sat_flag'].tolist()))
        return predictions

    @torch.no_grad()
    def execute_many(self, rows, completions):
        predictions = []
        for start in range(0, len(rows), self.execution_batch):
            batch = rows[start:start + self.execution_batch]
            tokens = [self.prefix + list(c) for c in completions[start:start + len(batch)]]
            ids, _ = pad_ids(tokens, int(self.tokenizer.pad_token_id), side='right')
            ids = ids.to(self.device)
            abi = self.interpreter(ids)
            # A partial formula cannot stand in for the complete supplied problem.
            program_bytes, byte_mask = self.interpreter._reconstruct_bytes(ids)
            closed = self.interpreter._marker_end_byte(
                program_bytes, byte_mask, self.interpreter.close_marker) >= 0
            counts = torch.tensor([len(r['input']['conditions']) for r in batch], device=self.device)
            output = self.solver({k: abi[k] for k in ('clauses', 'n_vars', 'n_clauses')})
            valid = (abi['valid'] & closed & (abi['n_clauses'] == counts)
                     & ~output['overflow_flag'] & (output['sat_flag'] | output['unsat_flag']))
            predictions.extend(bool(sat) if ok else None
                               for ok, sat in zip(valid.tolist(), output['sat_flag'].tolist()))
        return predictions

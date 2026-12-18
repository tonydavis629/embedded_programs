"""SAT text baselines execute generated coordinates using the same compiled solver."""
import torch

from embedded_programs.sat.tool import SatTool


class CharTokenizer:
    pad_token_id, eos_token_id, vocab_size = 0, 1, 128
    all_special_ids = [0, 1]

    def get_vocab(self):
        return {chr(i): i for i in range(128)}

    def encode(self, text, **kwargs):
        return list(map(ord, text))

    def decode(self, ids, **kwargs):
        return ''.join(map(chr, ids))


def test_coordinate_calls_compose_negation_and_reject_incomplete_programs():
    torch.set_num_threads(2)
    tok = CharTokenizer()
    tool = SatTool(tok, device='cpu', n_max=8, m_max=8, k_max=3,
                   max_program_bytes=1024, max_line_bytes=96)
    public = {'id': 'problem', 'input': {'conditions': ['condition A', 'condition B']}}
    programs = ['CLAUSE 0.0.0\nCLAUSE -0.0.0\n</SAT_PROGRAM>',
                'CLAUSE 0.0.0\nCLAUSE 0.0.1\n</SAT_PROGRAM>',
                'CLAUSE 0.0.0\n</SAT_PROGRAM>',
                'CLAUSE 0.0.0\nCLAUSE -0.0.0\n',
                'Answer: satisfiable\n</SAT_PROGRAM>']
    assert tool.execute_many([public] * len(programs), [tok.encode(p) for p in programs]) == [
        False, True, None, None, None]
    # Reference fields are never consulted, even when supplied maliciously.
    poisoned = public | {'answer': False, 'clauses': [[1], [-1]]}
    assert tool.execute_many([poisoned], [tok.encode(programs[1])]) == [True]


def test_sat_prompt_uses_public_problem_and_shared_coordinate_grammar():
    from embedded_programs.evaluation.paper_study.backends import text_body, text_instruction
    from embedded_programs.sat.reader.generation import sat_cot_messages
    row = {'input': {'scenario': 'Public scenario', 'variable_mapping': 'x(i)',
                     'conditions': ['1. A holds.'], 'question': 'Can all hold?',
                     'readable': 'SECRET PROGRAM'}, 'answer': 'SECRET ANSWER'}
    body = text_body('sat', row)
    assert 'SECRET' not in body and 'A holds.' in body
    assert text_instruction('sat') == sat_cot_messages('', grammar='coord')[0]['content']

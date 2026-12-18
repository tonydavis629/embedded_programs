"""Text controls use the same public leaves and bounded compiled arithmetic as SPACE."""
import torch
from decimal import Decimal

from embedded_programs.gsm8k.tool import ArithmeticTool


class CharTokenizer:
    eos_token_id, pad_token_id = 1, 0

    def encode(self, text, **kwargs):
        return list(map(ord, text))


def row(question):
    return {'id': 'public', 'input': {'question': question}, 'metadata': {'group': 'public'}}


def test_program_can_use_only_visible_values_constants_and_prior_results():
    tool = ArithmeticTool(CharTokenizer(), device='cpu', max_ops=10)
    r = row('A store has 48 apples.')
    assert Decimal(tool.execute(r, 'program = [["div",0,2],["add",0,4]]')) == Decimal(72)
    assert tool.execute(r, 'program = [["add",0,72]]') is None
    assert tool.execute(r, 'program = [["add",0,4]]') is None
    assert tool.execute(r, 'program = [["pow",0,2]]') is None
    assert tool.execute(r, 'answer = 72') is None
    assert '0: 48' in tool.body(r)
    assert '3: 100' in tool.body(r)


def test_invalid_arithmetic_fails_and_grouped_numbers_are_not_rewritten_in_python():
    tool = ArithmeticTool(CharTokenizer(), device='cpu', max_ops=2)
    r = row('There were 1,200 items and 0 left.')
    assert tool.execute(r, 'program = [["div",0,1],["add",0,0]]') is None
    assert Decimal(tool.execute(r, 'program = [["add",0,1]]')) == Decimal(1200)
    assert tool.execute(r, 'program = [["add",0,1],["add",0,1],["add",0,1]]') is None
    # Zero-step readout is also shared: the last fixed leaf is 100.
    assert Decimal(tool.execute(r, 'program = []')) == Decimal(100)


def test_text_and_onehot_compiled_readouts_agree_on_the_executed_program():
    tool = ArithmeticTool(CharTokenizer(), device='cpu', max_ops=2)
    r = row('There are 3 red and 4 blue objects.')
    m, e, n = tool.leaves(r)
    slots = m.shape[1]
    po = torch.zeros(1, 2, 6); po[0, 0, 0] = 1.; po[0, 1, 5] = 1.
    pl = torch.zeros(1, 2, slots); pl[:, :, 0] = 1.
    pr = torch.zeros_like(pl); pr[:, :, 1] = 1.
    pt = torch.zeros_like(pl); pt[:, :, int(n[0])] = 1.
    result = tool.solver(m, e, n, po, pl, pr, pt)
    assert result.answer_valid.item()
    assert result.answer_m.item() == 7 and result.answer_e.item() == 0
    assert tool.execute(r, 'program = [["add",0,1]]') == '7'

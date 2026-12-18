"""Lower a bounded arithmetic register schema to the canonical solver's constants.

The numeric domain is too large to tabulate. ADD/SUB/MUL/DIV therefore use the
existing int64 kernels; compilation supplies their finite operation basis,
register coordinates and exact decimal scaling table.
"""
import torch

from embedded_programs.compilers._ops import OP_ADD, OP_SUB, OP_MUL, OP_DIV

OPERATIONS = ('add', 'subtract', 'multiply', 'divide', 'init', 'noop')


def power_of_ten_table(max_power):
    """Integer construction avoids floating-point rounding of large powers."""
    return torch.tensor([10 ** k for k in range(max_power + 1)], dtype=torch.long)


def compile_arithmetic(schema):
    from embedded_programs.gsm8k.program.arith_kernels import MAX_POW10

    if schema['algorithm'] != 'sparse_arithmetic_registers':
        raise ValueError('unsupported arithmetic algorithm')
    operations = tuple(schema['operations'])
    if not 4 <= len(operations) <= len(OPERATIONS) or operations != OPERATIONS[:len(operations)]:
        raise ValueError('operation order must match the arithmetic adapter basis: ' + str(OPERATIONS))
    if min(schema['n_slots'], schema['top_k'], schema['k_in']) <= 0 or schema['max_ops'] < 0:
        raise ValueError('register/support bounds must be positive and max_ops nonnegative')
    if schema['n_slots'] <= schema['max_ops']:
        raise ValueError('arithmetic registers need at least one operand slot')
    return {'op_codes': torch.tensor([OP_ADD, OP_SUB, OP_MUL, OP_DIV]),
            'slot_ids': torch.arange(schema['n_slots'], dtype=torch.long),
            'powers_of_ten': power_of_ten_table(MAX_POW10)}

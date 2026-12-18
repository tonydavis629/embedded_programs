"""Finite named bases and deterministic function/rule lowering.

As in Tracr, domain order fixes the categorical basis. Source functions execute
only during compilation; the emitted one-hot kernel implements the multilinear
extension on independent input distributions. Sparse rules (ALTA-style) specify
only defined transitions, with an explicit default for the remaining cells.
"""
from dataclasses import dataclass
from itertools import product
from typing import Callable

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class Domain:
    name: str
    values: tuple

    def __post_init__(self):
        if not self.values or len(set(self.values)) != len(self.values):
            raise ValueError(f'domain {self.name!r} must be nonempty and unique')

    def index(self, value):
        try:
            return self.values.index(value)
        except ValueError:
            raise ValueError(f'{value!r} is outside domain {self.name!r}') from None


@dataclass(frozen=True)
class FiniteMap:
    inputs: tuple[Domain, ...]
    output: Domain
    indices: torch.Tensor

    @property
    def kernel(self):
        """``[product(input sizes), output size]`` fixed categorical pushforward."""
        return F.one_hot(self.indices.flatten(), len(self.output.values)).float()


def tabulate(inputs: tuple[Domain, ...], function: Callable, *, dtype=torch.float32):
    """Evaluate a scalar function on a declared Cartesian domain, in row-major order."""
    shape = tuple(len(d.values) for d in inputs)
    return torch.tensor([function(*args) for args in product(*(d.values for d in inputs))],
                        dtype=dtype).reshape(shape)


def compile_function(inputs: tuple[Domain, ...], output: Domain, function: Callable) -> FiniteMap:
    """Lower a readable finite function; no callable is retained by the result."""
    indices = tabulate(inputs, lambda *args: output.index(function(*args)), dtype=torch.long)
    return FiniteMap(inputs, output, indices)


def compile_rules(inputs: tuple[Domain, ...], output: Domain, rules, *, default) -> FiniteMap:
    """Lower ``[(input_tuple, output_value), ...]``; conflicting rules are errors."""
    table = torch.full(tuple(len(d.values) for d in inputs), output.index(default), dtype=torch.long)
    defined = {}
    for arguments, result in rules:
        if len(arguments) != len(inputs):
            raise ValueError('rule arity does not match input domains')
        key = tuple(d.index(a) for d, a in zip(inputs, arguments))
        value = output.index(result)
        if key in defined and defined[key] != value:
            raise ValueError(f'conflicting rules for {arguments!r}')
        table[key] = defined[key] = value
    return FiniteMap(inputs, output, table)

"""The frozen CLUTRR family algebra from the dataset generator YAML files."""
from __future__ import annotations

from pathlib import Path

import torch

from embedded_programs.clutrr.data import DATA_ROOT, KinshipRow

INVALID = "INVALID"
EDGE_RELATIONS = (
    "aunt", "brother", "daughter", "father", "granddaughter", "grandfather",
    "grandmother", "grandson", "husband", "mother", "sister", "son", "uncle", "wife",
)
TARGET_RELATIONS = (
    "aunt", "brother", "daughter", "daughter-in-law", "father", "father-in-law",
    "granddaughter", "grandfather", "grandmother", "grandson", "mother", "mother-in-law",
    "nephew", "niece", "sister", "son", "son-in-law", "uncle",
)
RESULT_RELATIONS = tuple(sorted(set(EDGE_RELATIONS) | set(TARGET_RELATIONS))) + (INVALID,)
# Words a story sentence can state for one edge: the 14 edge relations, plus niece/nephew, which
# occur only when a sentence states an aunt/uncle edge from the other side ("[A]'s niece [B]").
STATED_RELATIONS = EDGE_RELATIONS + ("nephew", "niece")
GENDERS = ("male", "female")
ABSTRACT_RELATIONS = {
    "child", "inv-child", "grand", "inv-grand", "un", "inv-un", "in-law",
    "inv-in-law", "sibling", "SO",
}


class KinshipAlgebra:
    """Name-level composition; the second name supplies the output entity gender."""

    def __init__(self, root: Path = DATA_ROOT):
        from embedded_programs.compilers.solver_compiler import compile_clutrr
        from embedded_programs.compilers.solver_schemas import clutrr_schema

        schema = clutrr_schema(root)
        self._install(schema, compile_clutrr(schema))

    @classmethod
    def from_compiled(cls, schema, tensors):
        """Restore public name metadata and emitted rules without generator file I/O."""
        algebra = cls.__new__(cls)
        algebra._install(schema, tensors)
        return algebra

    def _install(self, schema, tensors):
        from embedded_programs.compilers.solver_compiler import relation_metadata

        self.relations = tuple(schema['relations'])
        self.edge_relations = tuple(schema['edge_relations'])
        self.index = {name: i for i, name in enumerate(self.relations)}
        self.edge_index = {name: i for i, name in enumerate(self.edge_relations)}
        self.invalid_index = self.index[schema['invalid']]
        self.name_info, self.inverse = relation_metadata(schema)
        self.tensors = {name: value.detach().clone() for name, value in tensors.items()}
        self.table = self.tensors['table']
        self.defined_pair_count = int((self.table != self.invalid_index).sum())

    @property
    def num_relations(self) -> int:
        return len(self.relations)

    def sentence_table(self) -> torch.Tensor:
        """``[direction, tail gender, stated, edge label]`` map from a sentence reading to the edge
        label (the relation of tail to head). Direction 0: the sentence says the tail is the head's
        ``stated``, so the label is ``stated`` itself. Direction 1: it says the head is the tail's
        ``stated``, so the label is the gendered inverse. Readings with no edge label (a forward
        niece, a reversed aunt) get no mass."""
        return self.tensors['sentence_table'].clone()

    def compose(self, left: str, right: str) -> str:
        if left == INVALID or right == INVALID:
            return INVALID
        return self.relations[int(self.table[self.index[left], self.index[right]])]

    def compose_sequence(self, sequence: tuple[str, ...] | list[str]) -> str:
        """Left fold for diagnostics only; training marginalizes all bracketings."""
        if not sequence:
            return INVALID
        value = sequence[0]
        for relation in sequence[1:]:
            value = self.compose(value, relation)
        return value


def audit_proof_states(dataset: dict[str, list[KinshipRow]],
                       derivation_splits: tuple[str, ...] = ("train", "validation")) -> dict:
    """Check observed supervision without allowing test rows to define executor knowledge."""
    if "test" in derivation_splits:
        raise ValueError("test proof states cannot define or audit executor knowledge")
    algebra = KinshipAlgebra()
    observed, mismatches, instances = set(), 0, 0
    for split in derivation_splits:
        for row in dataset[split]:
            for left, right, result in row.proof_compositions:
                instances += 1
                observed.add((left, right, result))
                mismatches += algebra.compose(left, right) != result
    return {
        "derivation_splits": list(derivation_splits), "instances": instances,
        "distinct_observed_rules": len(observed), "mismatches": mismatches,
        "generator_defined_name_pairs": algebra.defined_pair_count,
    }


def coverage_report(dataset: dict[str, list[KinshipRow]]) -> dict[str, dict[str, int]]:
    """Report gold reachability without changing the generator-derived table."""
    from embedded_programs.clutrr.program import hard_answer_set

    algebra = KinshipAlgebra()
    report = {}
    for split, rows in dataset.items():
        answer_sets = [hard_answer_set(row.edge_relations, algebra) for row in rows]
        report[split] = {
            "rows": len(rows),
            "target_covered": sum(row.target in answers for row, answers in zip(rows, answer_sets)),
            "unique_answer": sum(len(answers) == 1 for answers in answer_sets),
            "ambiguous_answer": sum(len(answers) > 1 for answers in answer_sets),
        }
    return report


def compose(sequence: tuple[str, ...] | list[str]) -> str:
    """Left-compose a named sequence for direct algebra diagnostics."""
    return KinshipAlgebra().compose_sequence(sequence)

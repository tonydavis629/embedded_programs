"""Internalized SATBench helpers (https://github.com/Anjiang-Wei/SATBench).

We use only ``structured_cores`` (CNF construction strategies) and
``cnf_utils`` (variable encode/decode, readable rendering). Vendored here
to avoid an out-of-tree dependency on the SATBench repo.
"""
from embedded_programs.sat.data._satbench.cnf_utils import decode, encode, extract_readable_subset, generate_clause_space
from embedded_programs.sat.data._satbench.structured_cores import build_structured_sat_from_unsat, build_structured_unsat_cnf

__all__ = [
    "build_structured_sat_from_unsat",
    "build_structured_unsat_cnf",
    "decode",
    "encode",
    "extract_readable_subset",
    "generate_clause_space",
]

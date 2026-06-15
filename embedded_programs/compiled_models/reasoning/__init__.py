"""
Reasoning engines for symbolic and differentiable inference.

Four variants are provided:
- HornClauseEngine: ALTA-compiled forward chaining over ProofWriter problems with
  universal unary rules handled via matrix multiplication and entity-specific/binary
  rules handled via a separate ground-rule pass.
- BCPEngine: unit propagation over CNF clause lists, operating on a flat variable
  state vector rather than an entity-predicate truth table.
- SoftBCPEngine: differentiable relaxation of BCP using sigmoid-gated rule firing,
  suitable for end-to-end training.
- SlotEncoder: maps transformer hidden states to SoftBCPInputs via iterative slot
  attention, replacing explicit entity/predicate classifiers.
"""

from embedded_programs.compiled_models.reasoning.bcp_engine import BCPEngine, MAX_ENTITY_SLOTS, MAX_PRED_SLOTS
from embedded_programs.compiled_models.reasoning.hard_matrix_engine import HardMatrixEngine
from embedded_programs.compiled_models.reasoning.horn_clause_engine import HornClauseEngine
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import SoftBCPEngine, SoftBCPInputs
from embedded_programs.compiled_models.reasoning.slot_encoder import SlotEncoder

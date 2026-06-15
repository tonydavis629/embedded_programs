from embedded_programs.compiled_models.reasoning.bcp_engine import BCPEngine, MAX_ENTITY_SLOTS, MAX_PRED_SLOTS
from embedded_programs.compiled_models.reasoning.horn_clause_engine import HornClauseEngine
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import SoftBCPEngine, SoftBCPInputs
from embedded_programs.compiled_models.reasoning.slot_encoder import SlotEncoder
from embedded_programs.compiled_models.addition.addition_adder import Spirit20Adder, add, build_model, OUTPUT_DIGITS, MAX_ADDEND
from embedded_programs.compiled_models.reasoning.fol import (
    UniversalFOLTransformer,
    encode_kb,
    extract_facts,
    symbolic_forward_chain,
    standard_kb,
    ENTITIES,
    ENT_IDX,
    N_ENTITIES,
    UNARY_PREDICATES,
    PRED_IDX,
    BINARY_RELATIONS,
    N_BINARY,
    N_UNARY,
    D_MODEL as FOL_D_MODEL,
)
from embedded_programs.compiled_models.kinematics.kinematics import (
    LoopedKinematicTransformer,
    kinematics_ground_truth,
    OUT_V1,
    OUT_DX1,
    OUT_V1SQ,
    OUT_V2,
    OUT_DX2,
    OUT_DX_TOTAL,
    D_MODEL as KINEMATICS_D_MODEL,
)

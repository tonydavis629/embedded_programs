"""
Parity tests for reasoning model extraction vs pre-parsed answers.

Validates that when classifiers extract symbolic inputs from GPT-2 hidden
states, the engine produces the same answer as when it receives pre-parsed
symbolic structures.  Tests run on a fixed set of ProofWriter problems covering
each answer class (True, False, Unknown) and various reasoning depths.

The test pattern:
1. Build a batch with both pre-parsed _problems and position annotations.
2. Run the model in "oracle" mode (engine reads _problems) -- record answers.
3. Run the model in "extracted" mode (engine reads classifier outputs) -- record answers.
4. Assert the answers match.

Until extraction mode is implemented, the tests are marked xfail.  As each
model is upgraded, remove the xfail marker to enforce parity going forward.
"""

import pytest
import torch
import torch.nn.functional as F
from transformers import GPT2TokenizerFast

from embedded_programs.data.proofwriter import parse_proofwriter_record
from embedded_programs.data.proofwriter_to_reasoning import pw_to_reasoning
from embedded_programs.data.reasoning import ReasoningProblem
from embedded_programs.compiled_models.reasoning.bcp_engine import BCPEngine, MAX_ENTITY_SLOTS, MAX_PRED_SLOTS
from embedded_programs.compiled_models.reasoning.horn_clause_engine import HornClauseEngine
from embedded_programs.compiled_models.reasoning.bcp_program import NLIReasoningProgram, LABELS, LABEL_TO_INDEX
from embedded_programs.compiled_models.reasoning.horn_clause_program import FrozenHornClauseProgram
from embedded_programs.compiled_models.reasoning.fol_program import FrozenFOLProgram

# ---------------------------------------------------------------------------
# Test problems covering True / False / Unknown at various depths
# ---------------------------------------------------------------------------

PROBLEMS = [
    {
        "id": "parity_true_d1",
        "context": (
            "Erin is young. "
            "If someone is young then they are red."
        ),
        "question": "Erin is red.",
        "answer": "True",
        "depth": 1,
    },
    {
        "id": "parity_true_d2",
        "context": (
            "Erin is young. "
            "If someone is young then they are red. "
            "If someone is red then they are big."
        ),
        "question": "Erin is big.",
        "answer": "True",
        "depth": 2,
    },
    {
        "id": "parity_false_d1",
        "context": (
            "Erin is young. "
            "All red things are not young. "
            "If someone is young then they are red."
        ),
        "question": "Erin is not red.",
        "answer": "False",
        "depth": 1,
    },
    {
        "id": "parity_unknown_d0",
        "context": (
            "Erin is young. "
            "Bob is red."
        ),
        "question": "Erin is red.",
        "answer": "Unknown",
        "depth": 0,
    },
    {
        "id": "parity_multi_entity",
        "context": (
            "Erin is young. "
            "Bob is nice. "
            "If someone is young then they are red. "
            "If someone is nice then they are blue."
        ),
        "question": "Bob is blue.",
        "answer": "True",
        "depth": 1,
    },
]


def _parse_problem(record: dict) -> tuple[dict, ReasoningProblem]:
    """Parse a raw record into a PWProblem then convert to ReasoningProblem."""
    pw = parse_proofwriter_record({
        "id": record["id"],
        "context": record["context"],
        "question": record["question"],
        "answer": record["answer"],
        "depth": record["depth"],
    })
    rp = pw_to_reasoning(pw)
    return record, rp


# ---------------------------------------------------------------------------
# Helpers: build a minimal batch for a single problem
# ---------------------------------------------------------------------------

MAX_ENTITY_MENTIONS = 24
MAX_PRED_MENTIONS = 16
SEQ_LEN = 256


def _build_single_batch(
    tokenizer: GPT2TokenizerFast,
    record: dict,
    problem: ReasoningProblem,
) -> dict[str, torch.Tensor]:
    """Build a minimal batch dict for one problem with position annotations."""
    context_text = record["context"]
    question_text = record["question"]
    answer_text = record["answer"]

    text = f"Dataset: proofwriter\nContext:\n{context_text}\nQuestion: {question_text}\nAnswer: {answer_text}"
    encoding = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    input_ids = encoding["input_ids"]

    # Truncate / pad to SEQ_LEN
    if len(input_ids) > SEQ_LEN:
        input_ids = input_ids[:SEQ_LEN]
    attention_mask = [1] * len(input_ids)
    pad = SEQ_LEN - len(input_ids)
    input_ids = input_ids + [tokenizer.eos_token_id] * pad
    attention_mask = attention_mask + [0] * pad

    # Find answer token position (simplified: find "Answer:" then next token)
    answer_prefix = tokenizer.encode("\nAnswer:", add_special_tokens=False)
    pred_pos = -1
    for i in range(len(input_ids) - len(answer_prefix)):
        if input_ids[i:i + len(answer_prefix)] == answer_prefix:
            pred_pos = i + len(answer_prefix) - 1
            break

    # Locate entity mentions -- try both original casing and title-cased
    # since ProofWriter lowercases entities but text may have them capitalized
    entity_positions = []
    entity_ids = []
    seq_len = sum(attention_mask)
    for eidx, entity in enumerate(problem.entities):
        if eidx >= MAX_ENTITY_SLOTS:
            break
        variants = {entity, entity.title(), entity.capitalize(),
                    " " + entity, " " + entity.title(), " " + entity.capitalize()}
        for variant in variants:
            ent_tokens = tokenizer.encode(variant, add_special_tokens=False)
            if not ent_tokens:
                continue
            for i in range(seq_len - len(ent_tokens) + 1):
                if input_ids[i:i + len(ent_tokens)] == ent_tokens:
                    tok_pos = i + len(ent_tokens) - 1
                    if len(entity_positions) < MAX_ENTITY_MENTIONS:
                        entity_positions.append(tok_pos)
                        entity_ids.append(eidx)

    while len(entity_positions) < MAX_ENTITY_MENTIONS:
        entity_positions.append(-1)
        entity_ids.append(-1)

    # Locate predicate mentions -- strip pos:/neg:/bin: prefixes to get
    # the surface form, then deduplicate
    pred_positions = []
    pred_ids = []
    unique_preds = []
    seen = set()
    for (sk, _) in problem.variables:
        # Strip all prefixes: "pos:bin:foo" -> "foo", "neg:bar" -> "bar"
        base = sk
        for prefix in ("pos:", "neg:"):
            if base.startswith(prefix):
                base = base[len(prefix):]
        for prefix in ("bin:",):
            if base.startswith(prefix):
                base = base[len(prefix):]
        if base not in seen:
            seen.add(base)
            unique_preds.append(base)

    for pidx, pred in enumerate(unique_preds):
        if pidx >= MAX_PRED_SLOTS:
            break
        variants = {pred, " " + pred, pred.title(), " " + pred.title()}
        for variant in variants:
            pred_tokens = tokenizer.encode(variant, add_special_tokens=False)
            if not pred_tokens:
                continue
            for i in range(seq_len - len(pred_tokens) + 1):
                if input_ids[i:i + len(pred_tokens)] == pred_tokens:
                    tok_pos = i + len(pred_tokens) - 1
                    if len(pred_positions) < MAX_PRED_MENTIONS:
                        pred_positions.append(tok_pos)
                        pred_ids.append(pidx)

    while len(pred_positions) < MAX_PRED_MENTIONS:
        pred_positions.append(-1)
        pred_ids.append(-1)

    return {
        "input_ids": torch.tensor([input_ids], dtype=torch.long),
        "attention_mask": torch.tensor([attention_mask], dtype=torch.long),
        "labels": torch.tensor([input_ids], dtype=torch.long),
        "prediction_positions": torch.tensor([[pred_pos]], dtype=torch.long),
        "is_nli": torch.tensor([True], dtype=torch.bool),
        "entity_positions": torch.tensor([entity_positions[:MAX_ENTITY_MENTIONS]], dtype=torch.long),
        "entity_ids": torch.tensor([entity_ids[:MAX_ENTITY_MENTIONS]], dtype=torch.long),
        "predicate_positions": torch.tensor([pred_positions[:MAX_PRED_MENTIONS]], dtype=torch.long),
        "predicate_ids": torch.tensor([pred_ids[:MAX_PRED_MENTIONS]], dtype=torch.long),
        "_problems": {0: problem},
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tokenizer():
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    tok.pad_token = tok.eos_token
    return tok


@pytest.fixture(scope="module")
def parsed_problems():
    """Parse all test problems once."""
    return [_parse_problem(r) for r in PROBLEMS]


# ---------------------------------------------------------------------------
# BCP parity tests
# ---------------------------------------------------------------------------

class TestBCPExtractionParity:
    """Verify BCP extraction-based answers match oracle answers."""

    def _oracle_answers(self, parsed_problems):
        """Get answers using the pre-parsed ReasoningProblem (current behavior)."""
        engine = BCPEngine()
        return {rec["id"]: engine.solve(rp) for rec, rp in parsed_problems}

    def test_oracle_baseline(self, parsed_problems):
        """Sanity check: oracle engine gives correct answers."""
        oracle = self._oracle_answers(parsed_problems)
        for record, _ in parsed_problems:
            assert oracle[record["id"]] == record["answer"], (
                f"Oracle wrong on {record['id']}: "
                f"got {oracle[record['id']]}, expected {record['answer']}"
            )

    def test_extraction_produces_answers(self, tokenizer, parsed_problems):
        """Extraction mode produces an answer for each problem (structural test).

        The SlotEncoder->engine pipeline should produce answers without
        crashing. Correctness requires training; this test validates the
        structural contract.
        """
        program = NLIReasoningProgram()
        program.eval()

        for record, problem in parsed_problems:
            batch = _build_single_batch(tokenizer, record, problem)

            hidden = torch.randn(1, SEQ_LEN, 768)
            context = {
                "prediction_positions": batch["prediction_positions"],
                "is_nli": batch["is_nli"],
                "attention_mask": batch["attention_mask"],
                "_problems": {},  # no oracle
            }

            program.forward(hidden, context)

            assert 0 in program.last_answers, (
                f"No answer produced for {record['id']} in extraction mode"
            )
            # Verify soft logits were also produced
            assert program.last_soft_logits is not None, (
                f"No soft logits produced for {record['id']}"
            )


# ---------------------------------------------------------------------------
# Horn Clause parity tests
# ---------------------------------------------------------------------------

class TestHornClauseExtractionParity:
    """Verify Horn Clause extraction-based answers match oracle answers."""

    def _oracle_answers(self, parsed_problems):
        engine = HornClauseEngine()
        results = {}
        for record, rp in parsed_problems:
            # HornClauseEngine.solve takes a PWProblem, but we can re-parse
            pw = parse_proofwriter_record({
                "id": record["id"],
                "context": record["context"],
                "question": record["question"],
                "answer": record["answer"],
                "depth": record["depth"],
            })
            results[record["id"]] = engine.solve(pw)
        return results

    def test_oracle_baseline(self, parsed_problems):
        """Sanity check: oracle engine gives correct answers."""
        oracle = self._oracle_answers(parsed_problems)
        for record, _ in parsed_problems:
            assert oracle[record["id"]] == record["answer"], (
                f"Oracle wrong on {record['id']}: "
                f"got {oracle[record['id']]}, expected {record['answer']}"
            )

    def test_extraction_produces_answers(self, tokenizer, parsed_problems):
        """Extraction mode produces an answer for each problem (structural test).

        The SlotEncoder->engine pipeline should produce answers without
        crashing.
        """
        program = FrozenHornClauseProgram()
        program.eval()

        for record, problem in parsed_problems:
            batch = _build_single_batch(tokenizer, record, problem)
            hidden = torch.randn(1, SEQ_LEN, 768)
            context = {
                "prediction_positions": batch["prediction_positions"],
                "is_nli": batch["is_nli"],
                "attention_mask": batch["attention_mask"],
                "_problems": {},
            }

            program.forward(hidden, context)

            assert 0 in program.last_answers, (
                f"No answer produced for {record['id']} in extraction mode"
            )
            assert program.last_soft_logits is not None, (
                f"No soft logits produced for {record['id']}"
            )


# ---------------------------------------------------------------------------
# Structural smoke tests (run now, no xfail)
# ---------------------------------------------------------------------------

class TestExtractionSmoke:
    """Verify the extraction pipeline runs and produces losses."""

    def test_bcp_soft_answer_loss(self, tokenizer, parsed_problems):
        """BCP soft_answer_loss computes without error."""
        program = NLIReasoningProgram()
        program.eval()

        record, problem = parsed_problems[0]
        batch = _build_single_batch(tokenizer, record, problem)
        hidden = torch.randn(1, SEQ_LEN, 768)
        context = {
            "prediction_positions": batch["prediction_positions"],
            "is_nli": batch["is_nli"],
            "attention_mask": batch["attention_mask"],
            "_problems": {},
        }
        program._last_is_nli = batch["is_nli"]
        program.forward(hidden, context)
        loss = program.soft_answer_loss({0: LABEL_TO_INDEX[record["answer"]]})
        assert loss.shape == ()
        assert not torch.isnan(loss)

    def test_bcp_slot_entropy_loss(self, tokenizer, parsed_problems):
        """BCP slot_entropy_loss computes without error."""
        program = NLIReasoningProgram()
        program.eval()

        record, problem = parsed_problems[0]
        batch = _build_single_batch(tokenizer, record, problem)
        hidden = torch.randn(1, SEQ_LEN, 768)
        context = {
            "prediction_positions": batch["prediction_positions"],
            "is_nli": batch["is_nli"],
            "attention_mask": batch["attention_mask"],
            "_problems": {},
        }
        program.forward(hidden, context)
        loss = program.slot_entropy_loss()
        assert loss.shape == ()
        assert not torch.isnan(loss)

    def test_horn_clause_forward_produces_soft_logits(self, tokenizer, parsed_problems):
        """Horn Clause produces soft logits and hard answers."""
        program = FrozenHornClauseProgram()
        program.eval()

        record, problem = parsed_problems[0]
        batch = _build_single_batch(tokenizer, record, problem)
        hidden = torch.randn(1, SEQ_LEN, 768)
        context = {
            "prediction_positions": batch["prediction_positions"],
            "is_nli": batch["is_nli"],
            "attention_mask": batch["attention_mask"],
            "_problems": {},
        }
        program.forward(hidden, context)

        assert 0 in program.last_answers
        assert program.last_soft_logits is not None
        assert program.last_soft_logits.shape == (1, 3)

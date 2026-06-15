"""
Curriculum-aware batch generator for generalized logic training.

Mirrors CurriculumPWBatchGenerator but uses per-problem vocabulary via
LogicEngine. Supports mixed ProofWriter + FOLIO real data sources.

Shared utilities (collation, evaluation, oracle target building, loss functions)
are imported from proofwriter_curriculum.py — they are vocabulary-agnostic.
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

from transformers import PreTrainedTokenizerBase

from embedded_programs.compiled_models.reasoning.logic_engine import LogicEngine
from embedded_programs.compiled_models.reasoning.horn_clause_program import (
    LABEL_TO_INDEX as HC_LABEL_TO_INDEX,
)
from embedded_programs.data.proofwriter import PROOFWRITER_ROOT, PWProblem
from embedded_programs.data.logic_parser import parse_logic_record
from embedded_programs.data.nli import build_nli_language_example
from embedded_programs.data.language import LanguageBatchSource
from embedded_programs.data.synthetic_logic import SyntheticLogicSource
from embedded_programs.data.proofwriter_curriculum import (
    JsonlRandomAccess,
    collate_pw_examples,
    encode_pw_natural_language,
    find_positions_in_ids,
    _ANSWER_TEXT,
)

FOLIO_ROOT = Path("/home/data/datasets/nli/phase1_normalized/folio")


class CurriculumLogicBatchGenerator:
    """Generates mixed batches with controllable synthetic/real data fraction.

    Like CurriculumPWBatchGenerator but uses LogicEngine for per-problem vocab
    and supports FOLIO as an additional real data source.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        language_chunks,
        seed: int,
        max_train_records: int | None = None,
        folio_fraction: float = 0.10,
        proofwriter_root: Path | None = None,
        folio_root: Path | None = None,
    ):
        self.tokenizer = tokenizer
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.rng = random.Random(seed)
        self._engine = LogicEngine()

        pw_root = proofwriter_root or PROOFWRITER_ROOT
        folio_root_path = folio_root or FOLIO_ROOT

        # Real data sources
        self.pw_source = JsonlRandomAccess(
            pw_root / "train.jsonl", max_records=max_train_records,
        )
        self.folio_source: JsonlRandomAccess | None = None
        folio_path = folio_root_path / "train.jsonl"
        if folio_path.exists():
            self.folio_source = JsonlRandomAccess(folio_path, max_records=max_train_records)

        # Synthetic data source
        self.synthetic_source = SyntheticLogicSource(seed=seed)

        # Mutable controls
        self.synthetic_fraction: float = 1.0
        self.target_fraction: float = 0.50
        self.folio_fraction: float = folio_fraction

    def set_synthetic_fraction(self, fraction: float) -> None:
        self.synthetic_fraction = max(0.0, min(1.0, fraction))

    def set_max_depth(self, depth: int) -> None:
        self.synthetic_source.set_max_depth(depth)

    def set_target_fraction(self, fraction: float) -> None:
        self.target_fraction = fraction

    def next_batch(self, batch_size: int) -> dict[str, Any]:
        examples: list[dict[str, Any]] = []
        for _ in range(batch_size):
            if self.rng.random() < self.target_fraction:
                sample = self._build_nli_sample()
                if sample is not None:
                    examples.append(sample)
                else:
                    examples.append(build_nli_language_example(self.language_source.next_chunk()))
            else:
                examples.append(build_nli_language_example(self.language_source.next_chunk()))
        return collate_pw_examples(examples)

    def _build_nli_sample(self) -> dict[str, Any] | None:
        """Build a single NLI sample from either synthetic or real data."""
        use_synthetic = self.rng.random() < self.synthetic_fraction

        for _ in range(10):
            try:
                if use_synthetic:
                    record = self.synthetic_source.sample(self.rng)
                    problem = record["_problem"]
                else:
                    # Choose between ProofWriter and FOLIO
                    if (self.folio_source is not None
                            and self.rng.random() < self.folio_fraction):
                        record = self.folio_source.sample(self.rng)
                    else:
                        record = self.pw_source.sample(self.rng)
                    problem = parse_logic_record(record)
                    if problem is None:
                        continue

                sample = encode_pw_natural_language(record, self.tokenizer, self.rng)
                sample["_problem"] = problem

                oracle_label = self._engine.solve(problem)
                sample["_oracle_answer"] = HC_LABEL_TO_INDEX[oracle_label]

                text_answer = _ANSWER_TEXT.get(record.get("answer", ""), record.get("answer", ""))
                if text_answer in HC_LABEL_TO_INDEX:
                    sample["_text_answer"] = HC_LABEL_TO_INDEX[text_answer]

                # Entity positions (per-problem vocab)
                vocab = self._engine.build_vocab(problem)
                sample["_entity_positions"] = self._find_entity_positions(sample, vocab)

                # Oracle targets (per-problem vocab)
                oracle_targets = self._engine.build_oracle_targets(problem)
                for key, val in oracle_targets.items():
                    sample[key] = val

                # Predicate positions (per-problem vocab, padded to MAX_PRED_SLOTS)
                sample["_predicate_positions"] = self._find_predicate_positions(sample, vocab)

                return sample
            except (ValueError, KeyError):
                continue
        return None

    def _find_predicate_positions(self, sample: dict[str, Any], vocab) -> list[int]:
        """Find token positions for per-problem predicates, padded with -1."""
        from embedded_programs.compiled_models.reasoning.soft_bcp_engine import MAX_PRED_SLOTS
        input_ids = sample["input_ids"]
        seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
        positions = [
            find_positions_in_ids(input_ids, seq_len, pred_name, self.tokenizer)
            for pred_name in vocab.predicates
        ]
        # Pad to MAX_PRED_SLOTS
        while len(positions) < MAX_PRED_SLOTS:
            positions.append(-1)
        return positions[:MAX_PRED_SLOTS]

    def _find_entity_positions(self, sample: dict[str, Any], vocab) -> list[int]:
        input_ids = sample["input_ids"]
        seq_len = sum(1 for x in sample["attention_mask"] if x == 1)
        return [
            find_positions_in_ids(input_ids, seq_len, entity, self.tokenizer)
            for entity in vocab.entities
        ]

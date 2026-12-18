"""In-graph SAT condition-span detection reproduces the Python ``condition_spans``.

The deployable parallel SAT graph should take ONLY ``input_ids`` — :class:`SatConditionSpans`
is the compiled component that detects each condition's token span in the forward pass,
replacing the out-of-graph string-matching ``condition_spans``. This pins bit-parity on real
SATBench coordinate-grammar prompts (the deployment encode) plus the empty-input guard.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from embedded_programs.sat.reader.condition_spans import SatConditionSpans
from embedded_programs.sat.reader.extractor import condition_spans

_SATBENCH = Path("data/satbench/normalized.jsonl")
_BASE = "models/qwen35_4b"

pytestmark = pytest.mark.skipif(not _SATBENCH.exists(), reason="SATBench snapshot not present")


@pytest.fixture(scope="module")
def setup():
    from transformers import AutoTokenizer

    from embedded_programs.core.lm_family import ScratchpadGenerationConfig, _apply_chat_template
    from embedded_programs.sat.reader.generation import sat_cot_messages
    from embedded_programs.sat.reader.scratchpad import sat_problem_text

    tok = AutoTokenizer.from_pretrained(_BASE, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    gen = ScratchpadGenerationConfig(model_name_or_path=_BASE, base_model_name_or_path=None,
                                     device="cpu", local_files_only=True, max_new_tokens=8,
                                     do_sample=False, enable_thinking=False)
    detector = SatConditionSpans(tok, m_max=60)

    def build(record):
        conds = [str(c) for c in (record.get("raw") or {}).get("conditions") or []]
        chat = _apply_chat_template(tok, sat_cot_messages(sat_problem_text(record), grammar="coord"), gen)
        enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
        return conds, enc["input_ids"], condition_spans(chat, conds, enc["offset_mapping"])

    return tok, detector, build


def _detect(detector, ids):
    starts, ends = detector(torch.tensor([ids], dtype=torch.long))
    s, e = starts[0].tolist(), ends[0].tolist()
    return [(s[i], e[i]) for i in range(len(s)) if s[i] >= 0]


def test_real_satbench_rows_parity(setup):
    tok, detector, build = setup
    rows = [json.loads(l) for l in _SATBENCH.open()]
    import random
    random.Random(0).shuffle(rows)
    checked = hits = 0
    for r in rows:
        conds = [str(c) for c in (r.get("raw") or {}).get("conditions") or []]
        if not (3 <= len(conds) <= 55):
            continue
        _c, ids, gold = build(r)
        if len(ids) > 3000 or any(s < 0 or e < 0 for s, e in gold):
            continue
        hits += int(_detect(detector, ids) == gold)
        checked += 1
        if checked >= 120:
            break
    assert checked >= 60, f"only {checked} eligible rows"
    assert hits == checked, f"in-graph spans != condition_spans on {checked - hits}/{checked} rows"


def test_no_conditions_returns_empty(setup):
    tok, detector, _build = setup
    ids = tok.encode("Hello, this prompt has no numbered conditions at all.", add_special_tokens=False)
    assert _detect(detector, ids) == []

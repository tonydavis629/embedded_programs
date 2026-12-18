"""Reference programs (the operation order) for the GSM8K validation and test questions (CPU only).

Same builder and checks as the training pool (scripts/data/gsm8k/arguments.py):
calculator steps from the GSM8K solution text, compiled by argument_target on the extractor's
numbers, kept only when Qwen and Gemma extract the same numbers and the compiled program
returns the reference answer. Validation questions come from the GSM8K training file.
"""
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from collections import Counter
from fractions import Fraction
import torch
from transformers import AutoTokenizer
from scripts.data.gsm8k.arguments import check_reference_programs
from embedded_programs.gsm8k.arguments import argument_target
from embedded_programs.evaluation.paper_study.data import read_jsonl, write_jsonl
from embedded_programs.gsm8k.program.number_extractor import ArithNumberExtractor, tokenize_prompt
from embedded_programs.gsm8k.data.answer_only import pad_ids
from embedded_programs.core.lm_family import MODEL_PATHS

torch.set_num_threads(4)
manifest = json.loads(Path("data/gsm8k/common_pool/manifest.json").read_text())
solutions = {r["question"]: r["answer"] for name in ("gsm8k_train.json", "gsm8k_test.json")
             for r in json.loads((Path("data") / name).read_text())}
out, counts = [], {}
for split in ("validation", "test"):
    rows = read_jsonl(manifest["splits"][split]["inputs"]["path"])
    answers = {r["id"]: r["answer"] for r in read_jsonl(manifest["splits"][split]["answers"]["path"])}
    leaves = {}
    for family in ("qwen", "gemma"):
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATHS[family], local_files_only=True)
        extractor = ArithNumberExtractor(tokenizer, max_operands=16, n_slots=29)
        leaves[family] = []
        for offset in range(0, len(rows), 128):
            ids, _ = pad_ids([tokenize_prompt(tokenizer, r["input"]["question"]) for r in rows[offset:offset + 128]],
                             tokenizer.pad_token_id)
            _, m, e, n = extractor(ids)
            leaves[family] += [[Fraction(int(m[i, j])) * Fraction(10) ** int(e[i, j]) for j in range(int(n[i]))]
                               for i in range(len(ids))]
    prepared = []
    for i, row in enumerate(rows):
        steps = re.findall(r"<<([^>]*)>>", solutions[row["input"]["question"]])
        result = ({"reason": "backbone_operand_disagreement"} if leaves["qwen"][i] != leaves["gemma"][i]
                  else argument_target(leaves["qwen"][i], steps, answers[row["id"]], max_ops=10))
        prepared.append({"id": row["id"], "split": split, **result})
    check_reference_programs(prepared, leaves["qwen"], answers, 10)
    counts[split] = dict(Counter(r["reason"] or "available" for r in prepared))
    out += [r for r in prepared if r["reason"] is None]
write_jsonl(Path("records/gsm8k/oracle_programs/eval_oracle_programs.jsonl"), out)
print(json.dumps(counts, indent=1))

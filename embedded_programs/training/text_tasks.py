"""Task interfaces for the model writing a tool call or a chain-of-thought answer.

These are external-runtime comparison baselines. The learned symbolic readers
continue to execute their compiled programs inside their neural forward pass.
"""
from __future__ import annotations

import ast
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import random
import re

import torch
import yaml

from embedded_programs.evaluation.answers import (
    ARITH_POT_INSTRUCTION, SAT_POT_INSTRUCTION, _extract_bracketed, arith_correct, execute_arith,
    execute_sat, parse_numeric_answer, parse_sat_answer,
)
from embedded_programs.evaluation.pools import resolve_pool
from embedded_programs.clutrr.algebra import EDGE_RELATIONS, TARGET_RELATIONS, KinshipAlgebra
from embedded_programs.clutrr.data import load_task
from embedded_programs.clutrr.program import KinshipExecutor
from embedded_programs.core.lm_family import MODEL_PATHS
from embedded_programs.sat.reader.scratchpad import sat_problem_text
from embedded_programs.training.text_pools import sat_pool_overlap
from embedded_programs.training.rlcr import CONFIDENCE_INSTRUCTION

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("data")
SAT_DATA_CONFIG = ROOT / "configs/sat/data/splits.json"


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def final_answer_text(text):
    """Only a declared final answer is an answer; the confidence line is never one."""
    matches = re.findall(r"^\s*(?:Answer:|####)\s*([^\n]+)", text, flags=re.M | re.I)
    return matches[-1].strip() if matches else ""


def parse_edge_call(text):
    """Accept an explicit edge assignment or an unambiguous JSON argument list.

    Code fences and the optional variable name carry no reasoning content. Preserve
    every model-written name, direction and relation; validation never repairs them.
    """
    block = _extract_bracketed(text, "edges")
    if block is None:
        block = text.strip()
        fence = re.fullmatch(r"```(?:json|python)?\s*\n(.*?)\n?```", block, flags=re.S)
        if fence:
            block = fence.group(1).strip()
    try:
        edges = ast.literal_eval(block)
        if isinstance(edges, dict):
            edges = edges["edges"]
        if not isinstance(edges, list) or not edges:
            return None
        edges = [[e["head"], e["tail"], e["relation"]] if isinstance(e, dict) else e for e in edges]
        if any(not isinstance(e, (list, tuple)) or len(e) != 3 or not all(isinstance(x, str) for x in e)
               for e in edges):
            return None
        return edges
    except (ValueError, SyntaxError, TypeError, KeyError):
        return None


class TextTask:
    """Input formatting, prediction and scoring have separate entry points."""
    name = ""

    def __init__(self, config=None):
        self.config = config or {}

    def gold(self, row):
        return row["answer_value"]

    def correct(self, pred, row):
        return pred is not None and arith_correct(pred, self.gold(row))

    def row_id(self, row):
        return str(row.get("id") or row.get("record_id") or hashlib.sha256(
            self.body(row).encode()).hexdigest()[:24])

    def public_row(self, row):
        """Only CLUTRR's public chain is needed by an executor after generation."""
        return {}

    def metadata(self, row):
        return {}

    def instruction(self, mode):
        instruction = (ARITH_POT_INSTRUCTION if mode == "tool" else
                       "Solve the problem step by step. Finish with `Answer: <number>`.")
        return instruction + "\n" + CONFIDENCE_INSTRUCTION

    def predict(self, mode, text, row):
        return execute_arith(text) if mode == "tool" else parse_numeric_answer(final_answer_text(text))

    def body(self, row):
        return row["question"]

    def _holdout(self, rows, split):
        order = list(range(len(rows)))
        random.Random(self.config.get("split_seed", 0)).shuffle(order)
        count = self.config.get("validation_size", 256)
        indices = order[:count] if split == "validation" else order[count:]
        return [rows[i] for i in indices]


class ClutrrTask(TextTask):
    name = "clutrr"
    vocabulary = TARGET_RELATIONS          # closed answer set for the text fine-tune baseline

    @lru_cache(maxsize=None)
    def load(self, split):
        return load_task("gen_train234_test2to10")[split]

    @lru_cache(maxsize=1)
    def executor(self):
        return KinshipExecutor(KinshipAlgebra()).eval()

    def instruction(self, mode):
        if mode == "sft":                   # answer string only; confidence is the closed-vocabulary law
            return "Answer with one word, the relation, using one of " + ", ".join(TARGET_RELATIONS) + "."
        if mode == "tool":
            instruction = (
                'Write `edges = [["head", "tail", "relation"], ...]` for the supplied chain, '
                "in order. Each relation states what the tail is to the head. Use only "
                + ", ".join(EDGE_RELATIONS) + ". The tool composes these relations to answer the query.")
        else:
            instruction = ("Solve the relationship question step by step. Finish with "
                           "`Answer: <relation>`, using one of " + ", ".join(TARGET_RELATIONS) + ".")
        return instruction + "\n" + CONFIDENCE_INSTRUCTION

    def body(self, row):
        names = [row.edge_pairs[0][0]] + [b for _, b in row.edge_pairs]
        head, tail = row.query
        return (row.story + "\n\nThe people linking " + head + " to " + tail + ", in order: "
                + ", ".join(names) + f".\nQuestion: {tail} is {head}'s what?")

    def public_row(self, row):
        return {"query": row.query, "edge_pairs": row.edge_pairs}

    def row_id(self, row):
        return row.id

    def metadata(self, row):
        return {"length": row.length}

    def gold(self, row):
        return row.target

    def correct(self, pred, row):
        return pred is not None and pred == row.target

    def predict(self, mode, text, row):
        if mode == "cot":
            value = final_answer_text(text).lower().strip(" *.'\"")
            return value if value in TARGET_RELATIONS else None
        context = row if isinstance(row, dict) else self.public_row(row)
        relation_block = _extract_bracketed(text, "relations")
        if relation_block is not None:
            try:
                return self.compose_relations(ast.literal_eval(relation_block), context)
            except (ValueError, SyntaxError, TypeError):
                return None
        return self.compose(parse_edge_call(text), context)

    def compose_relations(self, relations, context):
        """One relation per supplied edge, in order; any other list is an invalid call."""
        if not isinstance(relations, list) or len(relations) != len(context["edge_pairs"]):
            return None
        return self.compose([[*pair, relation] for pair, relation in zip(context["edge_pairs"], relations)], context)

    def compose(self, edges, context):
        if edges is None:
            return None
        try:
            pairs = tuple((edge[0], edge[1]) for edge in edges if len(edge) == 3)
            if not edges or len(pairs) != len(edges) or pairs != tuple(context["edge_pairs"]):
                return None
            if any(b != c for (_, b), (c, _) in zip(pairs, pairs[1:])):
                return None
            if (pairs[0][0], pairs[-1][1]) != tuple(context["query"]):
                return None
            executor = self.executor()
            labels = torch.tensor([[executor.algebra.edge_index[edge[2]] for edge in edges]])
        except (ValueError, SyntaxError, TypeError, KeyError, IndexError):
            return None
        result = executor.hard_argmax(labels).item()
        # All-invalid compositions must not get the algebra's first label via argmax(0).
        if executor.last_invalid_mass >= 1:
            return None
        return executor.algebra.relations[result]


class Gsm8kTask(TextTask):
    name = "gsm8k"

    @lru_cache(maxsize=None)
    def load(self, split):
        if split in ("train", "validation"):
            return self._holdout(read_jsonl(DATA / "gsm8k_train_answer_only.jsonl"), split)
        path = DATA / ("gsm8k_test_answer_only.jsonl" if split == "test" else f"{split}.jsonl")
        return read_jsonl(path)

    def eval_splits(self):
        return ["test"] + [p.stem for p in sorted(DATA.glob("gsm8k_test_decon_*.jsonl"))]


class SatTask(TextTask):
    name = "satbench"

    @lru_cache(maxsize=None)
    def load(self, split):
        evaluation = read_jsonl(resolve_pool("sat", "satbench"))
        if split == "test":
            return evaluation
        cfg = json.loads(Path(self.config.get("sat_data_config", SAT_DATA_CONFIG)).read_text())
        train = read_jsonl(cfg["train_output_path"])
        dev = read_jsonl(cfg["dev_output_path"])
        overlap = sat_pool_overlap(train, evaluation)
        if overlap["shared_ids"] or overlap["shared_condition_sets"]:
            raise ValueError(f"SAT training overlaps evaluation: {overlap}")
        overlap = sat_pool_overlap(train, dev)
        if overlap["shared_ids"] or overlap["shared_condition_sets"]:
            raise ValueError(f"SAT training overlaps development: {overlap}")
        return train if split == "train" else dev

    def body(self, row):
        raw = {key: row["raw"].get(key) for key in ("scenario", "conditions", "question", "variable_mapping")}
        return sat_problem_text({"raw": raw})

    def instruction(self, mode):
        instruction = (SAT_POT_INSTRUCTION + " Write only the program and the confidence line. "
                       "Omit explanations; the tool will compute the verdict." if mode == "tool" else
                       "Decide whether all the conditions can hold together. Think step by step, "
                       "then finish with `Answer: satisfiable` or `Answer: unsatisfiable`.")
        return instruction + "\n" + CONFIDENCE_INSTRUCTION

    def predict(self, mode, text, row):
        return execute_sat(text) if mode == "tool" else parse_sat_answer(final_answer_text(text))

    def gold(self, row):
        return row["satisfiable"]

    def correct(self, pred, row):
        return pred is not None and pred == self.gold(row)

    def metadata(self, row):
        return {"condition_count": len(row["raw"]["conditions"])}


def get_task(name, config=None):
    return {"clutrr": ClutrrTask, "gsm8k": Gsm8kTask, "satbench": SatTask}[name](config)

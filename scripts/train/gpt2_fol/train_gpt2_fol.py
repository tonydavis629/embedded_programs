"""
3-phase training script for the first-order logic (FOL) hybrid model.

Phase 1 trains a baseline GPT-2 on WikiText language modeling mixed with
synthetic FOL reasoning problems drawn from a fixed 5-entity vocabulary.
Phase 2 fine-tunes the hybrid GPT-2 + UniversalFOLTransformer model with
oracle answer supervision and slot attention losses.
Phase 3 continues hybrid training with self-supervised (text-answer) loss
and anneals beta from 30 to 50.
"""
import argparse
import json
import math
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from embedded_programs.config_loader import load_config
from embedded_programs.runtime import setup_environment, load_tokenizer, set_global_seed
from embedded_programs.data.language import load_or_prepare_language_chunks, LanguageBatchSource
from embedded_programs.compiled_models.reasoning.fol import (
    UniversalFOLTransformer,
    ENTITIES,
    ENT_IDX,
    N_ENTITIES,
    UNARY_PREDICATES,
    PRED_IDX,
    encode_kb,
    extract_facts,
    symbolic_forward_chain,
)
from embedded_programs.compiled_models.reasoning.fol_program import FrozenFOLProgram, GPT2BlockWithFOL
from embedded_programs.models.baseline import BaselineGPT2LM
from embedded_programs.models.reasoning.fol_model import FOLHybridGPT2
from embedded_programs.storage import setup_log_tee, timestamped_results_dir
from embedded_programs.training import append_jsonl, PatienceTracker
from embedded_programs.visualization import plot_training_summary

SEQ_LEN = 256
GPT2_DIM = 768
DTYPE = torch.bfloat16
LAYER_INDEX = 6
EVAL_BATCH_SIZE = 64

N_UNARY = len(UNARY_PREDICATES)
BASE_PREDICATES = ["Engineer", "Manager", "Researcher", "Director"]
DERIVED_PREDICATES = ["Certified", "Employee", "Insured", "Analyst", "Expert", "Candidate", "KnowsExpert"]

MAX_FACTS = 6
MAX_RELATIONS = 3
MAX_ENTITY_MENTIONS = MAX_FACTS + 2 * MAX_RELATIONS + 1
MAX_PRED_MENTIONS = MAX_FACTS + 1

RESULTS_DIR: Path  # set in main()
PLOT_EVERY: int = 100  # set in main()
MODELS_DIR = Path("/home/data/models/embedded_programs/fol")

ENTITY_NAMES = {0: "Alice", 1: "Bob", 2: "Carlos", 3: "Diana", 4: "Ethan"}
ENTITY_NAME_TO_ID = {v: k for k, v in ENTITY_NAMES.items()}

PREDICATE_PHRASES = {
    "Engineer": "an engineer",
    "Manager": "a manager",
    "Researcher": "a researcher",
    "Director": "a director",
    "Certified": "certified",
    "Employee": "an employee",
    "Insured": "insured",
    "Analyst": "an analyst",
    "Expert": "an expert",
    "Candidate": "a candidate",
    "KnowsExpert": "connected to an expert",
}

QUERY_TEMPLATES = (
    ("Is ", " ", "? Answer: ", "."),
    ("Can we say ", " is ", "? ", "."),
    ("Would ", " be considered ", "? ", "."),
    ("Based on the above, is ", " ", "? ", "."),
    ("Does it follow that ", " is ", "? ", "."),
    ("Given this information, is ", " ", "? ", "."),
    ("Considering these roles, would ", " qualify as ", "? ", "."),
    ("From what we know, can ", " be classified as ", "? ", "."),
    ("Putting this together, is ", " ", "? Answer: ", "."),
    ("So is ", " ", "? ", "."),
    ("Therefore, is ", " ", "? Answer: ", "."),
    ("Taking everything into account, is ", " ", "? ", "."),
)

UNARY_FACT_FORMS = (
    ("", " is ", " and "),
    ("", " works as ", " and "),
    ("At the company, ", " is ", " and "),
    ("", " holds the role of ", " and also "),
    ("Currently, ", " is ", " and "),
    ("On the team, ", " serves as ", " and "),
    ("In the org, ", " is ", " and "),
    ("", " has been working as ", " and "),
)

BINARY_FACT_FORMS = (
    " mentors ",
    " is a mentor to ",
    " has been mentoring ",
    " serves as mentor for ",
    " is responsible for mentoring ",
)


def _get_derived_facts(unary_facts: dict[str, list[str]], binary_facts: list[tuple[str, str]]):
    sym_unary, sym_binary, _ = symbolic_forward_chain(unary_facts, binary_facts)
    return sym_unary, sym_binary


class FOLDataEncoder:
    def __init__(self, tokenizer: GPT2TokenizerFast):
        self.tokenizer = tokenizer
        self._yes_token = tokenizer.encode(" Yes", add_special_tokens=False)[0]
        self._no_token = tokenizer.encode(" No", add_special_tokens=False)[0]
        self._entity_token_spans: dict[str, list[int]] = {}
        self._pred_token_spans: dict[str, list[int]] = {}
        for name in ENTITY_NAMES.values():
            toks = tokenizer.encode(name, add_special_tokens=False)
            self._entity_token_spans[name] = toks
        for pred, phrase in PREDICATE_PHRASES.items():
            toks = tokenizer.encode(phrase, add_special_tokens=False)
            self._pred_token_spans[pred] = toks

    def _tokenize_with_tracking(self, text: str, entity_char_spans: list[tuple[int, int, int]], pred_char_spans: list[tuple[int, int, int]]):
        encoding = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        token_ids = encoding["input_ids"]
        offsets = encoding["offset_mapping"]

        def char_to_token(char_end: int) -> int:
            for ti, (s, e) in enumerate(offsets):
                if s <= char_end - 1 < e:
                    return ti
            return len(token_ids) - 1

        entity_positions = []
        for cs, ce, eid in entity_char_spans:
            entity_positions.append((char_to_token(ce), eid))

        pred_positions = []
        for cs, ce, pid in pred_char_spans:
            pred_positions.append((char_to_token(ce), pid))

        return token_ids, entity_positions, pred_positions

    def build_sample(self, rng: random.Random, difficulty: str = "mixed") -> dict[str, Any]:
        if difficulty == "easy":
            return self._build_simple(rng, max_chain=1)
        elif difficulty == "medium":
            return self._build_simple(rng, max_chain=3)
        elif difficulty == "hard":
            return self._build_with_relations(rng)
        else:
            choice = rng.random()
            if choice < 0.3:
                return self._build_simple(rng, max_chain=1)
            elif choice < 0.6:
                return self._build_simple(rng, max_chain=3)
            else:
                return self._build_with_relations(rng)

    def _build_simple(self, rng: random.Random, max_chain: int) -> dict[str, Any]:
        entity_ids = rng.sample(range(N_ENTITIES), k=rng.randint(1, 3))
        unary_facts: dict[str, list[str]] = {}
        for eid in entity_ids:
            name = ENTITY_NAMES[eid]
            n_preds = rng.randint(1, 2)
            preds = rng.sample(BASE_PREDICATES, k=min(n_preds, len(BASE_PREDICATES)))
            unary_facts[name] = preds

        derived_unary, _ = _get_derived_facts(unary_facts, [])

        query_entity_id = rng.choice(entity_ids)
        query_entity = ENTITY_NAMES[query_entity_id]
        query_pred = self._pick_query_pred(rng, derived_unary, query_entity, max_chain)
        answer = query_pred in derived_unary.get(query_entity, set())

        text, entity_char_spans, pred_char_spans, answer_char_pos = self._format_text(
            unary_facts, [], query_entity, query_pred, answer, rng
        )

        return self._finalize(text, entity_char_spans, pred_char_spans, answer_char_pos, answer, unary_facts, [], query_entity_id, PRED_IDX[query_pred])

    def _build_with_relations(self, rng: random.Random) -> dict[str, Any]:
        n_entities = rng.randint(2, 4)
        entity_ids = rng.sample(range(N_ENTITIES), k=n_entities)
        unary_facts: dict[str, list[str]] = {}
        for eid in entity_ids:
            name = ENTITY_NAMES[eid]
            n_preds = rng.randint(1, 2)
            preds = rng.sample(BASE_PREDICATES, k=min(n_preds, len(BASE_PREDICATES)))
            unary_facts[name] = preds

        binary_facts: list[tuple[str, str]] = []
        n_relations = rng.randint(1, min(2, n_entities - 1))
        available_pairs = [(ENTITY_NAMES[i], ENTITY_NAMES[j]) for i in entity_ids for j in entity_ids if i != j]
        if available_pairs:
            for pair in rng.sample(available_pairs, k=min(n_relations, len(available_pairs))):
                binary_facts.append(pair)

        derived_unary, derived_binary = _get_derived_facts(unary_facts, binary_facts)

        query_entity_id = rng.choice(entity_ids)
        query_entity = ENTITY_NAMES[query_entity_id]
        query_pred = self._pick_query_pred(rng, derived_unary, query_entity, max_chain=10)
        answer = query_pred in derived_unary.get(query_entity, set())

        text, entity_char_spans, pred_char_spans, answer_char_pos = self._format_text(
            unary_facts, binary_facts, query_entity, query_pred, answer, rng
        )

        return self._finalize(text, entity_char_spans, pred_char_spans, answer_char_pos, answer, unary_facts, binary_facts, query_entity_id, PRED_IDX[query_pred])

    def _pick_query_pred(self, rng: random.Random, derived: dict[str, set], entity: str, max_chain: int) -> str:
        entity_preds = derived.get(entity, set())
        positive_options = [p for p in UNARY_PREDICATES if p in entity_preds and p not in BASE_PREDICATES]
        negative_options = [p for p in UNARY_PREDICATES if p not in entity_preds]

        if max_chain <= 1:
            one_step = {"European", "Thinker"} & entity_preds
            if one_step and rng.random() < 0.7:
                positive_options = list(one_step)

        if rng.random() < 0.5 and positive_options:
            return rng.choice(positive_options)
        elif negative_options:
            return rng.choice(negative_options)
        elif positive_options:
            return rng.choice(positive_options)
        return rng.choice(UNARY_PREDICATES)

    def _format_text(
        self,
        unary_facts: dict[str, list[str]],
        binary_facts: list[tuple[str, str]],
        query_entity: str,
        query_pred: str,
        answer: bool,
        rng: random.Random,
    ) -> tuple[str, list[tuple[int, int, int]], list[tuple[int, int, int]], int]:
        text = ""
        entity_char_spans: list[tuple[int, int, int]] = []
        pred_char_spans: list[tuple[int, int, int]] = []

        for entity_name, preds in unary_facts.items():
            eid = ENTITY_NAME_TO_ID[entity_name]
            prefix, verb, conjunction = rng.choice(UNARY_FACT_FORMS)
            if text:
                text += " "
            text += prefix
            start = len(text)
            text += entity_name
            entity_char_spans.append((start, len(text), eid))
            text += verb
            for pi, pred in enumerate(preds):
                if pi > 0:
                    text += conjunction
                ps = len(text)
                phrase = PREDICATE_PHRASES[pred]
                text += phrase
                pred_char_spans.append((ps, len(text), PRED_IDX[pred]))
            text += "."

        for src, tgt in binary_facts:
            src_id = ENTITY_NAME_TO_ID[src]
            tgt_id = ENTITY_NAME_TO_ID[tgt]
            rel_form = rng.choice(BINARY_FACT_FORMS)
            if text:
                text += " "
            start = len(text)
            text += src
            entity_char_spans.append((start, len(text), src_id))
            text += rel_form
            start2 = len(text)
            text += tgt
            entity_char_spans.append((start2, len(text), tgt_id))
            text += "."

        qtpl = rng.choice(QUERY_TEMPLATES)
        text += " " + qtpl[0]
        qs = len(text)
        text += query_entity
        entity_char_spans.append((qs, len(text), ENTITY_NAME_TO_ID[query_entity]))
        text += qtpl[1]
        qps = len(text)
        text += PREDICATE_PHRASES[query_pred]
        pred_char_spans.append((qps, len(text), PRED_IDX[query_pred]))
        text += qtpl[2]
        answer_char_pos = len(text)
        answer_text = "Yes" if answer else "No"
        text += answer_text
        text += qtpl[3]

        return text, entity_char_spans, pred_char_spans, answer_char_pos

    def _entity_first_positions(self, entity_positions: list[tuple[int, int]]) -> list[int]:
        """Get first token position for each entity slot (by entity ID)."""
        first_pos = [-1] * N_ENTITIES
        for tok_pos, eid in entity_positions:
            if 0 <= eid < N_ENTITIES and first_pos[eid] < 0:
                first_pos[eid] = tok_pos
        return first_pos

    def _finalize(
        self,
        text: str,
        entity_char_spans: list[tuple[int, int, int]],
        pred_char_spans: list[tuple[int, int, int]],
        answer_char_pos: int,
        answer: bool,
        unary_facts: dict[str, list[str]],
        binary_facts: list[tuple[str, str]],
        query_entity_id: int,
        query_pred_id: int,
    ) -> dict[str, Any]:
        token_ids, entity_positions, pred_positions = self._tokenize_with_tracking(text, entity_char_spans, pred_char_spans)
        token_ids.append(self.tokenizer.eos_token_id)

        encoding = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoding["offset_mapping"]
        answer_token_pos = len(token_ids) - 2
        for ti, (s, e) in enumerate(offsets):
            if s <= answer_char_pos < e:
                answer_token_pos = ti
                break
        prediction_position = answer_token_pos - 1

        attention_mask = [1] * len(token_ids)
        labels = list(token_ids)
        program_mask = [0] * len(token_ids)
        if 0 <= prediction_position < len(program_mask):
            program_mask[prediction_position] = 1

        assert len(token_ids) <= SEQ_LEN, f"FOL sample length {len(token_ids)} > {SEQ_LEN}"

        pad = SEQ_LEN - len(token_ids)
        input_ids = token_ids + [self.tokenizer.pad_token_id] * pad
        attention_mask = attention_mask + [0] * pad
        labels = labels + [-100] * pad
        program_mask = program_mask + [0] * pad

        ent_pos_list = [(tp, eid) for tp, eid in entity_positions]
        pred_pos_list = [(tp, pid) for tp, pid in pred_positions]

        ent_positions_padded = [tp for tp, _ in ent_pos_list] + [-1] * (MAX_ENTITY_MENTIONS - len(ent_pos_list))
        ent_ids_padded = [eid for _, eid in ent_pos_list] + [-1] * (MAX_ENTITY_MENTIONS - len(ent_pos_list))
        pred_positions_padded = [tp for tp, _ in pred_pos_list] + [-1] * (MAX_PRED_MENTIONS - len(pred_pos_list))
        pred_ids_padded = [pid for _, pid in pred_pos_list] + [-1] * (MAX_PRED_MENTIONS - len(pred_pos_list))

        ent_positions_padded = ent_positions_padded[:MAX_ENTITY_MENTIONS]
        ent_ids_padded = ent_ids_padded[:MAX_ENTITY_MENTIONS]
        pred_positions_padded = pred_positions_padded[:MAX_PRED_MENTIONS]
        pred_ids_padded = pred_ids_padded[:MAX_PRED_MENTIONS]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "program_mask": program_mask,
            "entity_positions": ent_positions_padded,
            "entity_ids": ent_ids_padded,
            "predicate_positions": pred_positions_padded,
            "predicate_ids": pred_ids_padded,
            "prediction_position": prediction_position,
            "answer": int(answer),
            "answer_token": self._yes_token if answer else self._no_token,
            "query_entity_id": query_entity_id,
            "query_pred_id": query_pred_id,
            "is_fol": 1,
            "unary_facts": {k: list(v) for k, v in unary_facts.items()},
            "binary_facts": binary_facts,
            "_oracle_answer": int(answer),
            "_text_answer": int(answer),
            "_entity_positions_for_slots": self._entity_first_positions(ent_pos_list),
        }


def build_fol_language_example(chunk: torch.Tensor) -> dict[str, Any]:
    return {
        "input_ids": chunk.tolist(),
        "attention_mask": [1] * SEQ_LEN,
        "labels": chunk.clone().tolist(),
        "program_mask": [0] * SEQ_LEN,
        "entity_positions": [-1] * MAX_ENTITY_MENTIONS,
        "entity_ids": [-1] * MAX_ENTITY_MENTIONS,
        "predicate_positions": [-1] * MAX_PRED_MENTIONS,
        "predicate_ids": [-1] * MAX_PRED_MENTIONS,
        "prediction_position": -1,
        "answer": -1,
        "answer_token": -1,
        "query_entity_id": -1,
        "query_pred_id": -1,
        "is_fol": 0,
        "unary_facts": {},
        "binary_facts": [],
        "_oracle_answer": None,
        "_text_answer": None,
        "_entity_positions_for_slots": None,
    }


def collate_fol_examples(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    batch: dict[str, Any] = {}
    for key in ("input_ids", "attention_mask", "labels", "program_mask"):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)
    for key in ("entity_positions", "entity_ids", "predicate_positions", "predicate_ids"):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)
    batch["prediction_position"] = torch.tensor([e["prediction_position"] for e in examples], dtype=torch.long)
    batch["answer"] = torch.tensor([e["answer"] for e in examples], dtype=torch.long)
    batch["answer_token"] = torch.tensor([e["answer_token"] for e in examples], dtype=torch.long)
    batch["query_entity_id"] = torch.tensor([e["query_entity_id"] for e in examples], dtype=torch.long)
    batch["query_pred_id"] = torch.tensor([e["query_pred_id"] for e in examples], dtype=torch.long)
    batch["is_fol"] = torch.tensor([e["is_fol"] for e in examples], dtype=torch.bool)

    unary_map = {}
    binary_map = {}
    for i, e in enumerate(examples):
        if e["is_fol"]:
            unary_map[i] = e["unary_facts"]
            binary_map[i] = e["binary_facts"]
    batch["_unary_facts"] = unary_map
    batch["_binary_facts"] = binary_map

    oracle_answers = {}
    text_answers = {}
    entity_positions_for_slots = {}
    for i, e in enumerate(examples):
        if e.get("_oracle_answer") is not None:
            oracle_answers[i] = e["_oracle_answer"]
        if e.get("_text_answer") is not None:
            text_answers[i] = e["_text_answer"]
        if e.get("_entity_positions_for_slots") is not None:
            entity_positions_for_slots[i] = e["_entity_positions_for_slots"]
    batch["_oracle_answers"] = oracle_answers
    batch["_text_answers"] = text_answers
    batch["_entity_positions_for_slots"] = entity_positions_for_slots

    return batch


def move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


class FOLMixedBatchGenerator:
    def __init__(self, tokenizer: GPT2TokenizerFast, language_chunks: torch.Tensor, target_fraction: float, seed: int):
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.rng = random.Random(seed)
        self.encoder = FOLDataEncoder(tokenizer)
        self.prob = target_fraction

    def next_batch(self, batch_size: int) -> dict[str, Any]:
        examples = []
        for _ in range(batch_size):
            if self.rng.random() < self.prob:
                examples.append(self.encoder.build_sample(self.rng))
            else:
                examples.append(build_fol_language_example(self.language_source.next_chunk()))
        return collate_fol_examples(examples)


def fol_focus_loss(logits: torch.Tensor, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float().contiguous()
    shift_labels = batch["labels"][:, 1:].contiguous()
    target_mask = batch["program_mask"][:, :-1].bool() & (shift_labels != -100)
    if not target_mask.any():
        return torch.tensor(0.0, device=logits.device)
    token_losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    ).view_as(shift_labels)
    return token_losses[target_mask].mean()


def build_fol_language_only_batch(input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor) -> dict[str, Any]:
    bs = input_ids.shape[0]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": torch.zeros_like(input_ids),
        "entity_positions": torch.full((bs, MAX_ENTITY_MENTIONS), -1, dtype=torch.long),
        "entity_ids": torch.full((bs, MAX_ENTITY_MENTIONS), -1, dtype=torch.long),
        "predicate_positions": torch.full((bs, MAX_PRED_MENTIONS), -1, dtype=torch.long),
        "predicate_ids": torch.full((bs, MAX_PRED_MENTIONS), -1, dtype=torch.long),
        "prediction_position": torch.full((bs,), -1, dtype=torch.long),
        "answer": torch.full((bs,), -1, dtype=torch.long),
        "answer_token": torch.full((bs,), -1, dtype=torch.long),
        "query_entity_id": torch.full((bs,), -1, dtype=torch.long),
        "query_pred_id": torch.full((bs,), -1, dtype=torch.long),
        "is_fol": torch.zeros(bs, dtype=torch.bool),
        "_unary_facts": {},
        "_binary_facts": {},
    }


@torch.no_grad()
def evaluate_perplexity(model: nn.Module, chunks: torch.Tensor, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(chunks), EVAL_BATCH_SIZE):
        bc = chunks[start:start + EVAL_BATCH_SIZE]
        batch = build_fol_language_only_batch(bc, torch.ones_like(bc), bc.clone())
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
        valid = int((batch["labels"] != -100).sum().item())
        total_loss += float(outputs.loss.item()) * valid
        total_tokens += valid
    return math.exp(total_loss / max(total_tokens, 1))


@torch.no_grad()
def evaluate_fol(
    model: nn.Module,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    num_examples: int,
    seed: int,
    difficulty: str = "mixed",
) -> dict[str, Any]:
    model.eval()
    if isinstance(model, FOLHybridGPT2) and model._yes_token is None:
        yes_tok = tokenizer.encode(" Yes", add_special_tokens=False)[0]
        no_tok = tokenizer.encode(" No", add_special_tokens=False)[0]
        model.set_answer_tokens(yes_tok, no_tok)

    encoder = FOLDataEncoder(tokenizer)
    yes_tok = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    no_tok = tokenizer.encode(" No", add_special_tokens=False)[0]
    rng = random.Random(seed)
    correct = 0
    positive_correct = 0
    positive_total = 0
    negative_correct = 0
    negative_total = 0

    for _ in range(num_examples):
        sample = encoder.build_sample(rng, difficulty=difficulty)
        pred_pos = sample["prediction_position"]
        true_answer = sample["answer"]
        true_token = sample["answer_token"]

        input_ids_up_to = sample["input_ids"][:pred_pos + 1]
        input_tensor = torch.tensor([input_ids_up_to + [tokenizer.pad_token_id] * (SEQ_LEN - len(input_ids_up_to))], dtype=torch.long)
        attn_tensor = torch.tensor([[1] * len(input_ids_up_to) + [0] * (SEQ_LEN - len(input_ids_up_to))], dtype=torch.long)
        label_tensor = torch.full_like(input_tensor, -100)

        batch_dict: dict[str, Any] = {
            "input_ids": input_tensor,
            "attention_mask": attn_tensor,
            "labels": label_tensor,
            "program_mask": torch.zeros_like(input_tensor),
            "entity_positions": torch.tensor([sample["entity_positions"]], dtype=torch.long),
            "entity_ids": torch.tensor([sample["entity_ids"]], dtype=torch.long),
            "predicate_positions": torch.tensor([sample["predicate_positions"]], dtype=torch.long),
            "predicate_ids": torch.tensor([sample["predicate_ids"]], dtype=torch.long),
            "prediction_position": torch.tensor([pred_pos], dtype=torch.long),
            "answer": torch.tensor([true_answer], dtype=torch.long),
            "answer_token": torch.tensor([true_token], dtype=torch.long),
            "query_entity_id": torch.tensor([sample["query_entity_id"]], dtype=torch.long),
            "query_pred_id": torch.tensor([sample["query_pred_id"]], dtype=torch.long),
            "is_fol": torch.tensor([True], dtype=torch.bool),
            "_unary_facts": {0: sample["unary_facts"]},
            "_binary_facts": {0: sample["binary_facts"]},
        }
        batch_dict = move_batch(batch_dict, device)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            logits = model(batch_dict).logits[0, pred_pos]

        yes_logit = logits[yes_tok].item()
        no_logit = logits[no_tok].item()
        predicted = 1 if yes_logit > no_logit else 0

        if predicted == true_answer:
            correct += 1
        if true_answer == 1:
            positive_total += 1
            if predicted == 1:
                positive_correct += 1
        else:
            negative_total += 1
            if predicted == 0:
                negative_correct += 1

    return {
        "accuracy": correct / max(num_examples, 1),
        "positive_accuracy": positive_correct / max(positive_total, 1),
        "negative_accuracy": negative_correct / max(negative_total, 1),
        "positive_count": positive_total,
        "negative_count": negative_total,
    }




def hybrid_param_groups(model: FOLHybridGPT2):
    interface_markers = ("ep_layer.", "slot_encoder.", "soft_engine.")
    iface, base = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(m in name for m in interface_markers):
            iface.append(p)
        else:
            base.append(p)
    return iface, base


def get_beta(phase: int, step: int, total_steps: int) -> float:
    if phase == 2:
        return 1.0 + (15.0 - 1.0) * min(step / max(total_steps, 1), 1.0)
    elif phase == 3:
        return 15.0 + (30.0 - 15.0) * min(step / max(total_steps, 1), 1.0)
    return 1.0


def train_fol_phase(
    model: nn.Module,
    generator: FOLMixedBatchGenerator,
    device: torch.device,
    tokenizer: GPT2TokenizerFast,
    val_chunks: torch.Tensor,
    total_steps: int,
    batch_size: int,
    lm_lr: float,
    interface_lr: float | None,
    warmup_steps: int,
    eval_every: int,
    phase_name: str,
    hybrid: bool,
    phase_number: int = 1,
    early_stop: bool = False,
    early_stop_threshold: float = 1.0,
    patience_steps: int | None = None,
    checkpoint_path: Path | None = None,
    log_every: int = 100,
    eval_examples: int = 8,
):
    model.to(device)
    if hybrid:
        assert isinstance(model, FOLHybridGPT2)
        iface_params, base_params = hybrid_param_groups(model)
        trainable = base_params + iface_params
        optimizer = AdamW(
            [
                {"params": base_params, "lr": lm_lr, "weight_decay": 0.01},
                {"params": iface_params, "lr": interface_lr, "weight_decay": 0.01},
            ],
            betas=(0.9, 0.999),
            fused=torch.cuda.is_available(),
        )
    else:
        trainable = [p for p in model.parameters() if p.requires_grad]
        optimizer = AdamW(trainable, lr=lm_lr, betas=(0.9, 0.999), weight_decay=0.01, fused=torch.cuda.is_available())
        iface_params = []

    def schedule(step):
        if step < warmup_steps:
            return max(step, 1) / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = LambdaLR(optimizer, schedule)

    yes_tok = tokenizer.encode(" Yes", add_special_tokens=False)[0]
    no_tok = tokenizer.encode(" No", add_special_tokens=False)[0]
    if hybrid and isinstance(model, FOLHybridGPT2):
        model.set_answer_tokens(yes_tok, no_tok)

    metrics_path = RESULTS_DIR / phase_name / "train_metrics.jsonl"
    metrics_path.parent.mkdir(parents=True, exist_ok=True)

    patience: PatienceTracker | None = None
    if patience_steps is not None:
        patience = PatienceTracker(patience_steps, eval_every)

    for step in range(1, total_steps + 1):
        model.train()
        batch = move_batch(generator.next_batch(batch_size), device)
        optimizer.zero_grad(set_to_none=True)

        if hybrid and isinstance(model, FOLHybridGPT2):
            model.ep_layer.beta = get_beta(phase_number, step, total_steps)

        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
            main_loss = outputs.loss
            fol_loss = torch.tensor(0.0, device=device)
            soft_loss = torch.tensor(0.0, device=device)
            entropy_loss = torch.tensor(0.0, device=device)
            slot_attn_loss = torch.tensor(0.0, device=device)
            if hybrid and isinstance(model, FOLHybridGPT2):
                fol_loss = fol_focus_loss(outputs.logits, batch)
                if phase_number == 2:
                    soft_loss = model.ep_layer.soft_answer_loss(batch.get("_oracle_answers", {}))
                else:
                    soft_loss = model.ep_layer.text_answer_loss(batch.get("_text_answers", {}))
                entropy_loss = model.ep_layer.slot_entropy_loss()
                slot_attn_loss = model.ep_layer.slot_attention_loss(batch.get("_entity_positions_for_slots", {}))
            loss = main_loss + fol_loss + 2.0 * soft_loss + 1.0 * slot_attn_loss

        if hybrid and isinstance(model, FOLHybridGPT2):
            iface_only = torch.tensor(0.0, device=device)
            if fol_loss.requires_grad:
                iface_only = iface_only + fol_loss
            if soft_loss.requires_grad:
                iface_only = iface_only + 2.0 * soft_loss
            # entropy_loss dropped — slot_attn_loss provides peaking signal
            if slot_attn_loss.requires_grad:
                iface_only = iface_only + 1.0 * slot_attn_loss
            retain = bool(iface_only.requires_grad)
            main_grads = torch.autograd.grad(main_loss, trainable, retain_graph=retain, allow_unused=True)
            for p, g in zip(trainable, main_grads):
                p.grad = g
            if iface_only.requires_grad:
                iface_grads = torch.autograd.grad(iface_only, iface_params, allow_unused=True)
                for p, g in zip(iface_params, iface_grads):
                    if g is None:
                        continue
                    if p.grad is None:
                        p.grad = g
                    else:
                        p.grad.add_(g)
        else:
            loss.backward()

        optimizer.step()
        scheduler.step()

        lrs = scheduler.get_last_lr()
        record = {
            "step": step,
            "loss": float(loss.item()),
            "lm_loss": float(main_loss.item()),
            "fol_loss": float(fol_loss.item()),
            "soft_loss": float(soft_loss.item()),
            "entropy_loss": float(entropy_loss.item()),
            "slot_attn_loss": float(slot_attn_loss.item()),
            "beta": float(model.ep_layer.beta) if hybrid and isinstance(model, FOLHybridGPT2) else 0.0,
            "lr": float(lrs[0]),
        }
        append_jsonl(metrics_path, record)
        if step % PLOT_EVERY == 0:
            plot_training_summary(RESULTS_DIR)
        if step % log_every == 0 or step == 1:
            answer_info = ""
            if hybrid and isinstance(model, FOLHybridGPT2) and model.ep_layer.last_answers:
                aa = model.ep_layer.last_answers
                n_a = len(aa)
                answer_info = f" fol_samples={n_a}"
            print(
                f"[step {step}] loss={record['loss']:.4f} lm={record['lm_loss']:.4f} "
                f"fol={record['fol_loss']:.4f} soft={record['soft_loss']:.4f} slot={record['slot_attn_loss']:.4f}"
                f"{answer_info}",
                flush=True,
            )

        if step % eval_every == 0 or step == total_steps:
            probe = evaluate_fol(model, tokenizer, device, num_examples=inline_eval_examples, seed=total_steps + step)
            ppl = evaluate_perplexity(model, val_chunks[:64], device)
            print(
                f"  [EVAL step {step}] accuracy={probe['accuracy']:.3f} "
                f"pos_acc={probe['positive_accuracy']:.3f} neg_acc={probe['negative_accuracy']:.3f} "
                f"ppl={ppl:.2f}",
                flush=True,
            )
            append_jsonl(
                RESULTS_DIR / phase_name / "eval_probe.jsonl",
                {"step": step, "accuracy": probe["accuracy"], "pos_acc": probe["positive_accuracy"],
                 "neg_acc": probe["negative_accuracy"], "ppl": ppl},
            )
            if checkpoint_path is not None:
                checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                model.save_checkpoint(checkpoint_path)
            if patience is not None:
                patience.update(step, accuracy=probe["accuracy"])
                if patience.should_stop():
                    print(f"Patience early stop at step {step}: no metric improved for {patience.evals_without_any_improvement} evals")
                    if checkpoint_path is not None:
                        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                        model.save_checkpoint(checkpoint_path)
                    break
            if early_stop and probe["accuracy"] >= early_stop_threshold:
                print(f"  Early stop at step {step}: accuracy={probe['accuracy']:.3f} >= {early_stop_threshold}")
                if checkpoint_path is not None:
                    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
                    model.save_checkpoint(checkpoint_path)
                break
            plot_training_summary(RESULTS_DIR)


def main():
    parser = argparse.ArgumentParser(description="Train GPT-2 + FOL embedded program.")
    parser.add_argument("--config", type=str, default="scripts/train/configs/train_gpt2_fol.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--phase2-steps", type=int, default=None)
    parser.add_argument("--phase3-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config, {
        "seed": args.seed,
        "phase2.total_steps": args.phase2_steps,
        "phase3.total_steps": args.phase3_steps,
    })

    seed = cfg.get("seed", 42)
    p1 = cfg.get("phase1", {})
    p2 = cfg.get("phase2", {})
    p3 = cfg.get("phase3", {})
    eval_cfg = cfg.get("eval", {})
    inline_eval_examples = eval_cfg.get("num_examples", 8)
    final_eval_examples = eval_cfg.get("final_num_examples", 256)

    global RESULTS_DIR, PLOT_EVERY
    PLOT_EVERY = cfg.get("plot_every", 100)
    setup_environment()
    set_global_seed(seed)
    tokenizer = load_tokenizer()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    RESULTS_DIR = timestamped_results_dir("gpt2_fol")
    setup_log_tee(RESULTS_DIR)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== Verifying FOL program ===")
    engine = UniversalFOLTransformer()
    unary = {"Alice": ["Engineer", "Researcher"], "Bob": ["Engineer", "Researcher"]}
    binary = [("Alice", "Bob")]
    sym_u, sym_b, rounds = symbolic_forward_chain(unary, binary)
    print(f"  Symbolic forward chain: {rounds} rounds")
    print(f"  Alice: {sorted(sym_u['Alice'])}")
    print(f"  Bob: {sorted(sym_u['Bob'])}")

    X = encode_kb(unary, binary)
    X_out, _, logs = engine.forward(X)
    comp_u, comp_b = extract_facts(X_out)
    match = all(comp_u[e] == sym_u[e] for e in ENTITIES.values())
    print(f"  Transformer match: {match}")

    print("\n=== Testing data generation ===")
    encoder = FOLDataEncoder(tokenizer)
    for difficulty in ["easy", "medium", "hard"]:
        sample = encoder.build_sample(random.Random(42), difficulty=difficulty)
        text_tokens = sample["input_ids"][:sum(sample["attention_mask"])]
        text = tokenizer.decode(text_tokens)
        print(f"  [{difficulty}] {text[:120]}...")
        print(f"    answer={sample['answer']} pred_pos={sample['prediction_position']}")

    print("\n=== Loading language data ===")
    lang_train = load_or_prepare_language_chunks(tokenizer, "train")
    lang_val = load_or_prepare_language_chunks(tokenizer, "validation", max_chunks=256)

    phase1_ckpt = MODELS_DIR / "phase1_final.pt"
    if not phase1_ckpt.exists():
        print("\n=== Phase 1: Baseline GPT-2 on FOL + language ===")
        baseline = BaselineGPT2LM()
        gen1 = FOLMixedBatchGenerator(tokenizer, lang_train, target_fraction=0.20, seed=seed + 11)
        train_fol_phase(
            model=baseline,
            generator=gen1,
            device=device,
            tokenizer=tokenizer,
            val_chunks=lang_val,
            total_steps=p1.get("total_steps", 5000),
            batch_size=p1.get("batch_size", 32),
            lm_lr=p1.get("lm_lr", 5e-5),
            interface_lr=None,
            warmup_steps=p1.get("warmup_steps", 500),
            eval_every=p1.get("eval_every", 1000),
            phase_name="phase1",
            hybrid=False,
            patience_steps=p1.get("patience_steps"),
            checkpoint_path=phase1_ckpt,
            log_every=cfg.get("log_every", 100),
            eval_examples=inline_eval_examples,
        )
        baseline.save_checkpoint(phase1_ckpt)
        print(f"  Phase 1 checkpoint saved to {phase1_ckpt}")
    else:
        print(f"\n=== Phase 1 checkpoint found at {phase1_ckpt}, skipping ===")

    print("\n=== Phase 2: Hybrid GPT-2 with embedded FOL program ===")
    hybrid = FOLHybridGPT2(layer_index=LAYER_INDEX)
    hybrid.load_baseline_checkpoint(phase1_ckpt)
    hybrid.to(device)

    ppl_before = evaluate_perplexity(hybrid, lang_val[:64], device)
    print(f"  Perplexity before fine-tuning: {ppl_before:.2f}")

    gen2 = FOLMixedBatchGenerator(tokenizer, lang_train, target_fraction=0.50, seed=seed + 22)
    train_fol_phase(
        model=hybrid,
        generator=gen2,
        device=device,
        tokenizer=tokenizer,
        val_chunks=lang_val,
        total_steps=p2.get("total_steps", 15000),
        batch_size=p2.get("batch_size", 32),
        lm_lr=p2.get("lm_lr", 1e-5),
        interface_lr=p2.get("interface_lr", 1e-3),
        warmup_steps=p2.get("warmup_steps", 500),
        eval_every=p2.get("eval_every", 500),
        phase_name="phase2",
        hybrid=True,
        phase_number=2,
        early_stop=p2.get("early_stop", True),
        early_stop_threshold=p2.get("early_stop_threshold", 1.0),
        patience_steps=p2.get("patience_steps"),
        checkpoint_path=MODELS_DIR / "phase2_final.pt",
        log_every=cfg.get("log_every", 100),
        eval_examples=inline_eval_examples,
    )

    phase2_ckpt = MODELS_DIR / "phase2_final.pt"
    hybrid.save_checkpoint(phase2_ckpt)

    print("\n=== Phase 3: Self-supervised (no oracle) ===")
    gen3 = FOLMixedBatchGenerator(tokenizer, lang_train, target_fraction=0.50, seed=seed + 33)
    train_fol_phase(
        model=hybrid,
        generator=gen3,
        device=device,
        tokenizer=tokenizer,
        val_chunks=lang_val,
        total_steps=p3.get("total_steps", 15000),
        batch_size=p3.get("batch_size", 32),
        lm_lr=p3.get("lm_lr", 1e-5),
        interface_lr=p3.get("interface_lr", 1e-3),
        warmup_steps=p3.get("warmup_steps", 500),
        eval_every=p3.get("eval_every", 500),
        phase_name="phase3",
        hybrid=True,
        phase_number=3,
        early_stop=p3.get("early_stop", True),
        early_stop_threshold=p3.get("early_stop_threshold", 1.0),
        checkpoint_path=MODELS_DIR / "phase3_final.pt",
        log_every=cfg.get("log_every", 100),
        eval_examples=inline_eval_examples,
    )

    phase3_ckpt = MODELS_DIR / "phase3_final.pt"
    hybrid.save_checkpoint(phase3_ckpt)

    print("\n=== Final Evaluation ===")
    for difficulty in ["easy", "medium", "hard", "mixed"]:
        result = evaluate_fol(hybrid, tokenizer, device, num_examples=final_eval_examples, seed=2026 + 300, difficulty=difficulty)
        print(f"  {difficulty}: accuracy={result['accuracy']:.3f} pos={result['positive_accuracy']:.3f} neg={result['negative_accuracy']:.3f}")

    ppl_after = evaluate_perplexity(hybrid, lang_val, device)
    print(f"  Final perplexity: {ppl_after:.2f}")

    results = {
        "mixed_accuracy": evaluate_fol(hybrid, tokenizer, device, final_eval_examples, 42)["accuracy"],
        "easy_accuracy": evaluate_fol(hybrid, tokenizer, device, final_eval_examples, 43, "easy")["accuracy"],
        "hard_accuracy": evaluate_fol(hybrid, tokenizer, device, final_eval_examples, 44, "hard")["accuracy"],
        "perplexity": ppl_after,
    }
    results_path = RESULTS_DIR / "final_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Results saved to {results_path}")
    plot_training_summary(RESULTS_DIR)


if __name__ == "__main__":
    main()

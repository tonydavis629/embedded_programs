import math
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import GPT2TokenizerFast

from embedded_programs.constants import DTYPE, SEQ_LEN
from embedded_programs.data.language import LanguageBatchSource
from embedded_programs.embeddings.abacus import compute_abacus_positions

OUT_WIDTH = 4
MAX_INPUT_GROUPS = 5
MAX_DIGITS_PER_GROUP = 2

EQ_SINGLE_V = 0
EQ_SINGLE_DX = 1
EQ_TWO_PHASE_V = 2
EQ_TWO_PHASE_DX = 3
EQ_COAST_DX = 4
ALL_EQ_TYPES = [EQ_SINGLE_V, EQ_SINGLE_DX, EQ_TWO_PHASE_V, EQ_TWO_PHASE_DX, EQ_COAST_DX]

EQ_NAMES = {
    EQ_SINGLE_V: "v=v0+at",
    EQ_SINGLE_DX: "dx=v0t+½at²",
    EQ_TWO_PHASE_V: "2phase_v",
    EQ_TWO_PHASE_DX: "2phase_dx",
    EQ_COAST_DX: "coast_dx",
}

SINGLE_V_TRAIN = (
    (
        "An object starts at ",
        " m/s and accelerates at ",
        " m/s squared for ",
        " seconds. The final velocity is ",
        " m/s.",
    ),
    (
        "Starting velocity ",
        " m/s, acceleration ",
        " m/s^2, time ",
        " s. Final velocity: ",
        " m/s.",
    ),
    ("v0 = ", ", a = ", ", t = ", ". v = ", "."),
    (
        "With initial speed ",
        " and acceleration ",
        " over ",
        " seconds, velocity becomes ",
        ".",
    ),
    ("Object: ", " m/s + ", " m/s^2 * ", " s = ", " m/s."),
    ("A particle at ", " m/s accelerates at ", " m/s^2 for ", " s reaching ", " m/s."),
    ("Velocity: initial ", " plus ", " times ", " equals ", "."),
    ("", " + ", " * ", " = ", ""),
)

SINGLE_V_NOVEL = (
    (
        "What velocity does an object at ",
        " m/s reach with acceleration ",
        " m/s^2 after ",
        " seconds? Answer: ",
        " m/s.",
    ),
    ("Calculate: initial ", " m/s plus ", " m/s^2 times ", " seconds equals ", " m/s."),
    (
        "A car starts at ",
        " miles per hour and accelerates at ",
        " mph per hour . After ",
        " hours its speed is ",
        " mph .",
    ),
    (
        "A rocket launches from rest at ",
        " m/s with thrust producing ",
        " m/s^2 acceleration . At t = ",
        " s its speed is ",
        " m/s .",
    ),
    (
        "An athlete begins running at ",
        " m/s and increases speed by ",
        " m/s every second . After ",
        " seconds the runner is going ",
        " m/s .",
    ),
    (
        "A ball rolling at ",
        " m/s accelerates at ",
        " m/s^2 . After ",
        " seconds its velocity is ",
        " m/s .",
    ),
)

SINGLE_DX_TRAIN = (
    (
        "An object at ",
        " m/s accelerates at ",
        " m/s^2 for ",
        " seconds. Displacement: ",
        " meters.",
    ),
    (
        "Starting velocity ",
        " m/s, acceleration ",
        " m/s^2, time ",
        " s. Distance: ",
        " m.",
    ),
    ("v0 = ", ", a = ", ", t = ", ". x = ", "."),
    ("How far does ", " m/s travel with ", " m/s^2 in ", " seconds? ", " meters."),
    ("Displacement: ", " m/s initial, ", " m/s^2, ", " s. Result: ", " m."),
    ("", " m/s + ", " m/s^2 for ", " s -> distance ", " m."),
)

SINGLE_DX_NOVEL = (
    (
        "Find the displacement at ",
        " m/s with acceleration ",
        " m/s^2 after ",
        " seconds. Answer: ",
        " m.",
    ),
    ("Distance traveled: ", " m/s start, ", " m/s^2, ", " s = ", " meters."),
    (
        "A car travels at ",
        " m/s and accelerates at ",
        " m/s^2 for ",
        " seconds . How far does it go ? ",
        " meters .",
    ),
    (
        "Starting from ",
        " m/s , an object accelerates at ",
        " m/s^2 . After ",
        " seconds it has traveled ",
        " meters .",
    ),
    (
        "A train moving at ",
        " m/s accelerates at ",
        " m/s^2 for ",
        " seconds . The distance covered is ",
        " m .",
    ),
    (
        "A drone hovers at ",
        " m/s then accelerates at ",
        " m/s^2 . After ",
        " seconds it is ",
        " meters from start .",
    ),
)

TWO_PHASE_V_TRAIN = (
    (
        "An object starts at ",
        " m/s, accelerates at ",
        " m/s^2 for ",
        " seconds, then at ",
        " m/s^2 for ",
        " seconds. Final velocity: ",
        " m/s.",
    ),
    (
        "Starting at ",
        " m/s: phase 1 accel ",
        " for ",
        " s, phase 2 accel ",
        " for ",
        " s. Final speed: ",
        " m/s.",
    ),
    ("v0=", " a1=", " t1=", " a2=", " t2=", ". v2=", "."),
    (
        "Object at ",
        " m/s gets ",
        " m/s^2 for ",
        " s then ",
        " m/s^2 for ",
        " s reaching ",
        " m/s.",
    ),
    (
        "Two-phase: ",
        " m/s, first ",
        " for ",
        " s, then ",
        " for ",
        " s. Result: ",
        " m/s.",
    ),
    ("Speed: ", " + ", "*", " + ", "*", " = ", "."),
)

TWO_PHASE_V_NOVEL = (
    (
        "What final velocity from ",
        " m/s with ",
        " m/s^2 for ",
        " s then ",
        " m/s^2 for ",
        " s? ",
        " m/s.",
    ),
    ("Compute: ", " m/s, accel ", " for ", " s then ", " for ", " s = ", " m/s."),
    (
        "A race car begins at ",
        " m/s . It accelerates at ",
        " m/s^2 for ",
        " seconds , then changes acceleration to ",
        " m/s^2 for ",
        " more seconds . Final speed : ",
        " m/s .",
    ),
    (
        "An object starts at ",
        " m/s , accelerates at ",
        " m/s^2 for ",
        " seconds , then decelerates at ",
        " m/s^2 for ",
        " seconds . Its speed becomes ",
        " m/s .",
    ),
    (
        "A spacecraft traveling at ",
        " m/s fires engines at ",
        " m/s^2 for ",
        " seconds , then activates reverse thrusters at ",
        " m/s^2 for ",
        " seconds . Speed at end : ",
        " m/s .",
    ),
    (
        "A cyclist begins at ",
        " m/s , accelerates at ",
        " m/s^2 for ",
        " s , then coasts with acceleration ",
        " m/s^2 for ",
        " s . Final velocity : ",
        " m/s .",
    ),
)

TWO_PHASE_DX_TRAIN = (
    (
        "An object starts at ",
        " m/s, accelerates at ",
        " m/s^2 for ",
        " seconds, then at ",
        " m/s^2 for ",
        " seconds. Total displacement: ",
        " meters.",
    ),
    (
        "Starting at ",
        " m/s: phase 1 accel ",
        " for ",
        " s, phase 2 accel ",
        " for ",
        " s. Total distance: ",
        " m.",
    ),
    ("v0=", " a1=", " t1=", " a2=", " t2=", ". dx_total=", "."),
    (
        "Object at ",
        " m/s gets ",
        " m/s^2 for ",
        " s then ",
        " m/s^2 for ",
        " s. Total travel: ",
        " m.",
    ),
    (
        "Two-phase displacement: ",
        " m/s, first ",
        " for ",
        " s, then ",
        " for ",
        " s. Distance: ",
        " m.",
    ),
    ("Dist: ", " + ", "*", " + ", "*", " -> total ", " m."),
)

TWO_PHASE_DX_NOVEL = (
    (
        "How far from ",
        " m/s with ",
        " m/s^2 for ",
        " s then ",
        " m/s^2 for ",
        " s? ",
        " meters.",
    ),
    (
        "Total displacement: ",
        " m/s, accel ",
        " for ",
        " s then ",
        " for ",
        " s = ",
        " m.",
    ),
    (
        "A vehicle starts at ",
        " m/s and accelerates at ",
        " m/s^2 for ",
        " seconds , then accelerates at ",
        " m/s^2 for ",
        " seconds . Total distance traveled : ",
        " meters .",
    ),
    (
        "A runner begins at ",
        " m/s , speeds up by ",
        " m/s^2 for ",
        " seconds , then changes pace by ",
        " m/s^2 for ",
        " seconds . Total distance covered : ",
        " m .",
    ),
    (
        "A car travels at ",
        " m/s . It accelerates at ",
        " m/s^2 for ",
        " seconds , then changes to ",
        " m/s^2 for ",
        " seconds . How far does it go ? ",
        " meters .",
    ),
    (
        "A ball starts at ",
        " m/s and undergoes acceleration of ",
        " m/s^2 for ",
        " seconds , then acceleration of ",
        " m/s^2 for ",
        " seconds . Total displacement : ",
        " m .",
    ),
)

COAST_DX_TRAIN = (
    (
        "An object at ",
        " m/s accelerates at ",
        " m/s^2 for ",
        " seconds, then coasts for ",
        " seconds. Total displacement: ",
        " meters.",
    ),
    (
        "Starting at ",
        " m/s, accel ",
        " for ",
        " s then coast ",
        " s. Total distance: ",
        " m.",
    ),
    ("v0=", " a=", " t1=", " t2=", ". dx_total=", "."),
    ("Object at ", " m/s gets ", " m/s^2 for ", " s, coasts ", " s. Total: ", " m."),
    ("Accel then coast: ", " m/s + ", " m/s^2 * ", " s, coast ", " s = ", " m."),
    ("", " + ", "*", " coast ", " -> total ", " m."),
)

COAST_DX_NOVEL = (
    (
        "How far from ",
        " m/s with ",
        " m/s^2 for ",
        " s then coasting ",
        " s? ",
        " meters.",
    ),
    ("Distance: ", " m/s, accel ", " for ", " s, coast ", " s. Answer: ", " m."),
    (
        "A car accelerates from ",
        " m/s at ",
        " m/s^2 for ",
        " seconds , then coasts at constant speed for ",
        " more seconds . Total distance traveled : ",
        " meters .",
    ),
    (
        "A train leaving the station at ",
        " m/s accelerates at ",
        " m/s^2 for ",
        " seconds . After that it maintains speed for ",
        " seconds . How far did it travel ? ",
        " m .",
    ),
    (
        "A rocket accelerates at ",
        " m/s^2 for ",
        " seconds from an initial speed of ",
        " m/s . Then it coasts for ",
        " seconds . Total distance covered : ",
        " meters .",
    ),
    (
        "An athlete starts at ",
        " m/s and accelerates at ",
        " m/s^2 for ",
        " seconds before maintaining that speed for ",
        " seconds . Distance run : ",
        " m .",
    ),
)

TRAIN_TEMPLATES = {
    EQ_SINGLE_V: SINGLE_V_TRAIN,
    EQ_SINGLE_DX: SINGLE_DX_TRAIN,
    EQ_TWO_PHASE_V: TWO_PHASE_V_TRAIN,
    EQ_TWO_PHASE_DX: TWO_PHASE_DX_TRAIN,
    EQ_COAST_DX: COAST_DX_TRAIN,
}

NOVEL_TEMPLATES = {
    EQ_SINGLE_V: SINGLE_V_NOVEL,
    EQ_SINGLE_DX: SINGLE_DX_NOVEL,
    EQ_TWO_PHASE_V: TWO_PHASE_V_NOVEL,
    EQ_TWO_PHASE_DX: TWO_PHASE_DX_NOVEL,
    EQ_COAST_DX: COAST_DX_NOVEL,
}


def generate_params(rng: random.Random, eq_type: int) -> dict:
    if eq_type in (EQ_SINGLE_V, EQ_SINGLE_DX):
        v0 = rng.randint(0, 99)
        t = rng.randint(1, 9)
        a = rng.randint(0, 49) * 2 if t % 2 == 1 else rng.randint(0, 99)
        v1 = v0 + a * t
        dx1 = v0 * t + (a * t * t) // 2
        output = v1 if eq_type == EQ_SINGLE_V else dx1
        input_vals = [v0, a, t]
        input_widths = [2, 2, 1]
        return {
            "input_vals": input_vals,
            "input_widths": input_widths,
            "output": output,
            "v0": v0,
            "a1": a,
            "t1": t,
            "a2": 0,
            "t2": 0,
        }
    elif eq_type in (EQ_TWO_PHASE_V, EQ_TWO_PHASE_DX):
        v0 = rng.randint(0, 30)
        t1 = rng.randint(1, 5)
        a1 = rng.randint(0, 10) * 2 if t1 % 2 == 1 else rng.randint(0, 20)
        t2 = rng.randint(1, 5)
        a2 = rng.randint(0, 10) * 2 if t2 % 2 == 1 else rng.randint(0, 20)
        v1 = v0 + a1 * t1
        v2 = v1 + a2 * t2
        dx1 = v0 * t1 + (a1 * t1 * t1) // 2
        dx2 = v1 * t2 + (a2 * t2 * t2) // 2
        dx_total = dx1 + dx2
        output = v2 if eq_type == EQ_TWO_PHASE_V else dx_total
        input_vals = [v0, a1, t1, a2, t2]
        input_widths = [2, 2, 1, 2, 1]
        return {
            "input_vals": input_vals,
            "input_widths": input_widths,
            "output": output,
            "v0": v0,
            "a1": a1,
            "t1": t1,
            "a2": a2,
            "t2": t2,
        }
    else:
        v0 = rng.randint(0, 30)
        t1 = rng.randint(1, 5)
        a = rng.randint(0, 10) * 2 if t1 % 2 == 1 else rng.randint(0, 20)
        t2 = rng.randint(1, 5)
        v1 = v0 + a * t1
        dx1 = v0 * t1 + (a * t1 * t1) // 2
        dx2 = v1 * t2
        dx_total = dx1 + dx2
        input_vals = [v0, a, t1, t2]
        input_widths = [2, 2, 1, 1]
        return {
            "input_vals": input_vals,
            "input_widths": input_widths,
            "output": dx_total,
            "v0": v0,
            "a1": a,
            "t1": t1,
            "a2": 0,
            "t2": t2,
        }


class KinematicsDataEncoder:
    def __init__(self, tokenizer: GPT2TokenizerFast):
        self.tokenizer = tokenizer

    def build_sample(
        self,
        rng: random.Random,
        eq_type: int | None = None,
        templates: dict | None = None,
        training: bool = True,
    ) -> dict[str, Any]:
        if eq_type is None:
            eq_type = rng.choice(ALL_EQ_TYPES)

        params = generate_params(rng, eq_type)
        input_vals = params["input_vals"]
        input_widths = params["input_widths"]
        output_val = params["output"]

        if templates is None:
            tpl_list = TRAIN_TEMPLATES[eq_type]
        else:
            tpl_list = templates[eq_type]
        segments = rng.choice(tpl_list)

        n_inputs = len(input_vals)
        assert len(segments) == n_inputs + 2

        input_strs = [
            f"{val:0{width}d}" for val, width in zip(input_vals, input_widths)
        ]
        output_str = f"{output_val:0{OUT_WIDTH}d}"

        all_strs = input_strs + [output_str]

        token_ids: list[int] = []
        all_digit_positions: list[list[int]] = []
        all_digit_abacus: list[list[int]] = []
        for i, num_str in enumerate(all_strs):
            seg_text = segments[i]
            if seg_text:
                seg_ids = self.tokenizer.encode(seg_text, add_special_tokens=False)
            else:
                seg_ids = []
            digit_ids: list[int] = []
            digit_local_pos: list[int] = []
            for di, ch in enumerate(num_str):
                leading_space = (not seg_ids and di == 0) or di > 0
                tok_text = f" {ch}" if leading_space else ch
                tid = self.tokenizer.encode(tok_text, add_special_tokens=False)
                digit_local_pos.append(len(digit_ids))
                digit_ids.extend(tid)
            offset = len(token_ids) + len(seg_ids)
            token_ids.extend(seg_ids)
            digit_positions = [p + offset for p in digit_local_pos]
            token_ids.extend(digit_ids)
            width = len(num_str)
            digit_abacus = compute_abacus_positions(
                list(range(width)), width, training=training, rng=rng
            )
            all_digit_positions.append(digit_positions)
            all_digit_abacus.append(digit_abacus)
        suffix_text = segments[-1]
        if suffix_text:
            token_ids.extend(
                self.tokenizer.encode(suffix_text, add_special_tokens=False)
            )

        out_digit_positions = all_digit_positions[-1]
        input_digit_positions = all_digit_positions[:-1]
        input_digit_abacus = all_digit_abacus[:-1]

        result_token_set: list[int] = []
        seen: set[int] = set()
        for pos in out_digit_positions:
            if pos >= 0 and pos not in seen:
                result_token_set.append(pos)
                seen.add(pos)
        result_positions = result_token_set
        result_token_ids_list = [token_ids[pos] for pos in result_positions]
        num_result_tokens = len(result_positions)

        prediction_positions = [result_positions[0] - 1] + result_positions[:-1]
        program_mask = [0] * len(token_ids)
        for pos in prediction_positions:
            if 0 <= pos < len(token_ids):
                program_mask[pos] = 1

        token_ids.append(self.tokenizer.eos_token_id)
        attention_mask = [1] * len(token_ids)
        labels = list(token_ids)
        program_mask.append(0)

        assert len(token_ids) <= SEQ_LEN, f"Sample length {len(token_ids)} > {SEQ_LEN}"

        pad = SEQ_LEN - len(token_ids)
        input_ids = token_ids + [self.tokenizer.pad_token_id] * pad
        attention_mask = attention_mask + [0] * pad
        labels = labels + [-100] * pad
        program_mask = program_mask + [0] * pad

        padded_input_pos = []
        padded_input_abacus = []
        padded_input_vals = []
        for gi in range(MAX_INPUT_GROUPS):
            if gi < len(input_digit_positions):
                pos_list = input_digit_positions[gi]
                ab_list = input_digit_abacus[gi]
                padded_input_pos.append(
                    pos_list + [-1] * (MAX_DIGITS_PER_GROUP - len(pos_list))
                )
                padded_input_abacus.append(
                    ab_list + [0] * (MAX_DIGITS_PER_GROUP - len(ab_list))
                )
                padded_input_vals.append(input_vals[gi])
            else:
                padded_input_pos.append([-1] * MAX_DIGITS_PER_GROUP)
                padded_input_abacus.append([0] * MAX_DIGITS_PER_GROUP)
                padded_input_vals.append(-1)

        result_pos_padded = result_positions + [-1] * (
            OUT_WIDTH - len(result_positions)
        )
        result_tid_padded = result_token_ids_list + [-1] * (
            OUT_WIDTH - len(result_token_ids_list)
        )
        pred_pos_padded = prediction_positions + [-1] * (
            OUT_WIDTH - len(prediction_positions)
        )
        out_digits = [int(c) for c in output_str]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "program_mask": program_mask,
            "input_positions": [p for group in padded_input_pos for p in group],
            "input_abacus": [a for group in padded_input_abacus for a in group],
            "result_positions": result_pos_padded,
            "result_token_ids": result_tid_padded,
            "prediction_positions": pred_pos_padded,
            "num_result_tokens": num_result_tokens,
            "output_digits": out_digits,
            "equation_type": eq_type,
            "input_vals": padded_input_vals,
            "output_val": output_val,
        }


INPUT_POS_SIZE = MAX_INPUT_GROUPS * MAX_DIGITS_PER_GROUP


def build_language_example(chunk: torch.Tensor) -> dict[str, Any]:
    return {
        "input_ids": chunk.tolist(),
        "attention_mask": [1] * SEQ_LEN,
        "labels": chunk.clone().tolist(),
        "program_mask": [0] * SEQ_LEN,
        "input_positions": [-1] * INPUT_POS_SIZE,
        "input_abacus": [0] * INPUT_POS_SIZE,
        "result_positions": [-1] * OUT_WIDTH,
        "result_token_ids": [-1] * OUT_WIDTH,
        "prediction_positions": [-1] * OUT_WIDTH,
        "num_result_tokens": 0,
        "output_digits": [-1] * OUT_WIDTH,
        "equation_type": -1,
        "input_vals": [-1] * MAX_INPUT_GROUPS,
        "output_val": -1,
    }


def collate_examples(examples: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    batch: dict[str, torch.Tensor] = {}
    for key in ("input_ids", "attention_mask", "labels", "program_mask"):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)
    for key in (
        "input_positions", "input_abacus",
        "result_positions", "result_token_ids", "prediction_positions",
    ):
        batch[key] = torch.tensor([e[key] for e in examples], dtype=torch.long)
    batch["num_result_tokens"] = torch.tensor([e["num_result_tokens"] for e in examples], dtype=torch.long)
    batch["output_digits"] = torch.tensor([e["output_digits"] for e in examples], dtype=torch.long)
    batch["equation_type"] = torch.tensor([e["equation_type"] for e in examples], dtype=torch.long)
    batch["input_vals"] = torch.tensor([e["input_vals"] for e in examples], dtype=torch.long)
    batch["output_val"] = torch.tensor([e["output_val"] for e in examples], dtype=torch.long)
    return batch


def move_batch(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


class KinematicsMixedBatchGenerator:
    def __init__(
        self,
        tokenizer: GPT2TokenizerFast,
        language_chunks: torch.Tensor,
        target_fraction: float,
        seed: int,
    ):
        self.language_source = LanguageBatchSource(language_chunks, seed)
        self.rng = random.Random(seed)
        self.encoder = KinematicsDataEncoder(tokenizer)
        probe = [
            sum(self.encoder.build_sample(random.Random(seed + i))["attention_mask"])
            for i in range(64)
        ]
        avg_tokens = int(np.mean(probe))
        numerator = target_fraction * SEQ_LEN
        denominator = avg_tokens + target_fraction * (SEQ_LEN - avg_tokens)
        self.prob = max(0.0, min(1.0, numerator / denominator))

    def next_batch(self, batch_size: int) -> dict[str, torch.Tensor]:
        examples = []
        for _ in range(batch_size):
            if self.rng.random() < self.prob:
                examples.append(self.encoder.build_sample(self.rng, training=True))
            else:
                examples.append(build_language_example(self.language_source.next_chunk()))
        return collate_examples(examples)


def build_generation_batch(
    tokenizer: GPT2TokenizerFast,
    examples: list[dict[str, Any]],
    sequences: list[list[int]],
) -> dict[str, torch.Tensor]:
    max_len = max(len(s) for s in sequences)
    input_rows, attn_rows, label_rows, mask_rows = [], [], [], []
    for ex, seq in zip(examples, sequences):
        cur = len(seq)
        pad = max_len - cur
        input_rows.append(seq + [tokenizer.pad_token_id] * pad)
        attn_rows.append([1] * cur + [0] * pad)
        label_rows.append([-100] * max_len)
        m = [0] * max_len
        for p in ex["prediction_positions"]:
            pv = int(p) if not isinstance(p, int) else p
            if 0 <= pv < cur:
                m[pv] = 1
        mask_rows.append(m)
    batch = {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
        "labels": torch.tensor(label_rows, dtype=torch.long),
        "program_mask": torch.tensor(mask_rows, dtype=torch.long),
        "input_positions": torch.tensor([e["input_positions"] for e in examples], dtype=torch.long),
        "input_abacus": torch.tensor([e["input_abacus"] for e in examples], dtype=torch.long),
        "result_positions": torch.tensor([e["result_positions"] for e in examples], dtype=torch.long),
        "result_token_ids": torch.tensor([e["result_token_ids"] for e in examples], dtype=torch.long),
        "prediction_positions": torch.tensor([e["prediction_positions"] for e in examples], dtype=torch.long),
        "num_result_tokens": torch.tensor([e["num_result_tokens"] for e in examples], dtype=torch.long),
        "output_digits": torch.tensor([e["output_digits"] for e in examples], dtype=torch.long),
        "equation_type": torch.tensor([e["equation_type"] for e in examples], dtype=torch.long),
        "input_vals": torch.tensor([e["input_vals"] for e in examples], dtype=torch.long),
        "output_val": torch.tensor([e["output_val"] for e in examples], dtype=torch.long),
    }
    batch["result_boost_positions"] = batch["prediction_positions"]
    batch["result_boost_token_ids"] = batch["result_token_ids"]
    return batch


def build_language_only_batch(
    input_ids: torch.Tensor, attention_mask: torch.Tensor, labels: torch.Tensor
) -> dict[str, torch.Tensor]:
    bs = input_ids.shape[0]
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "program_mask": torch.zeros_like(input_ids),
        "input_positions": torch.full((bs, INPUT_POS_SIZE), -1, dtype=torch.long),
        "input_abacus": torch.zeros((bs, INPUT_POS_SIZE), dtype=torch.long),
        "result_positions": torch.full((bs, OUT_WIDTH), -1, dtype=torch.long),
        "result_token_ids": torch.full((bs, OUT_WIDTH), -1, dtype=torch.long),
        "prediction_positions": torch.full((bs, OUT_WIDTH), -1, dtype=torch.long),
        "num_result_tokens": torch.zeros(bs, dtype=torch.long),
        "output_digits": torch.full((bs, OUT_WIDTH), -1, dtype=torch.long),
        "equation_type": torch.full((bs,), -1, dtype=torch.long),
        "input_vals": torch.full((bs, MAX_INPUT_GROUPS), -1, dtype=torch.long),
        "output_val": torch.full((bs,), -1, dtype=torch.long),
    }


EVAL_BATCH_SIZE = 64


@torch.no_grad()
def evaluate_perplexity(
    model: nn.Module, chunks: torch.Tensor, device: torch.device
) -> float:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(chunks), EVAL_BATCH_SIZE):
        bc = chunks[start : start + EVAL_BATCH_SIZE]
        batch = build_language_only_batch(bc, torch.ones_like(bc), bc.clone())
        batch = move_batch(batch, device)
        with torch.autocast(
            device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()
        ):
            outputs = model(batch)
        valid = int((batch["labels"] != -100).sum().item())
        total_loss += float(outputs.loss.item()) * valid
        total_tokens += valid
    return math.exp(total_loss / max(total_tokens, 1))


@torch.no_grad()
def evaluate_kinematics(
    model: nn.Module,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    num_examples: int,
    eq_type: int,
    seed: int,
    templates: dict | None = None,
) -> dict[str, Any]:
    from embedded_programs.models.kinematics.kinematics_model import KinematicsHybridGPT2

    model.eval()
    if isinstance(model, KinematicsHybridGPT2) and model._digit_token_ids is None:
        model.set_digit_token_ids(
            [tokenizer.encode(f" {d}", add_special_tokens=False)[0] for d in range(10)]
        )

    encoder = KinematicsDataEncoder(tokenizer)
    rng = random.Random(seed)
    exact = 0
    digit_correct = 0
    digit_total = 0

    pending: list[dict[str, Any]] = []
    for _ in range(num_examples):
        pending.append(
            encoder.build_sample(
                rng, eq_type=eq_type, templates=templates, training=False
            )
        )
        if len(pending) == EVAL_BATCH_SIZE:
            r = _eval_kin_batch(model, tokenizer, device, pending)
            exact += r["exact"]
            digit_correct += r["digit_correct"]
            digit_total += r["digit_total"]
            pending = []
    if pending:
        r = _eval_kin_batch(model, tokenizer, device, pending)
        exact += r["exact"]
        digit_correct += r["digit_correct"]
        digit_total += r["digit_total"]

    return {
        "exact_match": exact / max(num_examples, 1),
        "digit_accuracy": digit_correct / max(digit_total, 1),
    }


def _eval_kin_batch(
    model: nn.Module,
    tokenizer: GPT2TokenizerFast,
    device: torch.device,
    pending: list[dict],
) -> dict:
    exact = 0
    digit_correct = 0
    digit_total = 0

    num_result_tokens = pending[0]["num_result_tokens"]
    first_result_pos = next(p for p in pending[0]["result_positions"] if p >= 0)
    sequences = [e["input_ids"][:first_result_pos] for e in pending]
    generated: list[list[int]] = [[] for _ in pending]

    for step in range(num_result_tokens):
        batch = build_generation_batch(tokenizer, pending, sequences)
        batch = move_batch(batch, device)
        with torch.autocast(
            device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()
        ):
            logits = model(batch).logits.detach().float().cpu()
        lengths = batch["attention_mask"].sum(dim=1).cpu().tolist()
        for ri, cl in enumerate(lengths):
            nt = int(torch.argmax(logits[ri, cl - 1]).item())
            sequences[ri].append(nt)
            generated[ri].append(nt)

    for ri, ex in enumerate(pending):
        preds = generated[ri]
        pred_text = tokenizer.decode(preds)
        pred_digits = [int(c) for c in pred_text if c.isdigit()]
        expected_digits = [d for d in ex["output_digits"] if d >= 0]

        if len(pred_digits) >= len(expected_digits):
            pred_digits = pred_digits[: len(expected_digits)]
        else:
            pred_digits = pred_digits + [-1] * (len(expected_digits) - len(pred_digits))

        cd = sum(int(p == e) for p, e in zip(pred_digits, expected_digits))
        exact += int(cd == len(expected_digits))
        digit_correct += cd
        digit_total += len(expected_digits)

    return {"exact": exact, "digit_correct": digit_correct, "digit_total": digit_total}

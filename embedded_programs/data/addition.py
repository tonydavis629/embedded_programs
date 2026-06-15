import random
from typing import Any, Iterable

from transformers import PreTrainedTokenizerBase

from embedded_programs.constants import DISTRACTOR_TEMPLATE, SEQ_LEN
from embedded_programs.embeddings.abacus import compute_abacus_positions


def spaced_digits(value: int, width: int) -> list[str]:
    return list(f"{value:0{width}d}")


def count_carries(a: int, b: int, width: int = 10) -> int:
    carry = 0
    total = 0
    a_digits = [int(c) for c in f"{a:0{width}d}"][::-1]
    b_digits = [int(c) for c in f"{b:0{width}d}"][::-1]
    for da, db in zip(a_digits, b_digits):
        carry = 1 if da + db + carry >= 10 else 0
        total += carry
    return total


def carry_bucket(carries: int) -> str:
    if carries == 0:
        return "0"
    if carries <= 3:
        return "1-3"
    if carries <= 6:
        return "4-6"
    return "7+"


def _char_to_token_map(text: str, tokenizer: PreTrainedTokenizerBase) -> tuple[list[int], list[tuple[int, int]]]:
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    return enc["input_ids"], enc["offset_mapping"]


def _find_digit_token_positions(
    char_start: int,
    num_str: str,
    token_ids: list[int],
    offsets: list[tuple[int, int]],
) -> list[int]:
    positions = []
    for digit_idx in range(len(num_str)):
        char_pos = char_start + digit_idx
        for tok_idx, (s, e) in enumerate(offsets):
            if s <= char_pos < e:
                positions.append(tok_idx)
                break
        else:
            positions.append(-1)
    return positions


class AdditionEncoder:
    def __init__(self, tokenizer: PreTrainedTokenizerBase):
        self.tokenizer = tokenizer
        self.digit_token_cache: dict[tuple[str, bool], int] = {}
        self.segment_cache: dict[str, list[int]] = {}

    def encode_segment(self, text: str) -> list[int]:
        if text not in self.segment_cache:
            self.segment_cache[text] = self.tokenizer.encode(text, add_special_tokens=False)
        return list(self.segment_cache[text])

    def encode_digit(self, digit: str, leading_space: bool) -> list[int]:
        key = (digit, leading_space)
        if key not in self.digit_token_cache:
            token_text = f" {digit}" if leading_space else digit
            token_ids = self.tokenizer.encode(token_text, add_special_tokens=False)
            if len(token_ids) not in (1, 2):
                raise ValueError(f"Digit '{token_text}' tokenized into {token_ids}, expected 1 or 2 tokens.")
            self.digit_token_cache[key] = token_ids
        return list(self.digit_token_cache[key])

    def digit_token_id(self, digit: str) -> int:
        spaced = self.tokenizer.encode(f" {digit}", add_special_tokens=False)
        if len(spaced) == 1:
            return spaced[0]
        bare = self.tokenizer.encode(digit, add_special_tokens=False)
        if len(bare) == 1:
            return bare[0]
        raise ValueError(f"Cannot resolve single digit token for '{digit}': spaced={spaced}, bare={bare}")

    def encode_digits(self, digits: Iterable[str], leading_space: bool) -> tuple[list[int], list[int]]:
        token_ids: list[int] = []
        positions: list[int] = []
        for index, digit in enumerate(digits):
            tids = self.encode_digit(digit, leading_space=(leading_space or index > 0))
            token_ids.extend(tids)
            positions.append(len(token_ids) - 1)
        return token_ids, positions

    def build_sample(
        self,
        rng: random.Random,
        templates: tuple[tuple[str, str, str, str], ...],
        width: int = 10,
        distractor: bool = False,
        training: bool = True,
    ) -> dict[str, Any]:
        a = rng.randint(0, 10**width - 1)
        b = rng.randint(0, 10**width - 1)
        result = a + b
        a_str = f"{a:0{width}d}"
        b_str = f"{b:0{width}d}"
        r_str_full = f"{result:0{width + 1}d}"
        r_str = r_str_full.lstrip("0") or "0"
        prefix0, infix1, infix2, suffix = DISTRACTOR_TEMPLATE if distractor else rng.choice(templates)

        prefix0_ids = self.encode_segment(prefix0)
        infix1_ids = self.encode_segment(infix1)
        infix2_ids = self.encode_segment(infix2)
        suffix_ids = self.encode_segment(suffix)

        a_ids, a_local_pos = self.encode_digits(a_str, leading_space=not prefix0_ids)
        b_ids, b_local_pos = self.encode_digits(b_str, leading_space=not infix1_ids)
        r_ids, r_local_pos = self.encode_digits(r_str, leading_space=not infix2_ids)

        token_ids = prefix0_ids + a_ids + infix1_ids + b_ids + infix2_ids + r_ids + suffix_ids
        a_positions = [p + len(prefix0_ids) for p in a_local_pos]
        b_positions = [p + len(prefix0_ids) + len(a_ids) + len(infix1_ids) for p in b_local_pos]
        r_digit_token_positions = [p + len(prefix0_ids) + len(a_ids) + len(infix1_ids) + len(b_ids) + len(infix2_ids) for p in r_local_pos]

        a_abacus = compute_abacus_positions(list(range(width)), width, training=training, rng=rng)
        b_abacus = compute_abacus_positions(list(range(width)), width, training=training, rng=rng)
        r_abacus_sig = compute_abacus_positions(list(range(len(r_str))), len(r_str), training=training, rng=rng)
        r_abacus = r_abacus_sig + [0] * (width + 1 - len(r_str))

        result_token_set: list[int] = []
        seen: set[int] = set()
        for pos in r_digit_token_positions:
            if pos >= 0 and pos not in seen:
                result_token_set.append(pos)
                seen.add(pos)
        result_positions = result_token_set
        result_token_ids_list = [token_ids[pos] for pos in result_positions]

        prediction_positions = [result_positions[0] - 1] + result_positions[:-1]
        program_mask = [0] * len(token_ids)
        for pos in prediction_positions:
            if 0 <= pos < len(token_ids):
                program_mask[pos] = 1

        token_ids.append(self.tokenizer.eos_token_id)
        attention_mask = [1] * len(token_ids)
        labels = list(token_ids)
        program_mask.append(0)

        if len(token_ids) > SEQ_LEN:
            raise ValueError(f"Arithmetic sample length {len(token_ids)} exceeds sequence length {SEQ_LEN}.")

        pad = SEQ_LEN - len(token_ids)
        input_ids = token_ids + [self.tokenizer.pad_token_id] * pad
        attention_mask = attention_mask + [0] * pad
        labels = labels + [-100] * pad
        program_mask = program_mask + [0] * pad

        max_result_tokens = width + 1
        result_positions_padded = result_positions + [-1] * (max_result_tokens - len(result_positions))
        result_token_ids_padded = result_token_ids_list + [-1] * (max_result_tokens - len(result_token_ids_list))
        prediction_positions_padded = prediction_positions + [-1] * (max_result_tokens - len(prediction_positions))
        num_result_tokens = len(result_positions)

        r_digit_to_result_token = []
        for pos in r_digit_token_positions:
            if pos in seen:
                r_digit_to_result_token.append(result_positions.index(pos))
            else:
                r_digit_to_result_token.append(-1)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
            "program_mask": program_mask,
            "operand_a_positions": a_positions,
            "operand_b_positions": b_positions,
            "operand_a_abacus": a_abacus,
            "operand_b_abacus": b_abacus,
            "result_positions": result_positions_padded,
            "result_token_ids": result_token_ids_padded,
            "prediction_positions": prediction_positions_padded,
            "num_result_tokens": num_result_tokens,
            "result_digits": [int(c) for c in r_str] + [-1] * (width + 1 - len(r_str)),
            "result_abacus": r_abacus,
            "a": a,
            "b": b,
            "result": result,
            "width": width,
            "template": "distractor" if distractor else "|".join((prefix0, infix1, infix2, suffix)),
            "carry_bucket": carry_bucket(count_carries(a, b, width)),
        }

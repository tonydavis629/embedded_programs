import math
import random
from typing import Any

import torch
from embedded_programs.compiled_models.addition.addition_adder import Spirit20Adder, add
from tqdm.auto import tqdm
from transformers import PreTrainedTokenizerBase

from embedded_programs.constants import DTYPE, EVAL_BATCH_SIZE, SEQ_LEN
from embedded_programs.data.addition import AdditionEncoder
from embedded_programs.data.batches import (
    build_generation_batch,
    build_non_arithmetic_batch,
    move_batch,
)
from embedded_programs.data.language import load_lambada_texts


@torch.no_grad()
def evaluate_perplexity(model: torch.nn.Module, chunks: torch.Tensor, device: torch.device) -> float:
    model.eval()
    model.to(device)
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(chunks), EVAL_BATCH_SIZE):
        batch_chunks = chunks[start : start + EVAL_BATCH_SIZE]
        batch = build_non_arithmetic_batch(
            input_ids=batch_chunks,
            attention_mask=torch.ones_like(batch_chunks),
            labels=batch_chunks.clone(),
        )
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            outputs = model(batch)
        valid_tokens = int((batch["labels"] != -100).sum().item())
        total_loss += float(outputs.loss.item()) * valid_tokens
        total_tokens += valid_tokens
    return math.exp(total_loss / max(total_tokens, 1))


@torch.no_grad()
def evaluate_lambada(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    num_examples: int,
) -> float:
    texts = load_lambada_texts(limit=num_examples)
    correct = 0
    total = 0
    model.eval()
    for text in tqdm(texts, desc="lambada", leave=False):
        words = text.strip().split()
        if len(words) < 2:
            continue
        prefix = " ".join(words[:-1])
        target = words[-1]
        prefix_ids = tokenizer.encode(prefix, add_special_tokens=False)
        target_ids = tokenizer.encode(" " + target, add_special_tokens=False)
        if len(prefix_ids) + len(target_ids) >= SEQ_LEN:
            continue
        generated = list(prefix_ids)
        predictions: list[int] = []
        for _ in range(len(target_ids)):
            input_ids = torch.tensor([generated], dtype=torch.long)
            batch = build_non_arithmetic_batch(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                labels=torch.full_like(input_ids, -100),
            )
            batch = move_batch(batch, device)
            with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
                logits = model(batch).logits[0]
            next_token = int(torch.argmax(logits[len(generated) - 1]).item())
            predictions.append(next_token)
            generated.append(next_token)
        if predictions == target_ids:
            correct += 1
        total += 1
    return correct / max(total, 1)


@torch.no_grad()
def evaluate_arithmetic(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    num_examples: int,
    templates: tuple[tuple[str, str, str, str], ...],
    seed: int,
    width: int = 10,
    distractor: bool = False,
) -> dict[str, Any]:
    model.eval()
    encoder = AdditionEncoder(tokenizer)
    rng = random.Random(seed)
    exact = 0
    digit_correct = 0
    digit_total = 0
    by_bucket: dict[str, list[int]] = {"0": [], "1-3": [], "4-6": [], "7+": []}

    pending: list[dict[str, Any]] = []
    for _ in range(num_examples):
        pending.append(encoder.build_sample(rng, templates, width=width, distractor=distractor, training=False))
        if len(pending) == EVAL_BATCH_SIZE:
            result = _evaluate_arithmetic_batch(model, tokenizer, device, pending)
            print(f'result {result}')
            exact += result["exact"]
            digit_correct += result["digit_correct"]
            digit_total += result["digit_total"]
            for bucket, values in result["by_bucket"].items():
                by_bucket[bucket].extend(values)
            pending = []
    if pending:
        result = _evaluate_arithmetic_batch(model, tokenizer, device, pending)
        exact += result["exact"]
        digit_correct += result["digit_correct"]
        digit_total += result["digit_total"]
        for bucket, values in result["by_bucket"].items():
            by_bucket[bucket].extend(values)

    return {
        "exact_match": exact / max(num_examples, 1),
        "digit_accuracy": digit_correct / max(digit_total, 1),
        "carry_accuracy": {bucket: (sum(values) / len(values) if values else 0.0) for bucket, values in by_bucket.items()},
    }


def _evaluate_arithmetic_batch(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    device: torch.device,
    pending: list[dict[str, Any]],
) -> dict[str, Any]:
    exact = 0
    digit_correct = 0
    digit_total = 0
    by_bucket: dict[str, list[int]] = {"0": [], "1-3": [], "4-6": [], "7+": []}

    sequences = [
        example["input_ids"][:next(p for p in example["result_positions"] if p >= 0)]
        for example in pending
    ]
    generated: list[list[int]] = [[] for _ in pending]

    valid_result_positions_list = [
        [p for p in example["result_positions"] if p >= 0]
        for example in pending
    ]
    gen_steps = max(
        vrp[-1] - len(seq) + 1
        for vrp, seq in zip(valid_result_positions_list, sequences)
    )

    for step in range(gen_steps):
        batch = build_generation_batch(tokenizer, pending, sequences)
        batch = move_batch(batch, device)
        with torch.autocast(device_type="cuda", dtype=DTYPE, enabled=torch.cuda.is_available()):
            logits = model(batch).logits.detach().float().cpu()
        lengths = batch["attention_mask"].sum(dim=1).cpu().tolist()
        for row_index, current_len in enumerate(lengths):
            next_token = int(torch.argmax(logits[row_index, current_len - 1]).item())
            sequences[row_index].append(next_token)
            generated[row_index].append(next_token)

    for row_index, example in enumerate(pending):
        predictions = generated[row_index]
        valid_result_positions = [p for p in example["result_positions"] if p >= 0]
        targets = [example["input_ids"][position] for position in valid_result_positions]

        pred_text = tokenizer.decode(predictions)
        pred_digits = [int(c) for c in pred_text if c.isdigit()]
        expected_digits = [d for d in example["result_digits"] if d >= 0]

        if len(pred_digits) >= len(expected_digits):
            pred_digits = pred_digits[:len(expected_digits)]
        else:
            pred_digits = pred_digits + [-1] * (len(expected_digits) - len(pred_digits))

        correct_count = sum(int(p == e) for p, e in zip(pred_digits, expected_digits))
        exact_match = int(correct_count == len(expected_digits))
        exact += exact_match
        digit_correct += correct_count
        digit_total += len(expected_digits)
        by_bucket[example["carry_bucket"]].append(exact_match)

    return {
        "exact": exact,
        "digit_correct": digit_correct,
        "digit_total": digit_total,
        "by_bucket": by_bucket,
    }


def verify_spirit20(seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    model = Spirit20Adder().cpu().eval()
    total = 10_000
    correct = 0
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for _ in tqdm(range(total), desc="verify_spirit20", leave=False):
            a = rng.randint(0, 9_999_999_999)
            b = rng.randint(0, 9_999_999_999)
            pred = add(model, a, b)
            correct += int(pred == a + b)
    finally:
        torch.set_num_threads(previous_threads)
    return {"cases": total, "exact_match": correct / total}

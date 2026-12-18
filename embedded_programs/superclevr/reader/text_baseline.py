"""Text-answer baselines on the same Qwen3.5-4B: zero-shot and answer-text LoRA SFT.

``score_closed_vocab`` is the primary baseline readout: the log-probability of each of the 46
answer strings (lowercase or capitalized, then ``<|im_end|>``) as the assistant's reply,
normalized over the 46. The prompt is prefilled once; continuations then run one token per
step on the replicated cache. Qwen3.5's linear-attention layers ignore a cache when more than
one token is fed at once, so the step-wise loop is required for correct scores.

``generate_free`` answers in free text with a written confidence (``rl.rlcr`` format);
``normalize_free_answer`` maps the reply into the answer vocabulary or to ``None``.
"""
from __future__ import annotations

import re
from functools import lru_cache

import torch
from torch import Tensor

from embedded_programs.superclevr.data.dataset import ANSWER_INDEX, ANSWER_VOCAB, SHAPE_DISPLAY
from embedded_programs.core.completions import append_completions
from embedded_programs.superclevr.reader.vlm import IM_END_ID, chat, inner_model
from embedded_programs.training.rlcr import CONFIDENCE_INSTRUCTION, parse_confidence

ANSWER_INSTRUCTION = "Answer with a single word or number."
FREE_INSTRUCTION = ("Reply in exactly two lines. First write one line of the form `Answer: X`, where X is a "
                    "single word or number. " + CONFIDENCE_INSTRUCTION)
# list-then-count: the text model may write the scene down before it answers (the strongest way a
# text model can count), so the comparison is not against a model forced to answer in one word
LIST_INSTRUCTION = ("First list every object in the image, one object per line, each line exactly of the form "
                    "`size color material shape` (for example `large red metal truck`) and nothing else. Then, "
                    "without any explanation, write one line of the form `Answer: X`, where X is a single word "
                    "or number. " + CONFIDENCE_INSTRUCTION)
ANSWER_LINE = re.compile(r"^\**\s*(final answer|answer)\s*\**\s*[:\-]", re.I | re.M)
# program-supervised text baseline: the same question-side supervision the program head gets, as text
PROGRAM_INSTRUCTION = ("First write one line of the form `Program: f1 f2 ...` giving, in order, the functions that "
                       "answer the question. Then write one line of the form `Answer: X`, where X is a single word "
                       "or number.")
PROGRAM_LINE = re.compile(r"^\s*Program:\s*(.*?)\s*$", re.I | re.M)


PROGRAM_SEP = "; "                     # program values may hold spaces ("part_of=back wheel")


def program_target(tokens: list[str], answer: str) -> str:
    """The training target of the program-supervised text baseline: reference program, then answer."""
    return f"Program: {PROGRAM_SEP.join(tokens)}\nAnswer: {answer}"


def program_prefix(reply: str) -> str:
    """The assistant prefix the answer is scored after: the reply's program line, then ``Answer:``;
    without a program line the answer is scored directly."""
    match = PROGRAM_LINE.search(reply)
    return (f"Program: {match.group(1)}\n" if match else "") + "Answer:"


def program_agreement(reply: str, reference: list[str]) -> bool:
    """ANALYSIS ONLY: does the written program equal the reference program token for token."""
    match = PROGRAM_LINE.search(reply)
    return bool(match) and match.group(1).split(PROGRAM_SEP) == reference


def with_prefixes(inputs: dict, prefix_ids: list[list[int]], pad_id: int) -> dict:
    """Append per-row assistant token ids to a left-padded batch and re-pad on the left, so the
    scored continuation follows each row's own prefix."""
    ids, mask, types = inputs["input_ids"], inputs["attention_mask"], inputs["mm_token_type_ids"]
    rows = []
    for i, prefix in enumerate(prefix_ids):
        keep = mask[i].bool()
        extra = torch.tensor(prefix, dtype=ids.dtype, device=ids.device)
        rows.append((torch.cat([ids[i][keep], extra]), torch.cat([types[i][keep], torch.zeros_like(extra)])))
    T = max(len(r[0]) for r in rows)
    out = dict(inputs)
    out["input_ids"] = torch.full((len(rows), T), pad_id, dtype=ids.dtype, device=ids.device)
    out["attention_mask"] = torch.zeros(len(rows), T, dtype=mask.dtype, device=ids.device)
    out["mm_token_type_ids"] = torch.zeros(len(rows), T, dtype=types.dtype, device=ids.device)
    for i, (r_ids, r_types) in enumerate(rows):
        out["input_ids"][i, T - len(r_ids):] = r_ids
        out["attention_mask"][i, T - len(r_ids):] = 1
        out["mm_token_type_ids"][i, T - len(r_ids):] = r_types
    return out


@lru_cache(maxsize=None)
def _continuations(tokenizer, leading_space: bool = False) -> tuple[Tensor, Tensor, Tensor]:
    """Token ids ``[A, L]`` of every answer variant ending in ``<|im_end|>``, lengths ``[A]``,
    and the answer each variant belongs to ``[A]``. After an assistant prefix such as
    ``Answer:`` the answer is written with a leading space, which is its own token."""
    seqs, owner = [], []
    for index, answer in enumerate(ANSWER_VOCAB):
        for variant in dict.fromkeys([answer, answer.capitalize()]):
            text = f" {variant}" if leading_space else variant
            seqs.append(tokenizer.encode(text, add_special_tokens=False) + [IM_END_ID])
            owner.append(index)
    L = max(map(len, seqs))
    tokens = torch.full((len(seqs), L), IM_END_ID, dtype=torch.long)
    for i, s in enumerate(seqs):
        tokens[i, :len(s)] = torch.tensor(s)
    return tokens, torch.tensor(list(map(len, seqs))), torch.tensor(owner)


@torch.no_grad()
def score_closed_vocab(model, processor, images, questions, device, instruction: str = ANSWER_INSTRUCTION,
                       prefixes: list[str] | None = None) -> Tensor:
    """``[B, 46]`` log-probabilities over the answer vocabulary (variants of one answer pooled).
    ``prefixes`` are per-row assistant texts the answer is scored after (a written program)."""
    score = variant_scores(model, processor, images, questions, device, instruction, prefixes)
    owner = _continuations(processor.tokenizer, prefixes is not None)[2].to(device)
    total = torch.stack([torch.logsumexp(score[:, owner == i], -1) for i in range(len(ANSWER_VOCAB))], 1)
    return total.log_softmax(-1)


@torch.no_grad()
def variant_scores(model, processor, images, questions, device, instruction: str = ANSWER_INSTRUCTION,
                   prefixes: list[str] | None = None) -> Tensor:
    """``[B, A]`` log-probability of each answer variant (and its ``<|im_end|>``) as the reply."""
    inputs = chat(processor, images, [f"{q}\n{instruction}" for q in questions],
                  generation=True, device=device)
    if prefixes is not None:
        tok = processor.tokenizer
        inputs = with_prefixes(inputs, [tok.encode(p, add_special_tokens=False) for p in prefixes], tok.pad_token_id)
    return continuation_scores(model, processor.tokenizer, inputs, leading_space=prefixes is not None)


@torch.no_grad()
def continuation_scores(model, tokenizer, inputs, leading_space: bool = False) -> Tensor:
    """Answer-variant likelihoods from either a text or an image/text prompt."""
    device = inputs['input_ids'].device
    out = model(**inputs, use_cache=True, logits_to_keep=1)
    cache = out.past_key_values
    tokens, lengths, _ = (t.to(device) for t in _continuations(tokenizer, leading_space))
    A, L = tokens.shape
    B = inputs["input_ids"].shape[0]
    score = out.logits[:, -1].float().log_softmax(-1)[:, tokens[:, 0]]                  # [B, A]
    if 'image_grid_thw' in inputs:
        positions, _ = inner_model(model).get_rope_index(
            inputs["input_ids"], inputs["mm_token_type_ids"], image_grid_thw=inputs["image_grid_thw"],
            attention_mask=inputs["attention_mask"])
        start = positions[0, :, -1] + 1
    else:
        start = inputs['attention_mask'].sum(-1)
    cache.reorder_cache(torch.arange(B, device=device).repeat_interleave(A))
    mask = inputs["attention_mask"].repeat_interleave(A, 0)
    for step in range(L - 1):
        mask = torch.cat([mask, mask.new_ones(B * A, 1)], 1)
        pos = (start.repeat_interleave(A) + step).view(1, B * A, 1).expand(3, -1, -1)
        step_out = model(input_ids=tokens[:, step].repeat(B)[:, None], attention_mask=mask,
                         position_ids=pos, past_key_values=cache, use_cache=True)
        logp = step_out.logits[:, -1].float().log_softmax(-1)
        nxt = logp.gather(1, tokens[:, step + 1].repeat(B)[:, None]).view(B, A)
        score = score + torch.where(step + 1 < lengths, nxt, 0.0)
    return score


@torch.no_grad()
def generate_free(model, processor, images, questions, device, max_new_tokens: int = 48,
                  instruction: str = FREE_INSTRUCTION, force_answer: bool = False) -> list[str]:
    """Free replies. With ``force_answer`` a reply that ran out of budget before its ``Answer:`` line
    is continued from ``<reply>\nAnswer:`` for a few tokens, so the budget cuts reasoning, not the
    answer (a list-then-answer reply can run long)."""
    inputs = chat(processor, images, [f"{q}\n{instruction}" for q in questions],
                  generation=True, device=device)
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    texts = processor.tokenizer.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    if not force_answer:
        return texts
    for i, text in enumerate(texts):
        if ANSWER_LINE.search(text):
            continue
        texts[i] = text.rstrip() + "\nAnswer:" + forced_continuation(
            model, processor, images[i], f"{questions[i]}\n{instruction}", text.rstrip() + "\nAnswer:", device)
    return texts


@torch.no_grad()
def forced_continuation(model, processor, image, prompt: str, partial: str, device, max_new_tokens: int = 12) -> str:
    """Continue one reply from ``partial`` (appended to the chat prompt as assistant text)."""
    inputs = chat(processor, [image], [prompt], generation=True, device=device)
    extra = torch.tensor([processor.tokenizer.encode(partial, add_special_tokens=False)], device=device)
    full = dict(inputs)
    full["input_ids"] = torch.cat([inputs["input_ids"], extra], 1)
    full["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(extra)], 1)
    full["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"], torch.zeros_like(extra)], 1)
    out = model.generate(**full, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    return processor.tokenizer.decode(out[0, full["input_ids"].shape[1]:], skip_special_tokens=True)


NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten".split())} | {"none": "0", "no one": "0"}
ALIASES = {"grey": "gray", "metallic": "metal", "shiny": "metal", "matte": "rubber", "big": "large",
           "tiny": "small", "dirt bike": "dirtbike", "mini van": "minivan", "bi plane": "biplane",
           "true": "yes", "false": "no"} | {fine: display for fine, display in SHAPE_DISPLAY.items()}


def _vocab(phrase: str) -> int | None:
    phrase = re.sub(r"[^a-z0-9 ]", " ", phrase.lower())
    phrase = " ".join(re.sub(r"\b(the|a|an|it is|there are|there is)\b", " ", phrase).split())
    for candidate in (phrase, NUMBER_WORDS.get(phrase), ALIASES.get(phrase)):
        if candidate is not None and candidate in ANSWER_INDEX:
            return ANSWER_INDEX[candidate]
    return None


def normalize_free_answer(text: str) -> int | None:
    """A free reply -> answer index, or ``None``. Reads, in order: an ``Answer: X`` line, a
    leading yes/no, then any line that is exactly an answer; never a word inside a sentence."""
    lines = [line.strip() for line in text.strip().split("\n") if line.strip()]
    for line in lines:
        match = re.match(r"\**\s*(final answer|answer)\s*\**\s*[:\-]\s*(.+)", line, flags=re.I)
        if match:
            return _vocab(match.group(2))
    if lines:
        lead = re.match(r"(yes|no)\b", lines[0], flags=re.I)
        if lead:
            return ANSWER_INDEX[lead.group(1).lower()]
    for line in lines:
        if not line.lower().startswith("confidence") and (index := _vocab(line)) is not None:
            return index
    return None


def free_answer(text: str) -> tuple[int | None, float | None]:
    return normalize_free_answer(text), parse_confidence(text)


def sft_loss(model, processor, images, questions, answers, device, instruction: str = ANSWER_INSTRUCTION) -> Tensor:
    """Target-text NLL: the target string (the answer, or a program then the answer) then
    ``<|im_end|>`` after the chat prompt."""
    inputs = chat(processor, images, [f"{q}\n{instruction}" for q in questions],
                  generation=True, device=device)
    return target_text_nll(model, processor.tokenizer, inputs, answers)


def target_text_nll(model, tok, inputs, answers, *, per_example: bool = False, end_id: int = IM_END_ID,
                    reduce: bool = True) -> Tensor:
    """Teacher-forced answer text after an encoded prompt, masking target padding.

    Existing image SFT averages target tokens globally. Matched row-budget
    experiments may average each answer's token NLL first with ``per_example``.
    ``end_id`` is the family's end-of-turn token; ``reduce=False`` returns each
    answer's summed NLL ``[B]``, which a closed-vocabulary scorer normalizes over candidates.
    """
    targets = [tok.encode(a, add_special_tokens=False) + [end_id] for a in answers]
    L = max(map(len, targets))
    B = len(targets)
    full = append_completions(inputs, targets, pad_id=tok.pad_token_id)
    extra, extra_mask = full['input_ids'][:, -L:], full['attention_mask'][:, -L:]
    logits = model(**full, use_cache=False, logits_to_keep=L + 1).logits[:, :-1].float()  # predicts extra
    nll = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), extra.reshape(-1),
                                            reduction="none").view(B, L)
    masked = (nll * extra_mask).sum(-1)
    if not reduce:
        return masked
    return (masked / extra_mask.sum(-1)).mean() if per_example else masked.sum() / extra_mask.sum()


__all__ = ["ANSWER_INSTRUCTION", "FREE_INSTRUCTION", "LIST_INSTRUCTION", "PROGRAM_INSTRUCTION", "forced_continuation",
           "free_answer", "program_agreement", "program_prefix", "program_target", "with_prefixes", "generate_free", "normalize_free_answer",
           "score_closed_vocab", "sft_loss", "variant_scores", "continuation_scores", "target_text_nll"]

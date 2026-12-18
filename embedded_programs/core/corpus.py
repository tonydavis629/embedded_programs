"""Corpus-side text bookkeeping shared by both real-word-problem arms.

Two jobs, both derived from the question text alone and both used only to *prepare* data:

  * :func:`template_key` — the identity of a problem shape, for grouping questions that ask
    the same thing of different numbers. GSM-Symbolic instantiates one problem many times.
    That grouping is what turns an answer into process supervision: one program
    shape has to explain every member of the group, which is a constraint the single answer
    per question cannot express.
  * :func:`digit_twin` — the same question with every number replaced. Answer-only training
    rewards any program whose value equals the gold answer, and most real questions admit
    several, so a program that fits *these particular digits* collects credit alongside the
    true one. A twin costs a text-driven read nothing and a digit-driven read everything.

Neither reaches a model. This is corpus preparation like tokenization: keys and twins are
built once when the dataset is constructed, and the forward pass still sees only
``input_ids``. Neither function ever looks at an answer.
"""
from __future__ import annotations

import random
import re

_DIGITS = re.compile(r"\d+")
_NUM_RE = re.compile(r"\d[\d,\.]*")
_NAME_RE = re.compile(r"\b[A-Z][a-z]+\b")


def template_key(question: str, *, blank_names: bool = True) -> str:
    """Identity of the problem shape: the question with numbers (and names) blanked.

    ``blank_names`` suits GSM-Symbolic, whose instantiations vary the cast. Turn it off when
    the names are part of what is being asked.
    """
    q = _NUM_RE.sub("#", question)
    if blank_names:
        q = _NAME_RE.sub("N", q)
    return re.sub(r"\s+", " ", q).strip()


def frame_key_builder(questions, *, min_df: float = 0.02):
    """Grouping key that also survives a varying entity noun -> ``question -> key``.

    :func:`template_key` blanks numbers and names, but GSM-Symbolic instantiates a template
    by varying the *noun* too ("a #-foot whale" / "dolphin" / "shark"), so one template
    splits into many keys and its siblings never meet in a batch. Words rarer than ``min_df``
    of the corpus are the ones that vary; replacing them with a wildcard while keeping word
    order recovers the frame. Measured on ``gsm_symbolic_main``: 2,400 keys -> 882, and the
    largest group is exactly 50, the corpus's instantiations per template.

    Corpus preparation only, like :func:`template_key`: built from question text, never an
    answer, and never reaches the model.
    """
    from collections import Counter

    df = Counter()
    n = 0
    for q in questions:
        n += 1
        df.update(set(re.findall(r"[a-z]+", str(q).lower())))
    frame = {w for w, c in df.items() if c / max(n, 1) >= min_df}

    def key(question: str) -> str:
        # same normalisation as template_key (numbers, names), then wildcard the words that
        # vary between instantiations. Numbers keep their own symbol so a blanked number is
        # never confused with a blanked noun.
        q = _NAME_RE.sub("N", _NUM_RE.sub("#", str(question)))
        toks = re.findall(r"[A-Za-z]+|#", q)
        return " ".join(t if t in ("#", "N") or t.lower() in frame else "*" for t in toks)

    return key


def digit_twin(text: str, rng: random.Random) -> str:
    """Replace every digit run with a different run of the same length.

    Same length keeps the tokenization, the number count, and the reading order aligned, so
    slot ``i`` refers to the same quantity in both copies — which is what makes comparing
    the two program posteriors meaningful. Callers must still verify the count, because a
    tokenizer is free to split ``1999`` and ``2731`` differently."""

    def sub(m: re.Match) -> str:
        old = m.group(0)
        # a zero-padded run like "007" keeps its padding; every other run keeps a nonzero
        # lead, so no twin turns "12" into "02" and shifts how the extractor reads it
        first = "0" if old[0] == "0" and len(old) > 1 else str(rng.randint(1, 9))
        new = first + "".join(str(rng.randint(0, 9)) for _ in old[1:])
        if new == old:                                   # never hand back the original
            new = new[:-1] + str((int(new[-1]) + 1) % 10)
        return new

    return _DIGITS.sub(sub, text)


__all__ = ["digit_twin", "frame_key_builder", "template_key"]

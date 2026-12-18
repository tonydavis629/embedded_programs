"""One accounting protocol for all study methods; no model or answer-key access."""
from __future__ import annotations

import random
import math
from dataclasses import dataclass, field


def update_lr_scale(step, schedule):
    """A deterministic update schedule, including when resuming a saved step."""
    warmup = schedule['warmup_steps']
    if step < warmup:
        return (step + 1) / warmup
    if schedule['kind'] == 'warmup':
        return 1.
    if schedule['kind'] != 'warmup_cosine':
        raise ValueError('unknown update learning-rate schedule')
    progress = min(1., (step - warmup) / max(1, schedule['total_updates'] - warmup))
    return .5 * (1 + math.cos(math.pi * progress))


def eligible_checkpoint(checkpoints: list[dict], ceiling: float) -> dict | None:
    """Latest weights whose measured upstream/loading/training cost fits the ceiling."""
    choices = [c for c in checkpoints if c["seconds"] <= ceiling]
    return max(choices, key=lambda c: c["seconds"]) if choices else None


def verify_resume(ledger: dict, *, checkpoint_step: int):
    """Fail visibly when a crashed job cannot support an exact budget/data claim.

    Graceful pauses save their last update. A hard crash may leave unmeasured partial
    work or completed updates without weights; restarting that as if free is unfair.
    Such attempts remain recorded failures and need a distinct replacement run.
    """
    if ledger.get("active_operation"):
        raise ValueError("unmeasured interrupted work; preserve this failed attempt and use a new run")
    if ledger["step"] != checkpoint_step:
        raise ValueError("uncheckpointed updates; cannot resume with an exact common data stream")


def supervision_record(cfg: dict) -> dict:
    """Label direct and inherited supervision, refusing undeclared program training.

    An answer-only loss on top of a supervised parser is a program-supervised system.
    Unknown checkpoint provenance must be resolved before such a system can be labeled.
    """
    method, declared = cfg["method"], cfg["supervision"]
    program = declared["program"]
    if method not in {"SPACE", "GRPO", "SFT"}:
        raise ValueError(f"unknown study method: {method}")
    if method == "SFT" and (declared["answers"] or program == "none"):
        raise ValueError("study SFT requires argument supervision and no answer-token supervision")
    if method == "GRPO" and (not declared["answers"] or program != "none"):
        raise ValueError("study GRPO requires answer rewards and no program supervision")
    if program not in {"none", "direct", "answer_derived"}:
        raise ValueError(f"unknown program supervision: {program}")
    inherited = declared.get("inherited", [])
    for source in inherited:
        if source.get("program") not in {"none", "direct", "answer_derived"} or not source.get("source"):
            raise ValueError(f"checkpoint supervision provenance is missing: {source}")
    recorded = {s["checkpoint"] for s in inherited}
    for key in ("program_head", "init_part_head", "init_from", "adapter"):
        if cfg.get(key) and str(cfg[key]) not in recorded:
            raise ValueError(f"unrecorded task checkpoint: {key}={cfg[key]}")
    if program == "none" and any(cfg.get(k, 0) for k in ("w_fiber", "w_op", "w_ptr", "w_program", "scaffold_frac")):
        raise ValueError("program loss enabled despite program supervision: none")
    if program != "none" and not declared.get("program_sources"):
        raise ValueError("program supervision needs its training source")
    upstream = any(s["program"] != "none" for s in inherited)
    supervised = program != "none" or upstream
    if method == "SPACE":
        if supervised:
            label = "SPACE (program-supervised" + ("; inherited" if upstream else "") + ")"
            if cfg.get('task') == 'superclevr' and not upstream:
                label = "SPACE, program-supervised"
        elif declared["answers"]:
            label = "SPACE (answer-only; no program supervision)"
        else:
            label = "SPACE (no task supervision)"
    else:
        label = "SFT (arguments)" if method == "SFT" else "GRPO (answer reward)"
    return {"method": method, "label": label, "answer_supervised": declared["answers"],
            "program_supervised": supervised, "direct_program_supervision": program,
            "program_sources": declared.get("program_sources", []), "inherited": inherited}


class ExampleStream:
    """A fixed shuffled question stream independent of batch size, with exact resumption."""

    def __init__(self, size: int, seed: int, seen: int = 0, orders=None):
        if size <= 0:
            raise ValueError("training manifest is empty")
        self.size, self.seed, self.seen = size, seed, seen
        if orders is not None and any(sorted(order) != list(range(size)) for order in orders):
            raise ValueError('each prescribed epoch must be a permutation of the training pool')
        self.orders = orders
        self.epoch, self.order = -1, []

    def take(self, n: int) -> list[int]:
        if self.orders is not None and self.seen + n > self.size * len(self.orders):
            raise ValueError('prescribed training stream exhausted')
        indices = []
        while n:
            epoch, offset = divmod(self.seen, self.size)
            if epoch != self.epoch:
                self.epoch, self.order = epoch, list(range(self.size))
                if self.orders is None:
                    random.Random(self.seed + epoch).shuffle(self.order)
                else:
                    self.order = self.orders[epoch]
            count = min(n, self.size - offset)
            indices.extend(self.order[offset:offset + count])
            self.seen += count
            n -= count
        return indices


@dataclass
class Budget:
    """Actual allocated training seconds, question presentations and backbone tokens.

    Upstream learned stages/cache construction enter as initial_seconds. Validation and
    final inference are logged separately by the runner. Checkpoint names indicate the
    threshold crossed; their records retain the actual (possibly overshooting) cost.
    """

    cap_seconds: float
    initial_seconds: float = 0.0
    data_marks: list[int] = field(default_factory=lambda: [512 * 2 ** i for i in range(8)])
    clock_marks: list[float] = field(default_factory=list)
    seconds: float = 0.0
    examples: int = 0
    tokens: int = 0
    emitted: list[str] = field(default_factory=list)

    def advance(self, *, seconds: float, examples: int, tokens: int) -> list[str]:
        self.seconds += seconds
        self.examples += examples
        self.tokens += tokens
        reached = [f"data_{n}" for n in self.data_marks if self.examples >= n]
        reached += [f"clock_{s:g}s" for s in self.clock_marks
                    if self.seconds + self.initial_seconds >= s]
        reached += [f"compute_{p}" for p in (25, 50, 75, 100)
                    if self.seconds + self.initial_seconds >= self.cap_seconds * p / 100]
        fresh = [name for name in reached if name not in self.emitted]
        self.emitted.extend(fresh)
        return fresh

    @property
    def exhausted(self) -> bool:
        return self.seconds + self.initial_seconds >= self.cap_seconds

    def state(self) -> dict:
        return vars(self).copy()

    @classmethod
    def from_state(cls, state: dict) -> Budget:
        return cls(**state)

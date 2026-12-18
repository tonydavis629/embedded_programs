"""LLM edge readers for CLUTRR, with a shared learned interface to the fixed executor."""
from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from torch import nn

from embedded_programs.clutrr.algebra import (
    EDGE_RELATIONS, GENDERS, STATED_RELATIONS, TARGET_RELATIONS, KinshipAlgebra,
)
from embedded_programs.clutrr.data import KinshipRow, swap_names
from embedded_programs.clutrr.program import KinshipExecutor
from embedded_programs.core.lm_family import MODEL_PATHS, apply_lora, load_causal_lm, text_decoder
from embedded_programs.core.policy_gradient import predictable_advantages

READERS = ("label", "roles")


@dataclass
class EdgeReading:
    """Per-edge label beliefs ``[N, 14]`` plus, for the roles reader, the part beliefs they are
    composed from: ``dir`` ``[N, 2]``, ``gender`` ``[N, 2]``, ``stated`` ``[N, 16]``."""

    beliefs: torch.Tensor
    parts: dict[str, torch.Tensor] = field(default_factory=dict)


class EdgeHeads(nn.Module):
    """Edge-label beliefs from one feature vector per edge.

    ``reader="label"`` predicts the edge label (relation of tail to head) with one linear head.
    ``reader="roles"`` predicts three coordinates of the sentence reading, direction (does the
    sentence state the tail as the head's relative, or the head as the tail's), the stated
    relation word, and the tail's gender, and composes them into the label through the fixed
    ``sentence_table`` of the algebra. The role coordinates are what the name-swap contrast
    constrains; the label reader has no such coordinates.
    """

    def __init__(self, in_dim: int, reader: str = "label"):
        super().__init__()
        if reader not in READERS:
            raise ValueError(f"unknown reader {reader}")
        self.reader = reader
        if reader == "label":
            self.label = nn.Linear(in_dim, len(EDGE_RELATIONS))
        else:
            self.dir = nn.Linear(in_dim, 2)
            self.gender = nn.Linear(in_dim, len(GENDERS))
            self.stated = nn.Linear(in_dim, len(STATED_RELATIONS))
            self.register_buffer("sentence_table", KinshipAlgebra().sentence_table())

    def forward(self, features: torch.Tensor) -> EdgeReading:
        if self.reader == "label":
            return EdgeReading(self.label(features).softmax(-1))
        parts = {name: getattr(self, name)(features).softmax(-1) for name in ("dir", "gender", "stated")}
        beliefs = torch.einsum("nd,ng,ns,dgsl->nl", parts["dir"], parts["gender"], parts["stated"],
                               self.sentence_table.to(features.dtype))
        # Readings with no edge label (forward niece, reversed aunt) carry no mass; renormalize.
        return EdgeReading(beliefs / beliefs.sum(-1, keepdim=True).clamp_min(1e-12), parts)


class LMKinshipModel(nn.Module):
    """LLM trunk with LoRA on layers below ``read_layer``; the prompt is the sentence followed
    by the query as a cloze (``... Question: Nicholas is Lillian's``) and the last token's hidden
    state at ``read_layer`` feeds a 256-dim bottleneck and the shared edge and answer heads."""

    def __init__(self, trunk: nn.Module, tokenizer, read_layer: int, hidden_size: int,
                 reader: str = "label", bottleneck: int = 256):
        super().__init__()
        self.trunk = trunk
        self.tokenizer = tokenizer
        self.read_layer = read_layer
        self.project = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, bottleneck),
                                     nn.GELU(), nn.LayerNorm(bottleneck))
        self.heads = nn.ModuleDict({"edge": EdgeHeads(bottleneck, reader),
                                    "flat": nn.Linear(bottleneck, len(TARGET_RELATIONS))})

    @classmethod
    def from_pretrained(cls, path_or_family="qwen", reader: str = "label", read_layer: int = 18,
                        lora_rank: int = 16, lora_alpha: int = 32,
                        device="cuda:0") -> "LMKinshipModel":
        trunk, tokenizer = load_causal_lm(path_or_family, device=device, padding_side="right")
        hidden = text_decoder(trunk).config.hidden_size
        trunk = apply_lora(trunk, rank=lora_rank, alpha=lora_alpha, dropout=0.05,
                           layers=range(read_layer))
        return cls(trunk, tokenizer, read_layer, hidden, reader)

    def encode(self, pairs: list[tuple[str, str]], max_length: int) -> dict[str, torch.Tensor]:
        prompts = [f"{sentence}\nQuestion: {query}" for query, sentence in pairs]
        tokens = self.tokenizer(prompts, padding=True, truncation=True, max_length=max_length,
                                return_tensors="pt")
        return {"input_ids": tokens["input_ids"], "attention_mask": tokens["attention_mask"]}

    def _features(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        from embedded_programs.sat.reader.extractor import forward_read_layer

        hidden = forward_read_layer(self.trunk, input_ids, attention_mask, self.read_layer)
        last = attention_mask.sum(1) - 1
        return self.project(hidden[torch.arange(len(last), device=hidden.device), last].float())

    def read_edges(self, **tokens) -> EdgeReading:
        return self.heads["edge"](self._features(**tokens))

    def flat_logits(self, **tokens) -> torch.Tensor:
        return self.heads["flat"](self._features(**tokens))


def _kl(p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    return (p * (torch.log(p + 1e-12) - torch.log(q + 1e-12))).sum(-1)


def contrast_loss(reading: EdgeReading, swapped: EdgeReading) -> torch.Tensor:
    """Name-swap contrast, answer-free. ``swapped`` reads the same sentences with the two query
    names exchanged. Sensitivity: its direction belief must equal the original's flipped.
    Invariance: its stated-relation belief must not move. A reader that ignores the names fails
    the first (its direction cannot flip); one that stores a pattern per name pair fails the
    second. Either term alone has a trivial solution; both together are role-filler binding."""
    sensitivity = _kl(swapped.parts["dir"], reading.parts["dir"].flip(-1))
    invariance = _kl(swapped.parts["stated"], reading.parts["stated"])
    return (sensitivity + invariance).mean()


def build_model(cfg):
    """The trunk named by ``cfg["backbone"]``; both expose ``encode``/``read_edges``/``flat_logits``."""
    return LMKinshipModel.from_pretrained(
        MODEL_PATHS[cfg["backbone"]], reader=cfg["reader"], read_layer=cfg["read_layer"],
        lora_rank=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], device=cfg["device"])


def _encode(model, pairs: list[tuple[str, str]], max_length: int, device):
    return {key: value.to(device) for key, value in model.encode(pairs, max_length).items()}


def edge_readings(model, rows: list[KinshipRow], cfg, device, swap: bool = False, *, stats=None):
    """Read every path edge of ``rows``; ``swap`` exchanges the two query names in each sentence
    (the query segment is unchanged), the contrast twin of the same reading."""
    pairs = []
    for row in rows:
        for (query, sentence), (head, tail) in zip(row.edge_inputs(cfg["markers"]), row.edge_pairs):
            pairs.append((query, swap_names(sentence, head, tail) if swap else sentence))
    lengths = torch.tensor([row.length for row in rows], device=device)
    tokens = _encode(model, pairs, cfg["max_edge_length"], device)
    if stats is not None:
        stats.update(prompt_tokens=int(tokens['attention_mask'].sum()), reader_sequences=len(pairs))
    reading = model.read_edges(**tokens)
    padded = torch.nn.utils.rnn.pad_sequence(reading.beliefs.split(lengths.tolist()), batch_first=True)
    return padded, lengths, reading


def flat_logits(model, rows: list[KinshipRow], cfg, device):
    pairs = [row.flat_input(cfg["markers"]) for row in rows]
    return model.flat_logits(**_encode(model, pairs, cfg["max_story_length"], device))


def sample_edge_labelings(beliefs: torch.Tensor, lengths: torch.Tensor, samples: int,
                          executor: KinshipExecutor):
    """Sample complete edge-coordinate assignments; execution stays non-differentiable."""
    batch, max_length = beliefs.shape[:2]
    labels = torch.zeros(batch, samples, max_length, dtype=torch.long, device=beliefs.device)
    log_probability = beliefs.new_zeros(batch, samples)
    for i, length in enumerate(lengths.tolist()):
        draws = torch.multinomial(beliefs[i, :length], samples, replacement=True).T
        labels[i, :, :length] = draws
        chosen = beliefs[i, :length].unsqueeze(0).expand(samples, -1, -1)
        log_probability[i] = torch.log(chosen.gather(2, draws.unsqueeze(-1)).squeeze(-1) + 1e-12).sum(-1)
    flat_labels = labels.flatten(0, 1)
    flat_lengths = lengths[:, None].expand(-1, samples).reshape(-1)
    answers = executor.hard_argmax(flat_labels, flat_lengths).view(batch, samples)
    return answers, log_probability


def loss_for(arm, model, rows, cfg, algebra, executor, device):
    """Returns the loss, logged extras, and the cost of this step: executor calls (one soft
    CKY per row, or one hard execution per sampled labeling) and reader passes (edges read)."""
    if arm == "flat":
        logits = flat_logits(model, rows, cfg, device)
        target = torch.tensor([TARGET_RELATIONS.index(row.target) for row in rows], device=device)
        loss = F.cross_entropy(logits, target)
        return loss, {"cross_entropy": loss.item()}, {"executor_calls": 0, "reader_passes": len(rows)}

    beliefs, lengths, reading = edge_readings(model, rows, cfg, device)
    edges = int(lengths.sum())
    cost = {"executor_calls": 0, "reader_passes": edges}
    if arm == "factored_oracle":
        labels = torch.tensor([algebra.edge_index[label]
                               for row in rows for label in row.edge_relations], device=device)
        loss = -torch.log(reading.beliefs.gather(1, labels[:, None]) + 1e-12).mean()
        extras = {"edge_nll": loss.item()}
    elif arm == "factored_answer":
        target = torch.tensor([algebra.index[row.target] for row in rows], device=device)
        # Spreading knobs (default off): a uniform floor mixed into the beliefs the executor sees
        # during training, and an entropy bonus on the edge beliefs themselves.
        floor = cfg.get("belief_floor", 0.)
        # ``train_reduce="max"`` trains on each answer's best legal reading only (legal-MAP control).
        answers = executor((1 - floor) * beliefs + floor / beliefs.shape[-1], lengths,
                           reduce=cfg.get("train_reduce", "sum"))
        loss = -torch.log(answers.gather(1, target[:, None]) + 1e-12).mean()
        extras = {"answer_nll": loss.item()}
        if cfg.get("edge_entropy_weight", 0.):
            mask = torch.arange(beliefs.shape[1], device=device)[None] < lengths[:, None]
            entropy = -(beliefs * torch.log(beliefs + 1e-12)).sum(-1)[mask].mean()
            loss = loss - cfg["edge_entropy_weight"] * entropy
            extras["edge_entropy"] = entropy.item()
        cost["executor_calls"] = len(rows)
    else:
        target = torch.tensor([algebra.index[row.target] for row in rows], device=device)
        sampled_answers, log_probability = sample_edge_labelings(
            beliefs, lengths, cfg["reinforce_samples"], executor)
        reward = (sampled_answers == target[:, None]).float()
        advantage = predictable_advantages(reward, baseline=cfg.get("baseline", "mean_center"))
        mask = torch.arange(beliefs.shape[1], device=device)[None] < lengths[:, None]
        entropy = -(beliefs * torch.log(beliefs + 1e-12)).sum(-1)[mask].mean()
        loss = -(advantage.detach() * log_probability).mean() - cfg["entropy_bonus"] * entropy
        # Groups whose samples all get the same reward carry no policy-gradient signal.
        uniform = (reward == reward[:, :1]).all(-1).float().mean().item()
        extras = {"reward": reward.mean().item(), "entropy": entropy.item(), "uniform_groups": uniform}
        cost["executor_calls"] = len(rows) * cfg["reinforce_samples"]

    if cfg["contrast_weight"]:
        _, _, swapped = edge_readings(model, rows, cfg, device, swap=True)
        contrast = contrast_loss(reading, swapped)
        loss = loss + cfg["contrast_weight"] * contrast
        extras["contrast"] = contrast.item()
        cost["reader_passes"] += edges
    return loss, extras, cost

"""Training inputs and losses for the parallel coordinate extractor: config, span preparation,
span-pooled forward and the soft-coreference auxiliary."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from embedded_programs.core.lm_family import ScratchpadGenerationConfig, _apply_chat_template
from embedded_programs.sat.program.coord_interpreter import _COORD_BASE
from embedded_programs.sat.reader.generation import sat_cot_messages
from embedded_programs.sat.reader.scratchpad import parse_readable_atoms, sat_problem_text
from embedded_programs.sat.reader.extractor import (
    clause_to_target,
    condition_spans,
    forward_read_layer,
)
from embedded_programs.sat.reader.soft_coref import (
    coref_consistency_loss,
    joint_coref_consistency_loss,
)


@dataclass
class ExtractorConfig:
    train_data: str
    output_dir: str
    base_model_name_or_path: str = "models/gemma4_e4b_it"
    model_family: str = "gemma"
    eval_data: str = "data/length_gen/20260601_probe_coref_pc2.jsonl"
    iid_lengths: tuple = (20, 35, 50)
    ood_lengths: tuple = (65, 80, 100)
    device: str = "cuda:0"
    read_layer: int = 17
    max_seq_len: int = 3600
    epochs: int = 4
    max_steps: int = 0            # >0 caps optimizer steps (converges ~900); 0 = full epochs
    batch_size: int = 4
    grad_accum: int = 2
    empty_cache_every: int = 20   # reclaim cached CUDA blocks (variable-length batches fragment)
    lr_lora: float = 2e-4
    lr_head: float = 2e-3
    w_coref: float = 0.0          # >0 adds the soft-coreference-consistency aux (distribution-level)
    weight_decay: float = 1e-4
    max_grad_norm: float = 1.0
    warmup_steps: int = 20
    head_hidden: int = 512
    head_type: str = "factorized"   # "factorized" (3 axis softmaxes) | "joint" (one softmax over C0*C1*C2 keys)
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    eval_every: int = 150
    max_eval_per_len: int = 40
    seed: int = 20260602
    local_files_only: bool = True


def _gen_cfg(cfg: ExtractorConfig) -> ScratchpadGenerationConfig:
    return ScratchpadGenerationConfig(
        model_name_or_path=cfg.base_model_name_or_path, base_model_name_or_path=None,
        device=cfg.device, local_files_only=cfg.local_files_only, max_new_tokens=8,
        do_sample=False, enable_thinking=False)


def prepare(rows, tok, gen_cfg, max_seq_len):
    """Tokenize each problem; record per-condition token spans + clause targets."""
    out, dropped = [], 0
    for r in rows:
        chat = _apply_chat_template(tok, sat_cot_messages(sat_problem_text(r), grammar="coord"), gen_cfg)
        enc = tok(chat, add_special_tokens=False, return_offsets_mapping=True)
        ids = enc["input_ids"]
        if len(ids) > max_seq_len:
            dropped += 1
            continue
        conditions = [str(c) for c in r["raw"]["conditions"]]
        clauses = parse_readable_atoms(r["raw"]["readable"])
        spans = condition_spans(chat, conditions, enc["offset_mapping"])
        if any(s < 0 or e < 0 for s, e in spans) or len(clauses) != len(conditions):
            dropped += 1
            continue
        out.append({"ids": ids, "spans": spans, "C": len(conditions),
                    "id": r.get("id"),                  # record id for the unified cross-system harness
                    "sat": bool(r.get("satisfiable")), "gold": clauses,
                    "problem": sat_problem_text(r),     # NL problem (the grounded-speaker SPEAK user msg)
                    "tgt": torch.stack([clause_to_target(cl) for cl in clauses])})
    print(f"  prepared {len(out)} problems ({dropped} dropped)", flush=True)
    return out


def _gather_spans(H, items, device):
    """LM hidden states [B,T,Hd] + per-condition spans -> [N,Smax,Hd] float span batch + mask."""
    triples = [(b, s, e) for b, it in enumerate(items) for (s, e) in it["spans"]]
    smax = max(e - s + 1 for _, s, e in triples)
    N, Hd = len(triples), H.shape[-1]
    span = H.new_zeros(N, smax, Hd)
    mask = torch.zeros(N, smax, dtype=torch.bool, device=device)
    for n, (b, s, e) in enumerate(triples):
        span[n, : e - s + 1] = H[b, s : e + 1]
        mask[n, : e - s + 1] = True
    return span.float(), mask


def _forward_spans(model, head, items, layer, device, pad_id):
    """Early-exit forward to the read layer, span-pool each condition, return (logits, targets)."""
    T = max(len(it["ids"]) for it in items)
    input_ids = torch.full((len(items), T), pad_id, dtype=torch.long)
    attn = torch.zeros((len(items), T), dtype=torch.long)
    for b, it in enumerate(items):
        n = len(it["ids"])
        input_ids[b, :n] = torch.tensor(it["ids"])
        attn[b, :n] = 1
    H = forward_read_layer(model, input_ids.to(device), attn.to(device), layer)   # [B,T,Hd], grad
    span, mask = _gather_spans(H, items, device)
    out = head(span, mask)
    tgt = torch.cat([it["tgt"] for it in items], dim=0).to(device)
    return out, tgt


def _coref_loss(out, batch, device, *, joint=False):
    """Distribution-level coreference aux: per problem, pull the head's soft key overlap
    toward the gold variable partition. Conditions are concatenated in ``out``; slice each
    problem's block and read its gold keys/active mask from the slot-aligned gold target.
    ``joint`` switches to the single-Gram overlap on the joint key head."""
    cb = _COORD_BASE
    K = (out["key"] if joint else out["c0"]).shape[1]
    losses, off = [], 0
    for it in batch:
        C = it["C"]
        sl = slice(off, off + C)
        off += C
        A = C * K
        tg = it["tgt"].to(device)                                  # [C,K,5] = active,sign,c0,c1,c2
        present = (tg[..., 0] > 0).reshape(1, A)
        key = ((tg[..., 2] * cb + tg[..., 3]) * cb + tg[..., 4]).reshape(1, A)
        if joint:
            qkey = F.softmax(out["key"][sl], -1).reshape(1, A, -1)
            losses.append(joint_coref_consistency_loss(qkey, key, present))
        else:
            qc0 = F.softmax(out["c0"][sl], -1).reshape(1, A, -1)
            qc1 = F.softmax(out["c1"][sl], -1).reshape(1, A, -1)
            qc2 = F.softmax(out["c2"][sl], -1).reshape(1, A, -1)
            losses.append(coref_consistency_loss(qc0, qc1, qc2, key, present))
    return torch.stack(losses).mean()

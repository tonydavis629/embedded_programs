"""Build the parallel arithmetic reader: config, LoRA backbone, solver head, optimizer, forward pass."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path

import torch

from embedded_programs.gsm8k.reader.solver_head import ParallelSolverHead
from embedded_programs.core.lm_family import (
    apply_lora, is_ple, load_causal_lm, qwen35_4b_model_path, text_decoder, truncate_layers,
)


@dataclass
class ParallelSftConfig:
    train_jsonl: str
    output_dir: str
    model_name_or_path: str = qwen35_4b_model_path()
    tokenizer_name_or_path: str | None = None
    model: str = "qwen"
    device: str = "cuda:0"
    local_files_only: bool = True
    layer: int = 18
    max_operands: int = 7
    max_ops: int = 6
    top_k: int = 8
    k_in: int | None = None      # operand cross-product width (None -> top_k). Raise for the
                                 # answer-only arm to marginalize past the top-K pruning barrier.
    d_op: int = 1024
    attn_dim: int = 256
    n_ops: int = 6
    latent_per_step: int = 1     # in-pass latent program-step tokens per step
    depth_invariant: bool = False  # shared params + sinusoidal positions (length extrapolation)
    randomized_pe: bool = False  # Ruoss randomized positional encodings (decorrelate step idx from position)
    pe_max_pos: int = 32         # range to sample randomized step/slot positions from
    content_only_keys: bool = False  # drop positional slot PE -> pure content addressing
    joint_binding: bool = False  # soft mutual-exclusion over leaf slots (each leaf consumed ~once)
    joint_iters: int = 3         # leaf-capacity coupling iterations
    value_grounded: bool = False # interleaved reader: scratch keys carry the slot's live value
                                 # (grounds the intermediate read for answer-only; skips joint_binding)
    neural_value_reader: bool = False  # learned operand-value read (no deterministic digit parser)
    # Implicit scaling-word operands ("double"/"half"): the ImplicitOperandReader reads the implied
    # magnitude from the prompt; the binding head picks x vs / from program supervision. >0 enables
    # the reader (n leaf slots); `word_operand_count` synthetic word-problems are mixed into training.
    implicit_operands: int = 0
    # Fixed-value leaves the question never wrote (percent's 100, halves' 2). They take the
    # leaf slots after the extractor's numbers, so the text budget is max_operands - len.
    constants: list | None = None
    flat_inventory: str | None = None   # JSON inventory -> flat whole-program head (reach control)
    word_operand_count: int = 0
    word_operand_two_step_prob: float = 0.4  # fraction that are (X +/- Y) then modifier
    word_operand_heldout: bool = False       # train on held-out-phrase split (eval = unseen wordings)
    w_implicit: float = 1.0                  # implicit reader presence+magnitude loss weight
    truncate: bool = True        # keep only `layer` blocks (False -> full depth)
    balance_targets: dict | None = None  # {num_ops: count} depth-balanced sampling
    deep_jsonl: list | None = None       # extra train files (e.g. v11.2 deep n5-n8)
    augment_factor: int = 0              # value-variants per record (cheap data multiplier)
    augment_scale_choices: list | None = None  # leaf-value scale set (None -> (1,2,3,4))
    surface_forms: list | None = None    # number-format surfaces for augmented variants (e.g. comma_digits, compact_sci)
    limit_train: int | None = 20000
    epochs: int = 1
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    head_learning_rate: float = 2e-3
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    warmup_steps: int = 50
    max_steps: int | None = None
    lora_rank: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    w_ans: float = 1.0
    w_op: float = 0.5
    w_ptr: float = 0.5
    w_val: float = 1.0           # value-reader digit/sign/exp CE weight (when neural_value_reader)
    # Supervision-fraction arms: keep the op/pointer scaffold on this fraction of records
    # (deterministic per-record bit, stratified by n_ops, augment variants inherit).
    # The answer term always sees 100% of rows.
    scaffold_frac: float = 1.0
    scaffold_seed: int = 0
    # Self-scaffolding EM: precomputed answer-fiber cache (build_fiber_cache.py). When set,
    # every item carries its base record's fiber programs and `w_fiber` weights the MML
    # M-step over them (−log Σ_v P(z_v|x)); rows with an empty fiber (deep search misses)
    # still get the answer-marginal term. Human program labels remain governed by
    # scaffold_frac — fiber supervision is derived from answers only.
    fiber_cache: str | None = None
    w_fiber: float = 0.0
    fiber_v_cap: int = 16
    # Sort the fiber by text-order alignment of leaf consumption before the cap (prompt-visible
    # slot indices only): tests whether searched-program supervision needs the CONVENTION human
    # labels carry (program order ~ narrated order), not just value-correctness.
    fiber_text_align: bool = False
    # Phase B (defer commitment): anneal the per-step op/pointer CE from its initial
    # weight down to a light floor over `anneal_frac` of training, so the scaffold
    # bootstraps the program early but RELEASES near convergence — the head is then
    # free to keep probability mass spread and the soft solver exploits it. (Pure
    # answer-only, floor=0 from step 0, fails to learn: the answer-CE gradient alone
    # can't shape the op/pointer logits — measured 0.62 overfit.) None -> no anneal.
    w_op_final: float | None = None
    w_ptr_final: float | None = None
    anneal_frac: float = 0.5
    # Length curriculum (answer-only reading bootstrap): gate the answer loss to programs with
    # <= cap ops, growing cap from `curriculum_start_ops` to `max_ops` over `curriculum_frac` of
    # training. Concentrates the (weak, cold-start) answer gradient on shallow reads first; the
    # shared depth_invariant machinery then transfers upward. Uses only the answer + op-count
    # (prompt-observable), never the gold program.
    curriculum: bool = False
    curriculum_frac: float = 0.6
    curriculum_start_ops: int = 2
    seed: int = 20260530
    gradient_checkpointing: bool = True
    # Throughput only: rows are fully materialized at build time, so worker processes are
    # bit-identical to in-loop collation (sampler order lives in the main process).
    num_workers: int = 0


def _load_model_and_tokenizer(cfg: ParallelSftConfig, device: torch.device):
    model, tokenizer = load_causal_lm(
        cfg.model_name_or_path, device=device, padding_side="right",
        tokenizer_path=cfg.tokenizer_name_or_path, local_files_only=cfg.local_files_only)
    model = apply_lora(model, rank=cfg.lora_rank, alpha=cfg.lora_alpha, dropout=cfg.lora_dropout)
    if cfg.truncate:
        truncate_layers(model, cfg.layer)
    model.config.use_cache = False
    if cfg.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    model.train()
    return model, tokenizer


def run_llm(model, head, batch):
    """One LLM forward pass -> (token_hidden[B,T',H], attn[B,T'], step_hidden[B,max_ops,H]).

    Inject the head's learnable latent program-step tokens after the question so the
    LLM resolves the program in-pass, then read their hidden states back as per-step
    contexts. ``token_hidden``/``attn`` are the widened sequence the head pools number
    spans from; number positions (< real length) are untouched by the append.
    """
    emb = model.get_input_embeddings()(batch["input_ids"])
    emb, attn, step_pos = head.inject_latent(emb, batch["attention_mask"])
    if is_ple(text_decoder(model)):
        out = _forward_ple(model, head, batch, emb, attn)              # Gemma: input_ids + spliced latents
    else:
        out = model(inputs_embeds=emb, attention_mask=attn, output_hidden_states=True, use_cache=False)
    hidden = out.hidden_states[-1]
    return hidden, attn, head.gather_steps(hidden, step_pos)


def _forward_ple(model, head, batch, emb, attn):
    """PLE forward (Gemma): feed ``input_ids`` with pad placeholders at the appended latent positions
    and splice the latent embeddings in via the input-embedding hook (PLE rejects synthetic
    ``inputs_embeds``). The latents were already scattered into ``emb`` by ``inject_latent``; we read
    them back at the same positions and overwrite the (scaled) placeholder embeddings with them."""
    from embedded_programs.result_tokens.embedding_hook import EmbedSplicer

    ids = batch["input_ids"]
    B, _ = ids.shape
    nlat, H = head.n_latent, emb.shape[-1]
    device = ids.device
    real_len = batch["attention_mask"].long().sum(1)
    all_pos = real_len.view(B, 1) + torch.arange(nlat, device=device).view(1, -1)   # [B, nlat]
    latents = emb.gather(1, all_pos.unsqueeze(-1).expand(B, nlat, H))                # [B, nlat, H]
    pad_id = getattr(model.config, "pad_token_id", None) or 0
    ext_ids = torch.cat([ids, ids.new_full((B, nlat), int(pad_id))], 1)             # len matches emb/attn
    with EmbedSplicer(model) as splicer:
        splicer.arm(latents, all_pos, prefill_len=ext_ids.shape[1])
        return model(input_ids=ext_ids, attention_mask=attn, output_hidden_states=True, use_cache=False)


def build_head(cfg, hidden_size, tokenizer):
    """Construct the parser/solver head from the config (identical for both arms)."""
    return ParallelSolverHead(
        hidden_size, d_op=cfg.d_op, max_operands=cfg.max_operands, max_ops=cfg.max_ops,
        top_k=cfg.top_k, k_in=cfg.k_in, attn_dim=cfg.attn_dim, n_ops=cfg.n_ops,
        latent_per_step=cfg.latent_per_step, depth_invariant=cfg.depth_invariant,
        randomized_pe=cfg.randomized_pe, pe_max_pos=cfg.pe_max_pos,
        content_only_keys=cfg.content_only_keys,
        joint_binding=cfg.joint_binding, joint_iters=cfg.joint_iters,
        neural_value_reader=cfg.neural_value_reader, implicit_operands=cfg.implicit_operands,
        value_grounded=cfg.value_grounded, constants=cfg.constants, tokenizer=tokenizer,
        flat_inventory=(json.loads(Path(cfg.flat_inventory).read_text())["programs"]
                        if cfg.flat_inventory else None))


def build_optimizer(model, head, cfg):
    """AdamW over the trainable LoRA params (lr) + head params (head_lr). Returns (opt, lora_params)."""
    lora_params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(
        [{"params": lora_params, "lr": cfg.learning_rate},
         {"params": list(head.parameters()), "lr": cfg.head_learning_rate}],
        weight_decay=cfg.weight_decay)
    return opt, lora_params

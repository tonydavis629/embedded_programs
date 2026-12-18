"""Readout head + clause-extraction targets/metrics for the parallel SAT extractor.

Single source of truth shared by the Phase-0 probe (frozen, cache-based) and the
Phase-1 trainer (LoRA, live forward). A "clause" is read as up to ``K_SLOTS`` literal
slots, each predicting {active, sign, c0, c1, c2}; clause-width and sign were perfect in
the frozen probe, so the real work is the three coordinate axes. The interpreter treats a
clause as a SET of literals, so the headline metric is order-invariant set-match.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from embedded_programs.core.lm_family import text_decoder, truncate_layers
from embedded_programs.sat.program.coord_interpreter import _COORD_BASE, SatCoordInterpreter

K_SLOTS = 9  # literal slots per clause = real SATBench max clause width (no truncation)


# ---------------------------------------------------- early-exit forward (read layer)
class _StopForward(Exception):
    """Carries a captured hidden state out of a halted forward pass."""

    def __init__(self, hidden):
        self.hidden = hidden


def _decoder_layer_module(model, idx: int):
    """Select the text layer, never an auxiliary vision/audio layer."""
    return text_decoder(model).layers[idx]


def forward_read_layer(model, input_ids, attention_mask, read_layer: int) -> torch.Tensor:
    """Run the LM only up to ``hidden_states[read_layer]`` via an early-exit hook.

    ``hidden_states[k]`` is the output of decoder layer ``k-1`` (``[0]`` = embeddings), so we
    hook ``layers[read_layer-1]``, capture its output, and raise to halt the forward. This
    avoids ``output_hidden_states`` (the full tuple leaks memory under PEFT/Gemma4) and skips
    the upper layers + lm_head entirely. Returns ``[B, T, H]`` with the autograd graph intact
    back through layers ``0..read_layer-1`` (so LoRA there still trains)."""
    cap = {}

    def hook(_mod, _inp, out):
        cap["h"] = out[0] if isinstance(out, tuple) else out
        raise _StopForward(cap["h"])

    handle = _decoder_layer_module(model, read_layer - 1).register_forward_hook(hook)
    try:
        model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    except _StopForward:
        pass
    finally:
        handle.remove()
    if "h" not in cap:
        raise RuntimeError("read-layer hook did not fire")
    return cap["h"]


# ------------------------------------------------------------------------- targets
def clause_to_target(clause, k_slots: int = K_SLOTS) -> torch.Tensor:
    """gold clause ``[(sign, coords), ...]`` -> ``[K,5]`` long ``[active, sign_neg, c0, c1, c2]``."""
    t = torch.zeros(k_slots, 5, dtype=torch.long)
    for k in range(min(len(clause), k_slots)):
        sign, coords = clause[k]
        c = list(coords[:3]) + [0] * (3 - len(coords[:3]))
        t[k, 0] = 1
        t[k, 1] = 1 if sign < 0 else 0
        t[k, 2], t[k, 3], t[k, 4] = int(c[0]), int(c[1]), int(c[2])
    return t


def target_to_set(t: torch.Tensor) -> frozenset:
    """``[K,5]`` target -> frozenset of ``(sign_neg, c0, c1, c2)`` over active slots."""
    return frozenset(
        (int(t[k, 1]), int(t[k, 2]), int(t[k, 3]), int(t[k, 4]))
        for k in range(t.shape[0]) if int(t[k, 0]) == 1
    )


# ------------------------------------------------------------------------- the head
class ReadoutHead(nn.Module):
    """Hidden state -> per-slot {active, sign, c0, c1, c2} logits."""

    def __init__(self, h_dim: int, nc, k_slots: int = K_SLOTS, hidden: int = 512):
        super().__init__()
        c0, c1, c2 = nc
        self.norm = nn.LayerNorm(h_dim)
        self.trunk = nn.Sequential(nn.Linear(h_dim, hidden), nn.GELU(), nn.LayerNorm(hidden))
        self.active = nn.Linear(hidden, k_slots)
        self.sign = nn.Linear(hidden, k_slots * 2)
        self.c0 = nn.Linear(hidden, k_slots * c0)
        self.c1 = nn.Linear(hidden, k_slots * c1)
        self.c2 = nn.Linear(hidden, k_slots * c2)
        self.k, self.nc = k_slots, nc

    def forward(self, h):
        z = self.trunk(self.norm(h))
        K = self.k
        return {
            "active": self.active(z),                    # [N,K]
            "sign": self.sign(z).view(-1, K, 2),         # [N,K,2]
            "c0": self.c0(z).view(-1, K, self.nc[0]),
            "c1": self.c1(z).view(-1, K, self.nc[1]),
            "c2": self.c2(z).view(-1, K, self.nc[2]),
        }


class SpanPoolHead(nn.Module):
    """Per-literal readout via cross-attention over a condition's token span.

    K learned queries (one per literal slot) attend over the condition's span hidden states, so
    each literal gets its own pooled view of the whole condition (this fixes the single-token
    bottleneck on wide clauses). Fully tensor-native — cross-attention + linear heads, no Python
    control flow — so it composes inside :class:`ParallelSatSolver` under torch.compile / ONNX.
    Emits the same logit dict as :class:`ReadoutHead`."""

    def __init__(self, h_dim: int, nc, k_slots: int = K_SLOTS, hidden: int = 512, n_heads: int = 8):
        super().__init__()
        c0, c1, c2 = nc
        self.k, self.nc = k_slots, nc
        self.in_norm = nn.LayerNorm(h_dim)
        self.query = nn.Parameter(torch.randn(k_slots, h_dim) * 0.02)
        self.attn = nn.MultiheadAttention(h_dim, n_heads, batch_first=True)
        self.trunk = nn.Sequential(nn.LayerNorm(h_dim), nn.Linear(h_dim, hidden), nn.GELU(),
                                   nn.LayerNorm(hidden))
        self.active = nn.Linear(hidden, 1)
        self.sign = nn.Linear(hidden, 2)
        self.c0 = nn.Linear(hidden, c0)
        self.c1 = nn.Linear(hidden, c1)
        self.c2 = nn.Linear(hidden, c2)

    def forward(self, span, mask):
        """span [N,S,H] float, mask [N,S] bool (True=valid token) -> per-slot logit dict.

        Every row must have >=1 valid key (else MultiheadAttention yields NaN); the gather in
        :func:`gather_condition_spans` guarantees this by always keeping span slot 0 valid."""
        span = self.in_norm(span)
        q = self.query.unsqueeze(0).expand(span.shape[0], -1, -1)        # [N,K,H]
        pooled, _ = self.attn(q, span, span, key_padding_mask=~mask)     # [N,K,H]
        z = self.trunk(pooled)                                           # [N,K,hidden]
        return {"active": self.active(z).squeeze(-1), "sign": self.sign(z),
                "c0": self.c0(z), "c1": self.c1(z), "c2": self.c2(z)}


class JointSpanPoolHead(nn.Module):
    """Span-pool readout that emits a JOINT distribution over the whole ``(c0,c1,c2)`` key space
    instead of three independent axis softmaxes.

    The factorized :class:`SpanPoolHead` represents a literal's key as ``q = qc0 (x) qc1 (x) qc2``, so
    it CANNOT express correlated gold-vs-distractor uncertainty (e.g. "either var (1,2,0) or (3,4,0)"):
    the product of three near-correct marginals smears the gold key far down the joint ranking. This
    head predicts a single softmax over the ``C0*C1*C2`` keys, so coherent bimodal mass survives. Used
    to test whether the diagnosed "confident-wrong" binding is a factorization artifact. Emits
    ``{active, sign, key}`` (``key`` over the flattened key index ``(c0*C1+c1)*C2+c2``)."""

    def __init__(self, h_dim: int, nc, k_slots: int = K_SLOTS, hidden: int = 512, n_heads: int = 8):
        super().__init__()
        c0, c1, c2 = nc
        self.k, self.nc = k_slots, nc
        self.nkey = c0 * c1 * c2
        self.in_norm = nn.LayerNorm(h_dim)
        self.query = nn.Parameter(torch.randn(k_slots, h_dim) * 0.02)
        self.attn = nn.MultiheadAttention(h_dim, n_heads, batch_first=True)
        self.trunk = nn.Sequential(nn.LayerNorm(h_dim), nn.Linear(h_dim, hidden), nn.GELU(),
                                   nn.LayerNorm(hidden))
        self.active = nn.Linear(hidden, 1)
        self.sign = nn.Linear(hidden, 2)
        self.key = nn.Linear(hidden, self.nkey)

    def forward(self, span, mask):
        span = self.in_norm(span)
        q = self.query.unsqueeze(0).expand(span.shape[0], -1, -1)
        pooled, _ = self.attn(q, span, span, key_padding_mask=~mask)
        z = self.trunk(pooled)
        return {"active": self.active(z).squeeze(-1), "sign": self.sign(z), "key": self.key(z)}


def joint_key_to_axes(key_idx, nc):
    """Flattened joint key index ``(c0*C1+c1)*C2+c2`` [*] -> (c0,c1,c2) index tensors [*]."""
    _c0, c1, c2 = nc
    a0 = key_idx // (c1 * c2)
    rem = key_idx % (c1 * c2)
    return a0, rem // c2, rem % c2


def joint_to_axis_dict(out, nc):
    """Joint head output ``{active,sign,key}`` -> the standard per-axis ``{active,sign,c0,c1,c2}`` dict
    via the JOINT argmax, so the argmax-only downstream (clause_metrics / clauses_to_cnf / heads_to_literals)
    picks the joint mode. c0/c1/c2 are scaled one-hot logits whose argmax is the joint-decoded index."""
    a0, a1, a2 = joint_key_to_axes(out["key"].argmax(-1), nc)
    c0, c1, c2 = nc

    def oneh(a, C):
        return nn.functional.one_hot(a, C).float() * 30.0 - 15.0

    return {"active": out["active"], "sign": out["sign"], "c0": oneh(a0, c0), "c1": oneh(a1, c1), "c2": oneh(a2, c2)}


def joint_head_loss(out, tgt, nc) -> torch.Tensor:
    """BCE(active) + CE(sign) + CE over the JOINT key index, masked to gold-active slots. ``tgt`` [N,K,5]."""
    c0, c1, c2 = nc
    act = tgt[..., 0].float()
    bce = nn.functional.binary_cross_entropy_with_logits(out["active"], act)
    mask = act.reshape(-1) > 0.5
    if not mask.any():
        return bce
    g0 = tgt[..., 2].clamp(0, c0 - 1); g1 = tgt[..., 3].clamp(0, c1 - 1); g2 = tgt[..., 4].clamp(0, c2 - 1)
    gkey = ((g0 * c1 + g1) * c2 + g2).reshape(-1)[mask]
    ce_key = nn.functional.cross_entropy(out["key"].reshape(-1, out["key"].shape[-1])[mask], gkey)
    ce_sign = nn.functional.cross_entropy(out["sign"].reshape(-1, 2)[mask], tgt[..., 1].reshape(-1)[mask])
    return bce + ce_key + ce_sign


def head_loss(out, tgt) -> torch.Tensor:
    """BCE on active + CE on sign/c0/c1/c2 masked to gold-active slots. ``tgt`` [N,K,5]."""
    act = tgt[..., 0].float()                            # [N,K]
    bce = nn.functional.binary_cross_entropy_with_logits(out["active"], act)
    mask = act.reshape(-1) > 0.5
    if mask.any():
        ce = sum(
            nn.functional.cross_entropy(
                out[key].reshape(-1, out[key].shape[-1])[mask], tgt[..., ci].reshape(-1)[mask]
            )
            for ci, key in enumerate(("sign", "c0", "c1", "c2"), start=1)
        )
    else:
        ce = torch.zeros((), device=act.device)
    return bce + ce


@torch.no_grad()
def predict_sets(out) -> list[frozenset]:
    """logits -> predicted clause sets (frozenset of ``(sign_neg, c0, c1, c2)``)."""
    act = (out["active"] > 0).cpu()
    sign = out["sign"].argmax(-1).cpu()
    c0, c1, c2 = (out["c0"].argmax(-1).cpu(), out["c1"].argmax(-1).cpu(), out["c2"].argmax(-1).cpu())
    N, K = act.shape
    return [
        frozenset((int(sign[i, k]), int(c0[i, k]), int(c1[i, k]), int(c2[i, k]))
                  for k in range(K) if bool(act[i, k]))
        for i in range(N)
    ]


# ------------------------------------------------------------------------- metrics
def clause_metrics(out, tgt, cond_C) -> dict:
    """Per-clause set-match + slot-aligned per-axis accuracy, broken down by length.

    Returns ``{"per_clause": {"overall", "by_len"}, "axes": {sign/c0/c1/c2/lit_all/count}}``.
    Axes are over gold-active literals; ``count`` is whole-clause width accuracy.
    """
    cc = [int(c) for c in (cond_C.tolist() if torch.is_tensor(cond_C) else cond_C)]
    lengths = sorted(set(cc))
    pred_sets = predict_sets(out)
    gold_sets = [target_to_set(tgt[i]) for i in range(tgt.shape[0])]
    pc = [int(pred_sets[i] == gold_sets[i]) for i in range(len(gold_sets))]

    def _bucket(c):  # prompt-visible length bucket (matches scratchpad.length_bucket)
        return "short" if c <= 12 else "medium" if c <= 35 else "long"

    def by_len(vals):
        d = {}
        for L in lengths:
            idx = [i for i, c in enumerate(cc) if c == L]
            d[L] = (sum(vals[i] for i in idx) / len(idx)) if idx else float("nan")
        return d

    def by_bucket(vals):
        d = {}
        for b in ("short", "medium", "long"):
            idx = [i for i, c in enumerate(cc) if _bucket(c) == b]
            if idx:
                d[b] = sum(vals[i] for i in idx) / len(idx)
        return d

    act = (out["active"] > 0)
    gold_act = tgt[..., 0] > 0
    pred = {k: out[k].argmax(-1) for k in ("sign", "c0", "c1", "c2")}
    axes = {m: {} for m in ("sign", "c0", "c1", "c2", "lit_all", "count")}
    cc_t = torch.tensor(cc, device=tgt.device)
    for L in lengths:
        ridx = (cc_t == L).nonzero(as_tuple=True)[0]
        ga = gold_act[ridx]
        denom = int(ga.sum()) or 1
        lit_all = torch.ones_like(ga)
        for name, col in (("sign", 1), ("c0", 2), ("c1", 3), ("c2", 4)):
            ok = pred[name][ridx] == tgt[ridx, :, col]
            axes[name][L] = float((ok & ga).sum()) / denom
            lit_all = lit_all & ok
        axes["lit_all"][L] = float((lit_all & ga).sum()) / denom
        axes["count"][L] = float((act[ridx].sum(1) == ga.sum(1)).float().mean())
    return {"per_clause": {"overall": sum(pc) / len(pc), "by_len": by_len(pc),
                           "by_bucket": by_bucket(pc)}, "axes": axes}


# ----------------------------------------------------------------- token alignment
def _tok_at(offsets, char: int, n: int) -> int:
    """Token index covering ``char`` (else the last non-special token starting <= ``char``)."""
    best = -1
    for ti in range(n):
        s, e = offsets[ti]
        if s == e:
            continue
        if s <= char < e:
            return ti
        if s <= char:
            best = ti
    return best


def condition_terminal_tokens(chat: str, conditions: list[str], offsets) -> list[int]:
    """Token index of the last content char (the trailing ``'.'``) of each condition line."""
    n = len(offsets)
    pos, search = [], 0
    for cond in conditions:
        idx = chat.index(cond, search)
        search = idx + len(cond)
        pos.append(_tok_at(offsets, idx + len(cond.rstrip()) - 1, n))
    return pos


def condition_spans(chat: str, conditions: list[str], offsets) -> list[tuple[int, int]]:
    """Inclusive ``(start_tok, end_tok)`` token span covering each condition's text.

    Conditions are matched verbatim and in order (sequential search handles duplicates). The
    span runs from the token of the condition's first char (its ``'i'`` numbering) to the
    token of its last char (the trailing ``'.'``). The span-pool readout attends over these
    tokens, so it sees the whole condition rather than a single terminal vector."""
    n = len(offsets)
    spans, search = [], 0
    for cond in conditions:
        idx = chat.index(cond, search)
        search = idx + len(cond)
        start = _tok_at(offsets, idx, n)
        end = _tok_at(offsets, idx + len(cond.rstrip()) - 1, n)
        spans.append((start, max(start, end)))
    return spans


def coord_class_counts(targets) -> tuple[int, int, int]:
    """(c0,c1,c2) class counts from a list/tensor of ``[*,5]`` targets, floored at real [5,6,3]."""
    allc = torch.cat([t.reshape(-1, 5) for t in targets]) if isinstance(targets, list) else targets.reshape(-1, 5)
    return (max(5, int(allc[:, 2].max()) + 1),
            max(6, int(allc[:, 3].max()) + 1),
            max(3, int(allc[:, 4].max()) + 1))


# ------------------------------------------------------- atoms -> DPLL CNF registers
def clauses_to_cnf(active, sign_neg, c0, c1, c2, *, m_max: int, k_max: int):
    """Per-condition predicted literals -> DPLL register ABI, reusing the interpreter's
    first-appearance numbering (the SAME numbering the autoregressive byte path uses).

    Inputs are ``[B, M, K]`` longs (M = #conditions, one clause each; K literal slots):
    ``active`` gate, ``sign_neg`` (1=negated), ``c0/c1/c2`` coords. Returns
    ``{clauses [B,m_max,k_max], n_vars [B], n_clauses [B]}`` ready for ``DPLL.forward``.
    No byte parsing -- coords come straight from the readout-head argmax.
    """
    B, M, K = active.shape
    cb = _COORD_BASE
    key = (c0.clamp(0, cb - 1) * cb + c1.clamp(0, cb - 1)) * cb + c2.clamp(0, cb - 1)   # [B,M,K]
    present = active.bool()
    A = M * K
    vn = SatCoordInterpreter._first_appearance_numbers(key.reshape(B, A), present.reshape(B, A)).reshape(B, M, K)
    signed = torch.where(present, torch.where(sign_neg.bool(), -vn, vn), torch.zeros_like(vn))  # [B,M,K]

    # DPLL's n_clauses denotes a contiguous prefix. Pack absent conditions to the
    # end so an inactive middle row cannot become a spurious empty contradiction.
    order = ((~present.any(-1)).long() * M + torch.arange(M, device=active.device)).argsort(dim=1)
    signed = signed.gather(1, order[..., None].expand(-1, -1, K))

    clauses = torch.zeros(B, m_max, k_max, dtype=torch.long, device=active.device)
    mm, kk = min(M, m_max), min(K, k_max)
    clauses[:, :mm, :kk] = signed[:, :mm, :kk]
    n_clauses = present.any(-1).sum(1).clamp(max=m_max)         # conditions with >=1 literal
    n_vars = clauses.abs().amax(dim=(1, 2))
    return {"clauses": clauses, "n_vars": n_vars, "n_clauses": n_clauses,
            "literal_variables": vn}


def head_logits(hidden, head, starts, ends):
    """Span-pool head over each condition's token span -> per-literal logits + structural masks.

    Returns ``(out, cond_valid, B, M, K)`` where ``out`` is the raw logit dict reshaped to
    ``[B,M,K,*]`` and ``cond_valid`` ``[B,M]`` flags real (non-padded) conditions."""
    B, M = starts.shape
    smax = int(((ends - starts + 1)[starts >= 0]).max().item()) if (starts >= 0).any() else 1
    spans, tok_valid, cond_valid = gather_condition_spans(hidden, starts, ends, smax)
    H, K = hidden.shape[-1], head.k
    N = B * M
    raw = head(spans.reshape(N, smax, H).to(head.in_norm.weight.dtype), tok_valid.reshape(N, smax))
    out = {"active": raw["active"].reshape(B, M, K),
           "sign": raw["sign"].reshape(B, M, K, 2),
           "c0": raw["c0"].reshape(B, M, K, head.nc[0]),
           "c1": raw["c1"].reshape(B, M, K, head.nc[1]),
           "c2": raw["c2"].reshape(B, M, K, head.nc[2])}
    return out, cond_valid, B, M, K



def heads_to_literals(out, n_per_problem):
    """Readout logits -> per-condition argmax literal tensors, split back per problem.

    ``out`` covers all conditions in a batch flattened ([sumC,...]); ``n_per_problem`` is the
    per-problem condition counts. Returns a list of dicts of ``[M,K]`` long tensors. Used by the
    gold-consuming DIAGNOSTIC scripts; the deployable scored path uses :class:`ParallelSatSolver`
    (batched, no Python split)."""
    act = (out["active"] > 0).long()
    sign = out["sign"].argmax(-1)
    c0, c1, c2 = out["c0"].argmax(-1), out["c1"].argmax(-1), out["c2"].argmax(-1)
    res, off = [], 0
    for n in n_per_problem:
        sl = slice(off, off + n)
        res.append({"active": act[sl], "sign_neg": sign[sl], "c0": c0[sl], "c1": c1[sl], "c2": c2[sl]})
        off += n
    return res


# ------------------------------------------------- tensor-native deployable solver
def gather_condition_spans(hidden, span_starts, span_ends, smax: int):
    """Gather each condition's token-span hidden states into a fixed ``[B,M,smax,H]`` block.

    Tensor-native replacement for the per-condition Python loop. ``span_starts``/``span_ends``
    are inclusive token indices ``[B,M]`` (a padded condition slot has ``start < 0``). Returns
    ``(spans [B,M,smax,H], tok_valid [B,M,smax] bool, cond_valid [B,M] bool)``. Slot 0 is forced
    valid so every pooled row has >=1 key (else cross-attention yields NaN); padded conditions are
    flagged in ``cond_valid`` for the caller to zero out."""
    B, T, H = hidden.shape
    M = span_starts.shape[1]
    cond_valid = span_starts >= 0                                          # [B,M]
    starts = span_starts.clamp(min=0)
    span_len = (span_ends - span_starts).clamp(min=0) + 1                   # [B,M] (>=1)
    off = torch.arange(smax, device=hidden.device)                         # [smax]
    idx = (starts.unsqueeze(-1) + off).clamp(0, T - 1)                     # [B,M,smax]
    tok_valid = (off.view(1, 1, smax) < span_len.unsqueeze(-1)) & cond_valid.unsqueeze(-1)
    tok_valid = tok_valid | (off.view(1, 1, smax) == 0)                    # keep slot 0 -> no NaN
    flat = idx.reshape(B, M * smax).unsqueeze(-1).expand(B, M * smax, H)
    spans = hidden.gather(1, flat).view(B, M, smax, H)
    return spans, tok_valid, cond_valid


class _TruncatedLM(nn.Module):
    """Decoder embed + layers[:read_layer] + Identity final-norm -> hidden_states[read_layer].

    Graph-native replacement for the exception-raising :func:`forward_read_layer` early-exit hook:
    the truncated stack's ``last_hidden_state`` equals the full model's ``hidden_states[read_layer]``
    (bit-exact), but runs only the needed layers and skips the lm_head. ``attention_mask=None``
    (single problem / no padding) keeps the forward export-traceable — HF's padding-mask path
    (``_update_linear_attn_mask``) has data-dependent control flow torch.export cannot capture."""

    def __init__(self, decoder):
        super().__init__()
        self.decoder = decoder

    def forward(self, input_ids, attention_mask=None):
        return self.decoder(input_ids=input_ids, attention_mask=attention_mask,
                            use_cache=False).last_hidden_state


def build_truncated_lm(model, read_layer: int) -> _TruncatedLM:
    """Truncate an HF CausalLM in place to read ``hidden_states[read_layer]``.

    Slices the decoder to ``layers[:read_layer]`` and swaps the final norm for ``Identity`` so
    ``last_hidden_state == hidden_states[read_layer]``. Locates the decoder (the submodule holding
    the ``.layers`` stack + ``.norm``) by walking ``.model`` — so it works on a bare CausalLM
    (``model.model``) AND on a PEFT-wrapped model (``model.model.model``), keeping the LoRA adapters
    on the kept layers ACTIVE. Do NOT ``merge_and_unload`` first: the merge is not bit-faithful on
    this hybrid (linear-attention) model, so keep the adapter live to match the trained forward."""
    decoder = text_decoder(model)
    truncate_layers(model, read_layer)
    decoder.norm = nn.Identity()
    return _TruncatedLM(decoder)


def solve_from_hidden(hidden, head, span_starts, span_ends, smax, dpll) -> dict:
    """``hidden [B,T,H]`` + per-condition spans -> the full DPLL verdict dict.

    The shared verdict path: gather each condition's span -> span-pool readout -> argmax literals ->
    first-appearance numbering (``clauses_to_cnf``) -> compiled DPLL. Returns the solver's full
    output (``sat_flag``/``unsat_flag``/``overflow_flag`` + registers). Both the deployable
    :class:`ParallelSatSolver` (which keeps only ``sat_flag``) and the NL-speaking result-vtok path
    (which needs all three flags for the bridge) call this, so the verdict is identical across them.
    """
    B, M = span_starts.shape
    spans, tok_valid, cond_valid = gather_condition_spans(hidden, span_starts, span_ends, smax)
    H = hidden.shape[-1]
    N = B * M
    spans = spans.reshape(N, smax, H).to(head.in_norm.weight.dtype)  # LM may be bf16; head is fp32
    out = head(spans, tok_valid.reshape(N, smax))
    K = head.k
    active = ((out["active"] > 0).reshape(B, M, K) & cond_valid.unsqueeze(-1)).long()
    sign = out["sign"].argmax(-1).reshape(B, M, K)
    c0 = out["c0"].argmax(-1).reshape(B, M, K)
    c1 = out["c1"].argmax(-1).reshape(B, M, K)
    c2 = out["c2"].argmax(-1).reshape(B, M, K)
    reg = clauses_to_cnf(active, sign, c0, c1, c2, m_max=dpll.m_max, k_max=dpll.k_max)
    return dpll(reg)


class ParallelSatSolver(nn.Module):
    """End-to-end tensor-native SAT solver: ``input_ids -> sat_flag``, no Python runtime.

    One forward pass: truncated LM read -> span-pool readout per condition -> argmax literals ->
    first-appearance numbering (``clauses_to_cnf``) -> compiled DPLL. Every step is tensor ops, so
    the whole module runs under ``torch.compile`` and exports to ONNX (batch-1, no padding ->
    ``attention_mask=None``). Inputs: ``input_ids [B,T]``, ``span_starts``/``span_ends [B,M]``
    (inclusive condition token spans, recorded at prompt construction; ``start<0`` pads a slot)."""

    def __init__(self, trunc_lm: _TruncatedLM, head: SpanPoolHead, dpll, smax: int):
        super().__init__()
        self.lm = trunc_lm
        self.head = head
        self.dpll = dpll
        self.smax = int(smax)

    def forward(self, input_ids, span_starts, span_ends, attention_mask=None):
        hidden = self.lm(input_ids, attention_mask)                        # [B,T,H]
        return solve_from_hidden(hidden, self.head, span_starts, span_ends, self.smax, self.dpll)["sat_flag"]


class PromptOnlySatSolver(nn.Module):
    """``input_ids -> sat_flag`` with condition spans detected IN-GRAPH (the SAT analog of the
    prompt-only arith reader). Wraps a :class:`ParallelSatSolver`'s pieces plus a compiled
    :class:`SatConditionSpans` (``span_detector``), so the deployed graph takes ONLY the tokenized
    prompt — no out-of-graph ``condition_spans`` preprocessing. The detector is bit-identical to
    ``condition_spans`` (parity-tested), so the verdict equals the span-fed solver's by construction.
    Stays tensor-native (the span loop is a bounded ``m_max`` unroll), so the whole stack exports."""

    def __init__(self, trunc_lm, head, dpll, smax: int, span_detector) -> None:
        super().__init__()
        self.lm = trunc_lm
        self.head = head
        self.dpll = dpll
        self.smax = int(smax)
        self.spans = span_detector

    def forward(self, input_ids, attention_mask=None):
        span_starts, span_ends = self.spans(input_ids)
        hidden = self.lm(input_ids, attention_mask)
        return solve_from_hidden(hidden, self.head, span_starts, span_ends, self.smax, self.dpll)["sat_flag"]


__all__ = [
    "K_SLOTS", "clause_to_target", "target_to_set", "ReadoutHead", "SpanPoolHead", "head_loss",
    "predict_sets", "clause_metrics", "condition_terminal_tokens", "condition_spans",
    "coord_class_counts", "clauses_to_cnf", "heads_to_literals", "forward_read_layer",
    "gather_condition_spans", "build_truncated_lm", "solve_from_hidden", "ParallelSatSolver",
    "PromptOnlySatSolver",
]

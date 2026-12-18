"""The program head: question tokens -> program belief.

:class:`ProgramHead` is a DETR-style decoder (:class:`...visual.softset.SlotDecoderLayer`) with
  one skeleton query and one query per program slot (4 filter slots per block, one relation
  slot per relate). The skeleton query emits a softmax over the training skeletons; each slot
  query emits logits over its own value vocabulary.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.superclevr.program.program_inventory import (B_MAX, N_SLOTS, PART_FILTER_VALUES, PB_MAX, PO_MAX, R_MAX,
    V_MAX, filter_slot, key_slot, load_inventory, parse_skeleton, part_filter_slot, relate_slot, role_slot,
    slot_value_mask)
from embedded_programs.superclevr.program.programs import RELATIONS, VALUE_DOMAINS
from embedded_programs.superclevr.data.dataset import FILTER_ATTRIBUTES, FILTER_VALUES
from embedded_programs.superclevr.data.parts import PART_ATTRIBUTES, PART_KEYS
from embedded_programs.superclevr.reader.softset import SlotDecoderLayer

ANY_BIAS = 2.0          # filters are optional: start filter slots leaning to "any"


class _Decoder(nn.Module):
    """Learned queries over one token set; returns the query states ``[B, Q, D]``."""

    def __init__(self, n_queries: int, *, hidden: int, dim: int, n_heads: int, n_layers: int):
        super().__init__()
        self.query = nn.Parameter(torch.randn(n_queries, dim) * 0.02)
        self.kv_norm = nn.LayerNorm(hidden)
        self.layers = nn.ModuleList([SlotDecoderLayer(dim, hidden, n_heads) for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        kv = self.kv_norm(hidden.float())
        pad = mask < 0.5
        q = self.query.unsqueeze(0).expand(hidden.shape[0], -1, -1)
        for layer in self.layers:
            q = layer(q, kv, pad)
        return self.out_norm(q)


class ProgramHead(nn.Module):
    def __init__(self, *, n_skeletons: int, hidden: int = 2560, dim: int = 512, n_heads: int = 8,
                 n_layers: int = 3):
        super().__init__()
        self.decoder = _Decoder(1 + N_SLOTS, hidden=hidden, dim=dim, n_heads=n_heads, n_layers=n_layers)
        self.skeleton = nn.Linear(dim, n_skeletons)
        self.slot_out = nn.Parameter(torch.randn(N_SLOTS, dim, V_MAX) * dim ** -0.5)
        bias = torch.zeros(N_SLOTS, V_MAX)
        bias[: 4 * B_MAX, 0] = ANY_BIAS                                   # filter slots only
        self.slot_bias = nn.Parameter(bias)
        self.register_buffer("value_mask", slot_value_mask())

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor, input_ids=None) -> tuple[torch.Tensor, torch.Tensor]:
        """-> ``(skeleton logits [B, n_skel], slot logits [B, N_SLOTS, V_MAX])`` (``-inf`` off-vocab)."""
        z = self.decoder(hidden, mask)
        slots = torch.einsum("bsd,sdv->bsv", z[:, 1:], self.slot_out) + self.slot_bias
        return self.skeleton(z[:, 0]), slots.masked_fill(~self.value_mask, float("-inf"))


def skeleton_features(keys: list[str]) -> torch.Tensor:
    """``[n_skeletons, F]`` shared parts of each skeleton: root function, function counts, hop count, identity.

    Skeleton logits over these features let an answer that credits one skeleton move its relatives
    (every count root, every three-hop chain) instead of one of 111 unrelated classes."""
    tokens = [key.split() for key in keys]
    functions = sorted({f for t in tokens for f in t})
    rows = []
    for i, t in enumerate(tokens):
        root = [float(t[-1] == f) for f in functions]
        counts = [float(t.count(f)) for f in functions]
        hops = [float(t.count("relate") == h) for h in range(R_MAX + 1)]
        identity = [float(i == j) for j in range(len(keys))]
        rows.append(root + counts + hops + identity)
    return torch.tensor(rows)


GROUPS = ("size", "color", "material", "shape", "relation", "part")
ORDINAL_BINS = 6


def ordinal_features(mentions: torch.Tensor, slot_group: torch.Tensor) -> torch.Tensor:
    """``[B, T, S, 7 * BINS]`` one-hot (clamped) counts per token: relation mentions after it, part
    mentions after and before it, the distance to the next part mention (``BINS - 1`` when none
    follows), mentions of the slot's own group before and after it, and relation mentions after it
    inside its part-delimited segment."""
    after = mentions.flip(1).cumsum(1).flip(1) - mentions                         # [B, T, G]
    before = mentions.cumsum(1) - mentions
    B, T, _ = mentions.shape
    S = len(slot_group)
    hot = lambda x: F.one_hot(x.round().long().clamp(0, ORDINAL_BINS - 1), ORDINAL_BINS).float()
    relation, part = GROUPS.index("relation"), GROUPS.index("part")
    position = torch.arange(T, device=mentions.device, dtype=mentions.dtype)
    next_part = torch.where(mentions[..., part] > 0, position, float(T + ORDINAL_BINS))
    next_part = next_part.flip(1).cummin(1).values.flip(1)                         # first part at or after t
    following = torch.cat([next_part[:, 1:], next_part.new_full((B, 1), T + ORDINAL_BINS)], 1)
    # relation mentions after t and before the next part mention: a hop's index inside its own
    # part-delimited segment (the two halves of a comparison are separate segments)
    count = mentions[..., relation].cumsum(1)
    end = (following - 1).clamp(max=T - 1).long()
    local = count.gather(1, end) - count
    shared = torch.cat([hot(after[..., relation]), hot(after[..., part]), hot(before[..., part]),
                        hot(following - position)], -1)                           # [B, T, 4 * BINS]
    own = torch.cat([hot(before[..., slot_group]), hot(after[..., slot_group])], -1) # [B, T, S, 2 * BINS]
    return torch.cat([shared[:, :, None].expand(B, T, S, -1), own, hot(local)[:, :, None].expand(B, T, S, -1)], -1)


N_ORDINAL = 7 * ORDINAL_BINS


def skeleton_halves(key: str) -> tuple[int, int, int] | None:
    """``(blocks, relates, offset)`` of the first half of a two-input skeleton, else ``None``.

    Postfix numbers the first half's blocks before the second half's, each half innermost first.
    ``offset``: part words before a half's subject (1 for "the hood OF the car", 0 for "cars WITH a
    red hood")."""
    skeleton = parse_skeleton(key)
    binary = next((n for n in skeleton.nodes if len(n.inputs) == 2), None)
    if binary is None:
        return None
    first, stack = set(), [binary.inputs[0]]
    while stack:
        i = stack.pop()
        first.add(i)
        stack.extend(skeleton.nodes[i].inputs)
    nodes = [skeleton.nodes[i] for i in sorted(first)]
    offset = int(any(n.part_of is not None for n in nodes))
    return (sum(n.block is not None for n in nodes), sum(n.relate is not None for n in nodes), offset)


def postfix_table(halves: tuple[int, int, int] | None, penalty: float) -> torch.Tensor:
    """``[S, 7 * BINS]`` pointer prior of one skeleton class: a slot is penalized on every token of
    the wrong half or hop, so ``any`` wins when its own phrase names nothing. Blocks and relations
    read hop ``j`` of their half; keys and roles the k-th part word; part filters the word right
    before their part name."""
    n = ORDINAL_BINS
    part_before, gap, own_before, local = 2 * n, 3 * n, 4 * n, 6 * n
    table = torch.zeros(N_SLOTS, N_ORDINAL)

    def only(slot, start, keep):
        table[slot, start:start + n] = -penalty
        table[slot, [start + k for k in keep]] = 0.

    blocks, relates, offset = halves or (B_MAX, R_MAX, 0)
    for b in range(B_MAX):
        half = int(halves is not None and b >= blocks)
        for a in FILTER_ATTRIBUTES:
            only(filter_slot(b, a), local, [b - half * blocks])
            table[filter_slot(b, a), gap + 1] = -penalty
            if halves is not None:
                only(filter_slot(b, a), part_before, [half + offset])
    for r in range(R_MAX):
        half = int(halves is not None and r >= relates)
        only(relate_slot(r), local, [r - half * relates])
        if halves is not None:
            only(relate_slot(r), part_before, [half + offset])
    for k in range(PB_MAX):
        for a in PART_ATTRIBUTES:
            only(part_filter_slot(k, a), gap, [1, 2])
            only(part_filter_slot(k, a), part_before, [k])
        only(role_slot(k), own_before, [k])
    for k in range(PO_MAX):
        only(key_slot(k), own_before, [k])
    return table


def skeleton_arity(keys: list[str]) -> torch.Tensor:
    """``[n_skeletons, G + 2]`` slots per word group: relations and parts count exactly (a relate or a
    part key/role always reads a word), attributes count the filter slots available (``any`` allowed);
    then part_of and parts_role nodes, which bound the key-only and role-only part words."""
    rows = []
    for key in keys:
        s = parse_skeleton(key)
        attribute = s.n_blocks + s.n_part_blocks
        rows.append([attribute, attribute, attribute, s.n_blocks, s.n_relates, s.n_part_of + s.n_part_blocks,
                     s.n_part_of, s.n_part_blocks])
    return torch.tensor(rows, dtype=torch.float)


def slot_groups() -> list[int]:
    """Group of the words each slot reads: an attribute, a relation, or a part name (key or role)."""
    groups = []
    for j in range(N_SLOTS):
        if j < 4 * B_MAX:
            groups.append(GROUPS.index(FILTER_ATTRIBUTES[j % 4]))
        elif j < 4 * B_MAX + R_MAX:
            groups.append(GROUPS.index("relation"))
        elif j < 4 * B_MAX + R_MAX + 4 * PB_MAX:
            k = (j - 4 * B_MAX - R_MAX) % 4
            groups.append(GROUPS.index(PART_ATTRIBUTES[k]) if k < 3 else GROUPS.index("part"))
        else:
            groups.append(GROUPS.index("part"))
    return groups


def slot_value_words() -> list[list[str | None]]:
    """``[N_SLOTS][V_MAX]`` surface word of every slot value; ``None`` for ``any`` and off-vocabulary ids."""
    words: list[list[str | None]] = [[None] * V_MAX for _ in range(N_SLOTS)]
    for b in range(B_MAX):
        for a in FILTER_ATTRIBUTES:
            words[filter_slot(b, a)][1:1 + len(FILTER_VALUES[a])] = FILTER_VALUES[a]
    for r in range(R_MAX):
        words[relate_slot(r)][:len(RELATIONS)] = RELATIONS
    for j in range(PB_MAX):
        for a in PART_ATTRIBUTES:
            words[part_filter_slot(j, a)][1:1 + len(PART_FILTER_VALUES[a])] = PART_FILTER_VALUES[a]
        words[role_slot(j)][:len(VALUE_DOMAINS["parts_role"])] = VALUE_DOMAINS["parts_role"]
    for o in range(PO_MAX):
        words[key_slot(o)][:len(PART_KEYS)] = PART_KEYS
    return words


class LexicalProgramHead(ProgramHead):
    """Program head whose slot values are read from the question words they name.

    Each slot points at one question token or at nothing (``any``): ``p(v) = sum_t a_t p(v | t)``.
    ``p(v | t)`` compares the token's frozen LM input embedding with the embeddings of the value's
    surface forms (its name plus the public ``lexicon``; an aligned n-gram cosine, so ``front wheel``
    matches the bigram) plus a learned low-rank correction. The pointer ``a`` starts on words that
    name a value of the slot's group and follows a postfix prior per skeleton class (block ``b`` of
    a chain reads the phrase with ``b`` relation words after it; a comparison's second half follows
    its first); learned query-key attention and ordinal weights adjust it. Skeletons whose arity
    disagrees with the mentioned relation and part words are masked. A text tool call gets the same
    prior by copying words. Only the question text and the public vocabulary enter these priors.
    """

    def __init__(self, *, n_skeletons: int, embedding: nn.Embedding, tokenizer, skeleton_keys: list[str],
                 hidden: int = 2560, dim: int = 512, n_heads: int = 8, n_layers: int = 3, temperature: float = 8.0,
                 threshold: float = 0.5, rank: int = 64, pointer_dim: int = 64, ordinal_gain: float = 20.,
                 postfix_prior: float = .25, arity_penalty: float = 1e4, lexicon: dict[str, list[str]] | None = None):
        super().__init__(n_skeletons=n_skeletons, hidden=hidden, dim=dim, n_heads=n_heads, n_layers=n_layers)
        # Arity mask: a program has one relate per relation word and one key/role per part word, and
        # at least as many attribute slots as attribute words (true of every reference program).
        # Fixed, not learned: answer likelihood on a noisy scene otherwise buys shortcut programs.
        self.arity_penalty = arity_penalty
        self.register_buffer("arity", skeleton_arity(skeleton_keys))
        features = skeleton_features(skeleton_keys)
        self.register_buffer("skeleton_features", features)
        self.skeleton = nn.Linear(dim, features.shape[1])
        nn.init.zeros_(self.slot_out)
        nn.init.zeros_(self.slot_bias)
        self.embedding = [embedding]                        # frozen; a list keeps it out of this module's state
        slot_words = slot_value_words()
        vocab = sorted({w for row in slot_words for w in row if w is not None})
        self.vocab = vocab                                  # value words, in `word_index` order
        # surface forms: each value's own name plus public synonyms and plurals (``lexicon``)
        forms = [(i, form) for i, w in enumerate(vocab) for form in [w, *(lexicon or {}).get(w, [])]]
        ids = [tokenizer(" " + form, add_special_tokens=False)["input_ids"] for _, form in forms]
        length = max(map(len, ids))
        tokens = torch.tensor([x + [x[-1]] * (length - len(x)) for x in ids])
        valid = torch.tensor([[j < len(x) for j in range(length)] for x in ids], dtype=torch.float)
        with torch.no_grad():
            table = F.normalize(embedding.weight[tokens.to(embedding.weight.device)].float(), dim=-1)
        self.register_buffer("form_embedding", table.cpu() * (valid / valid.sum(1, keepdim=True))[..., None])
        self.register_buffer("form_length", valid.sum(1))
        self.register_buffer("form_word", torch.tensor([i for i, _ in forms]))
        index = torch.tensor([[vocab.index(w) if w is not None else -1 for w in row] for row in slot_words])
        self.register_buffer("word_index", index)                                     # [S, V]
        group = torch.zeros(len(vocab), len(GROUPS))
        for row, g in zip(slot_words, slot_groups()):
            for w in row:
                if w is not None:
                    group[vocab.index(w), g] = 1.
        self.register_buffer("word_group", group)
        self.register_buffer("word_kind", torch.tensor([[w in PART_KEYS, w in VALUE_DOMAINS["parts_role"]]
                                                        for w in vocab], dtype=torch.float))   # [W, 2]
        self.register_buffer("slot_group", torch.tensor(slot_groups()))
        self.register_buffer("any_value", self.value_mask & (index < 0))              # `any` (filter slots)
        self.temperature, self.threshold = temperature, nn.Parameter(torch.full((N_SLOTS,), threshold))
        # unit-scale projection of the (unit-norm) token embedding, so a synonym correction can
        # reach the size of the cosine score within a few hundred updates
        self.lex_a = nn.Parameter(torch.randn(embedding.weight.shape[1], rank))
        self.lex_b = nn.Parameter(torch.zeros(rank, len(vocab)))
        self.key = nn.Linear(hidden, pointer_dim)
        self.query = nn.Linear(dim, pointer_dim)
        self.null_key = nn.Parameter(torch.zeros(pointer_dim))
        self.type_weight = nn.Parameter(torch.ones(()))
        # learned ordinal weights over mention counts before/after each token, per slot and question
        self.ordinal = nn.Parameter(torch.zeros(N_SLOTS, N_ORDINAL))
        self.ordinal_query = nn.Linear(dim, N_ORDINAL)
        nn.init.zeros_(self.ordinal_query.weight)
        nn.init.zeros_(self.ordinal_query.bias)
        self.ordinal_gain = ordinal_gain
        # One postfix prior per skeleton class (single program, or two halves of a given size):
        # the second half's blocks are numbered after all of the first half's.
        halves = [skeleton_halves(k) for k in skeleton_keys]
        classes = sorted(set(halves), key=lambda h: (h is not None, h or ()))
        self.register_buffer("skeleton_class", torch.tensor([classes.index(h) for h in halves]))
        self.register_buffer("postfix", torch.stack([postfix_table(h, postfix_prior) for h in classes]))

    def lexical(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``[B, T, F]`` frozen n-gram cosine of each question token starting each surface form, and
        ``[B, T, W]`` the learned value-word score (temperature times the best form's cosine, plus
        the synonym correction)."""
        e = F.normalize(self.embedding[0](input_ids).float(), dim=-1)                  # [B, T, H]
        L = self.form_embedding.shape[1]
        cos = torch.einsum("bth,fjh->btfj", e, self.form_embedding.to(e.device))       # already length-averaged
        score = cos[..., 0].clone()
        for j in range(1, L):
            score[:, :-j] += cos[:, j:, :, j]
        B, T, _ = score.shape
        word = score.new_full((B, T, self.lex_b.shape[1]), -1.).scatter_reduce(
            2, self.form_word.expand(B, T, -1), score, "amax")
        return score, self.temperature * word + (e @ self.lex_a) @ self.lex_b

    def mentions(self, score: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """``[B, T, G]`` 1 where a token starts an exact mention of a value, by word group.

        The longest exact n-gram wins (``left headlight`` is a part, not a relation), and tokens
        inside a matched n-gram start nothing. ``score`` is the per-form cosine."""
        exact = score > 0.98
        length = torch.where(exact, self.form_length, 0.)                              # [B, T, F]
        longest = length.amax(-1)
        inside = torch.zeros_like(longest, dtype=torch.bool)
        for j in range(1, self.form_embedding.shape[1]):
            inside[:, j:] |= (length[:, :-j] > j).any(-1)
        start = (longest > 0) & ~inside & (mask > 0.5)
        self.named = (longest > 0) & (mask > 0.5)                                      # names some value
        best = (exact & (length == longest[..., None])).float()
        found = (best @ self.word_group[self.form_word]).clamp_max(1.) * start[..., None]
        # "regular bus", "school bus": a fine shape followed by its coarse class is one mention
        shape = GROUPS.index("shape")
        found[:, 1:, shape] *= 1 - found[:, :-1, shape]
        # part words only a key can read (left mirror) or only a role can read (wheel): [B, 2]
        kind = (best @ self.word_kind[self.form_word]).clamp_max(1.) * start[..., None]
        self.part_only = torch.stack([kind[..., 0] * (1 - kind[..., 1]), kind[..., 1] * (1 - kind[..., 0])], -1).sum(1)
        # value words with an exact mention that starts a phrase: [B, W]
        self.mentioned = ((best * start[..., None]).amax(1) @ F.one_hot(self.form_word, len(self.vocab)).float()) > 0
        return found

    def arity_miss(self, found: torch.Tensor) -> torch.Tensor:
        """``[B, K]`` arity mismatches of each skeleton with the question's mentions (after ``mentions``):
        a relate per relation word and a key/role per part word exactly, and at least as many
        attribute slots as attribute words. Nonzero means the skeleton is masked."""
        words = torch.cat([found.sum(1), self.part_only], -1)                          # [B, G + 2]
        gap = words[:, None] - self.arity[None]                                        # [B, K, G + 2]
        exact = [GROUPS.index("relation"), GROUPS.index("part")]
        return gap.clamp_min(0).sum(-1) + (-gap[..., exact]).clamp_min(0).sum(-1)

    @torch.no_grad()
    def lexical_rule(self, input_ids: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The hard question-only rule of this head: ``[B, K]`` skeletons passing the arity mask and
        ``[B, W]`` value words (``self.vocab``) with an exact surface-form mention in the question."""
        score, _ = self.lexical(input_ids)
        found = self.mentions(score, mask)
        return self.arity_miss(found) == 0, self.mentioned

    def forward(self, hidden: torch.Tensor, mask: torch.Tensor, input_ids: torch.Tensor):
        z = self.decoder(hidden, mask)
        slot_state = z[:, 1:]                                                          # [B, S, D]
        cosine, lex = self.lexical(input_ids)                                          # [B, T, W]
        B, T, _ = lex.shape
        # finite masks inside: logsumexp over an all -inf row has a NaN gradient
        neg = -1e4
        real = self.value_mask & (self.word_index >= 0)
        per_value = lex[:, :, self.word_index.clamp_min(0).reshape(-1)].reshape(B, T, N_SLOTS, V_MAX)
        per_value = per_value.masked_fill(~real, neg)
        per_value = torch.where(self.any_value, self.temperature * self.threshold[:, None], per_value)
        given_token = per_value.log_softmax(-1)                                        # log p(v | t), [B, T, S, V]
        # the null token names nothing: `any` on filter slots, uniform over the values elsewhere
        uniform = (-real.sum(-1).float().log())[:, None].expand(-1, V_MAX).masked_fill(~real, neg)
        null = torch.where(self.any_value.any(-1)[:, None], torch.where(self.any_value, 0., neg), uniform)
        given_token = torch.cat([given_token, null.expand(B, 1, -1, -1)], 1)          # [B, T+1, S, V]
        # pointer prior: tokens naming a value of this slot's type, then learned query-key attention
        typed = per_value.masked_fill(~real, neg).amax(-1)                            # [B, T, S]
        states = self.decoder.kv_norm(hidden.float())
        keys = self.key(states)                                                        # [B, T, P]
        queries = self.query(slot_state)                                               # [B, S, P]
        scale = keys.shape[-1] ** -0.5
        attend = torch.einsum("bsp,btp->bts", queries, keys) * scale + self.type_weight * typed
        found = self.mentions(cosine, mask)
        # a slot reads a word that starts a mention of its own group, or a word naming nothing:
        # never the inside of another mention ("engine" in "left engine", "bus" in "regular bus")
        own = found[..., self.slot_group] > 0                                          # [B, T, S]
        attend = attend - 2 * self.temperature * (self.named[..., None] & ~own).float()
        weights = self.ordinal + self.ordinal_query(slot_state)                        # [B, S, F]
        features = ordinal_features(found, self.slot_group)
        learned = torch.einsum("btsf,bsf->bts", features, weights)[:, None]
        prior = torch.einsum("btsf,csf->bcts", features, self.postfix)                 # [B, C, T, S]
        attend = attend[:, None] + self.ordinal_gain * (learned + prior)
        attend = attend.masked_fill(mask[:, None, :, None] < 0.5, neg)
        C = attend.shape[1]
        null_logit = (queries @ self.null_key)[:, None] * scale + self.type_weight * self.temperature * self.threshold
        pointer = torch.cat([attend, null_logit[:, None].expand(-1, C, -1, -1)], 2).log_softmax(2)  # [B, C, T+1, S]
        copy = (pointer[..., None] + given_token[:, None]).logsumexp(2)               # [B, C, S, V]
        slots = copy + (torch.einsum("bsd,sdv->bsv", slot_state, self.slot_out) + self.slot_bias)[:, None]
        slots = slots.masked_fill(~self.value_mask, float("-inf"))
        if C > 1:
            slots = slots[:, self.skeleton_class]                                      # [B, K, S, V]
        else:
            slots = slots[:, 0]
        skeleton = self.skeleton(z[:, 0]) @ self.skeleton_features.T
        miss = self.arity_miss(found)
        # a hard rule (finite, so a question with no consistent skeleton stays well defined)
        skeleton = skeleton - self.arity_penalty * (miss > 0)
        # what the coverage prior needs: where each skeleton's slots point, and which tokens name a value
        reads = pointer[:, :, :T].exp()
        self.reads = (reads[:, self.skeleton_class] if C > 1 else reads[:, 0], found)
        return skeleton, slots


def coverage_loss(pointer: torch.Tensor, mentions: torch.Tensor, skel_logp: torch.Tensor, used: torch.Tensor,
                  slot_group: torch.Tensor) -> torch.Tensor:
    """Expected squared miscount of reads per mentioned word, under the skeleton law.

    Every word that names a value must be read by exactly one used slot of its group: a missed
    word (``red`` in a program with too few blocks) and a word read twice (two blocks copying
    ``rubber``) both cost. ``pointer [B, T, S]`` (or ``[B, K, T, S]`` per skeleton), ``mentions [B, T, G]``,
    ``used [K, S]``. Answer-free: it uses the question and the value lexicon only."""
    groups = F.one_hot(slot_group, mentions.shape[-1]).float()                         # [S, G]
    used = used.float().to(pointer.device)
    if pointer.dim() == 4:
        reads = torch.einsum("bkts,ks,sg->bktg", pointer, used, groups)
    else:
        reads = torch.einsum("bts,ks,sg->bktg", pointer, used, groups)
    miss = (mentions[:, None] * (reads - 1) ** 2).sum((2, 3))                          # [B, K]
    return (skel_logp.exp() * miss).sum(-1).mean()


def save_program_head(run: Path, head: ProgramHead, cfg: dict, inventory) -> None:
    """The run-dir contract every consumer reads: ``config.json`` (``model_path``, ``read_layer``, ``dim``,
    ``n_layers``), ``inventory.json`` (the ids the logits mean) and ``program_head.pt``."""
    from embedded_programs.superclevr.program.program_inventory import save_inventory
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.json").write_text(json.dumps(cfg, indent=1))
    save_inventory(inventory, run / "inventory.json")
    torch.save(head.state_dict(), run / "program_head.pt")


def load_program_head(run: Path, inventory, device) -> tuple[ProgramHead, dict]:
    """A saved program head and its config; refuses a head trained on another inventory."""
    run = Path(run)
    cfg = json.loads((run / "config.json").read_text())
    assert load_inventory(run / "inventory.json").keys == inventory.keys, "program head trained on another inventory"
    head = ProgramHead(n_skeletons=len(inventory.skeletons), dim=cfg["dim"], n_layers=cfg["n_layers"]).to(device)
    head.load_state_dict(torch.load(run / "program_head.pt", map_location=device))
    return head.eval(), cfg


__all__ = ["ANY_BIAS", "LexicalProgramHead", "ProgramHead", "coverage_loss", "ordinal_features", "skeleton_arity", "skeleton_features", "slot_groups", "slot_value_words", "load_program_head", "save_program_head"]

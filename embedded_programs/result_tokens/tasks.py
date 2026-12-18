"""Dataset-specific tensor interfaces for the shared in-pass result token.

These modules consume intermediate states and public input tensors. They never
receive an answer label, reference program or metric target.
"""
import torch
from torch import nn
from torch.nn import functional as F


class NumericFeatures(nn.Module):
    """Fixed decimal-place features of a solver's own mantissa/exponent result."""

    width = 1 + 19 * 10 + 10 * 10

    def __init__(self):
        super().__init__()
        self.register_buffer('powers', 10 ** torch.arange(19, dtype=torch.long))
        self.register_buffer('fraction_powers', 10 ** torch.arange(10, dtype=torch.long))

    def forward(self, mantissa, exponent):
        # Keep the solver's exact integer representation. The bridge learns how
        # its digit fields are spoken; there is no number-to-string runtime.
        digits = (mantissa.abs()[:, None] // self.powers) % 10
        exp_digits = (exponent.abs()[:, None] // self.fraction_powers) % 10
        return torch.cat([(mantissa.sign() + exponent.sign() / 4)[:, None].float(),
                          F.one_hot(digits, 10).flatten(1).float(),
                          F.one_hot(exp_digits, 10).flatten(1).float()], -1)


class ProgramResult(nn.Module):
    """Readout choice changes tensor arguments, never weights or public prompts."""

    readout = 'soft'


class ClutrrResult(ProgramResult):
    """Read flattened edge prompts, compose each chain, and broadcast its answer law."""

    def __init__(self, project, edge_head, executor, *, max_edges=10):
        super().__init__()
        self.project, self.edge_head, self.executor = project, edge_head, executor
        self.max_edges = max_edges

    def forward(self, hidden, input_ids, attention_mask, *, edge_groups, edge_indices, lengths):
        last = torch.where(attention_mask, torch.arange(hidden.shape[1], device=hidden.device), -1).max(-1).values
        features = self.project(hidden[torch.arange(len(last), device=hidden.device), last].float())
        edges = self.edge_head(features).beliefs
        if self.readout == 'commit':
            edges = F.one_hot(edges.argmax(-1), edges.shape[-1]).to(edges.dtype)
        packed = edges.new_zeros(len(lengths), self.max_edges, edges.shape[-1])
        packed = packed.index_put((edge_groups, edge_indices), edges)
        return self.executor(packed, lengths)[edge_groups]


class SatResult(ProgramResult):
    """Run the canonical condition detector, learned span head and compiled verdict beam."""

    def __init__(self, reader):
        super().__init__()
        # Keep only the tensor reader/program, never a second language-model forward.
        self.head, self.spans, self.dpll, self.k = reader.head, reader.spans, reader.dpll, reader.k

    def forward(self, hidden, input_ids, attention_mask, *, condition_count, preparation_valid):
        from embedded_programs.sat.reader.extractor import head_logits
        from embedded_programs.sat.reader.verdict_marginal import PairedSatReader

        starts, ends = self.spans(input_ids)
        logits, valid, *_ = head_logits(hidden, self.head, starts, ends)
        # Table 1 exported paired readouts, which include the committed formula in the beam.
        result = PairedSatReader.execute_beliefs(self, logits, valid, self.k,
            readout='commit' if self.readout == 'commit' else 'paired')
        p = result['argmax_verdict' if self.readout == 'commit' else 'p_sat']
        finite = torch.isfinite(p) & preparation_valid & (valid.sum(-1) == condition_count)
        p = p.nan_to_num(0.)
        # UNSAT comes first so argmax ties reproduce the published strict p_sat > .5.
        return torch.stack([(1-p)*finite, p*finite, (~finite).float()], -1)


class CubResult(ProgramResult):
    """Read image-token attributes and the fixed bird identifier's species distribution."""

    def __init__(self, reader, *, image_token_id, n_img):
        super().__init__()
        self.reader, self.image_token_id, self.n_img = reader, image_token_id, n_img

    def forward(self, hidden, input_ids, attention_mask):
        from embedded_programs.core.token_select import gather_masked_tokens

        states, mask = gather_masked_tokens(hidden,
            (input_ids == self.image_token_id) & attention_mask, self.n_img)
        # Reproduce the published frozen float16 feature cache before the float32 head.
        states = states.to(torch.float16).float()
        posterior = self.reader.head.posterior(states, mask.float(), self.reader.temperature)
        return self.reader.answer_law(posterior, mode=self.readout)


class ArithmeticResult(ProgramResult):
    """Read in-pass latent program slots, then execute the existing arithmetic head."""

    def __init__(self, head, extractor, norm):
        super().__init__()
        self.head, self.extractor, self.norm = head, extractor, norm
        self.features = NumericFeatures()

    def embed_prompt(self, embeddings, attention_mask, result_positions, *, step_positions):
        # Reuse the trained latent-token normalization using public prompt tokens
        # only; scored continuation embeddings cannot change a program slot.
        start = result_positions - self.head.n_latent
        prefix = (torch.arange(embeddings.shape[1], device=embeddings.device)[None]
                  < start[:, None]) & attention_mask.bool()
        widened, _, _ = self.head.inject_latent(embeddings, prefix.long())
        offset = torch.arange(self.head.n_latent, device=embeddings.device)[None]
        source = prefix.sum(1)[:, None] + offset
        latent = widened.gather(1, source[..., None].expand(-1, -1, embeddings.shape[-1]))
        destination = start[:, None] + offset
        return embeddings.scatter(1, destination[..., None].expand_as(latent), latent)

    def forward(self, hidden, input_ids, attention_mask, *, step_positions):
        positions, m, e, n = self.extractor(input_ids)
        normalized = self.norm(hidden)
        steps = self.head.gather_steps(normalized, step_positions)
        if self.readout == 'commit':
            from embedded_programs.gsm8k.space import committed_result
            outputs = self.head.read(normalized.float(), attention_mask, m, e, n,
                input_positions=positions, step_hidden=steps.float())
            result = committed_result(self.head.solver, outputs)
        else:
            result = self.head(normalized.float(), attention_mask, m, e, n,
                input_positions=positions, step_hidden=steps.float())['result']
        return torch.cat([self.features(result.answer_m, result.answer_e),
                          result.answer_valid[:, None].float()], -1)


class SuperClevrResult(ProgramResult):
    """Run learned program/part heads and the existing scene executor in the readback pass."""

    def __init__(self, program_head, part_reader, inventory, *, k=32, cover=0, cover_min=0.):
        super().__init__()
        self.program_head, self.part_reader, self.inventory = program_head, part_reader, inventory
        self.k, self.cover, self.cover_min = k, cover, cover_min
        self.part_space = part_reader.part_space

    def forward(self, hidden, input_ids, attention_mask, *, scene, crops, positions,
                crop_mask, shapes, image_rows, object_slots):
        from embedded_programs.superclevr.program.scene_belief import SceneBelief
        from embedded_programs.superclevr.reader.reader import ProgramBelief, mixture_law

        skeleton, slots = self.program_head(hidden, attention_mask, input_ids)
        belief = ProgramBelief(skeleton.log_softmax(-1), slots.log_softmax(-1))
        parts = scene.attrs.new_zeros(*scene.presence.shape, len(self.part_reader.part_space.names),
                                     self.part_reader.part_space.n_states)
        parts[..., 0] = 1.
        if len(crops):
            laws = self.part_reader.head(crops, positions, crop_mask, shapes)
            parts = parts.index_put((image_rows, object_slots), laws)
        scene = SceneBelief(scene.presence, scene.attrs, scene.rel, parts)
        if self.readout == 'commit':
            from embedded_programs.superclevr.space import SuperClevrSpaceModel
            return SuperClevrSpaceModel.commit(self, {'scene': scene, 'program': belief}).mass
        return mixture_law(self.inventory, scene, belief, part_space=self.part_reader.part_space,
                           k=self.k, cover=self.cover, cover_min=self.cover_min).mass

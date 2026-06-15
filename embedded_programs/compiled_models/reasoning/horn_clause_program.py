"""
Program bridge for Horn-clause NLI reasoning embedded in transformer LMs.

FactClassifier reads hidden states at known entity/predicate positions to produce
SoftBCPInputs; SoftBCPEngine provides training gradients while HardMatrixEngine
provides exact inference answers.

Supports split-layer operation: FactClassifier runs at an early layer (e.g. 4)
for stronger lexical signal, while the inference engines and logit boosting run
at a late layer (e.g. 10).

Model-agnostic: pass hidden_dim to FrozenHornClauseProgram for non-GPT-2 models.
Architecture-specific block wrappers live in gpt2_horn_clause_program.py and
qwen_horn_clause_program.py.
"""
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from embedded_programs.compiled_models.reasoning.fact_classifier import FactClassifier
from embedded_programs.compiled_models.reasoning.hard_matrix_engine import HardMatrixEngine
from embedded_programs.compiled_models.reasoning.soft_bcp_engine import SoftBCPEngine, SoftBCPInputs, SoftBCPOutput

GPT2_DIM = 768
LABELS = ("Yes", "No", "Unknown")
LABEL_TO_INDEX = {label: idx for idx, label in enumerate(LABELS)}


class FrozenHornClauseProgram(nn.Module):
    """
    Bridge between GPT-2 hidden states and Horn-clause inference via FactClassifier.

    FactClassifier extracts structured inputs at known entity/predicate positions;
    SoftBCPEngine runs differentiable forward chaining for training;
    HardMatrixEngine discretizes and solves for inference answers.

    Supports split-layer mode: call extract() at an early layer, then
    infer() at a late layer. The single-layer forward() does both.
    """

    def __init__(self, hidden_dim: int = GPT2_DIM):
        super().__init__()
        self.fact_classifier = FactClassifier(hidden_dim=hidden_dim)
        self.soft_engine = SoftBCPEngine()
        self.hard_engine = HardMatrixEngine()
        self.register_buffer("logit_boost", torch.tensor(10.0))
        self.beta: float = 15.0

        self.enable_hard_rules: bool = False  # Set True after rule heads converge

        self.last_answers: dict[int, tuple[int, int]] | None = None
        self.last_soft_logits: torch.Tensor | None = None
        self.last_soft_output: SoftBCPOutput | None = None
        self.last_bcp_inputs: SoftBCPInputs | None = None

    def _get_active_inputs(self, context: dict[str, Any] | None):
        """Parse context and return (active_indices, entity_positions, pred_positions) or None."""
        if context is None:
            return None
        is_nli = context.get("is_nli")
        if is_nli is None or not bool(is_nli.any().item()):
            return None
        active = torch.where(is_nli)[0]
        if len(active) == 0:
            return None

        all_entity_positions = context.get("_entity_positions", {})
        all_pred_positions = context.get("_predicate_positions", {})
        entity_positions: list[list[int]] = []
        pred_positions: list[list[int]] = []
        for batch_idx in active.tolist():
            entity_positions.append(all_entity_positions.get(batch_idx, []))
            pred_positions.append(all_pred_positions.get(batch_idx, []))
        return active, entity_positions, pred_positions

    def extract(self, hidden_states: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        """Run FactClassifier on hidden states (early layer). Stores bcp_inputs."""
        self.last_answers = {}
        self.last_soft_logits = None
        self.last_soft_output = None
        self.last_bcp_inputs = None
        self._last_entity_positions_context = {}

        parsed = self._get_active_inputs(context)
        if parsed is None:
            return hidden_states

        active, entity_positions, pred_positions = parsed
        active_hidden = hidden_states[active]
        active_mask = context["attention_mask"][active]

        # Store entity positions keyed by batch_idx for attention supervision
        for local_idx, batch_idx in enumerate(active.tolist()):
            self._last_entity_positions_context[batch_idx] = entity_positions[local_idx]

        active_pred_positions = context["prediction_positions"][active]
        bcp_inputs = self.fact_classifier(
            active_hidden, active_mask, entity_positions, pred_positions,
            prediction_positions=active_pred_positions,
        )
        self.last_bcp_inputs = bcp_inputs
        return hidden_states

    def infer(self, hidden_states: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        """Run soft/hard engines on previously extracted bcp_inputs (late layer)."""
        if self.last_bcp_inputs is None:
            return hidden_states

        parsed = self._get_active_inputs(context)
        if parsed is None:
            return hidden_states

        active = parsed[0]
        bcp_inputs = self.last_bcp_inputs

        # Soft path (for training loss)
        output = self.soft_engine(bcp_inputs, beta=self.beta)
        self.last_soft_logits = output.answer_logits
        self.last_soft_output = output

        # Hard path (for answer + logit boost)
        hard_tt = (bcp_inputs.truth_table.detach() > 0.5).float().cpu().numpy()
        q_ent = bcp_inputs.query_entity.detach().argmax(dim=-1).cpu().tolist()
        q_pred = bcp_inputs.query_pred.detach().argmax(dim=-1).cpu().tolist()

        # Rule propagation: use discretized FactClassifier rule outputs when
        # enable_hard_rules is set (after rule heads have converged via
        # rule_classification_loss). Otherwise depth-0 lookup only.
        if self.enable_hard_rules:
            hard_W_rule = (bcp_inputs.W_rule.detach() > 0.5).float().cpu().numpy()
            hard_W_cons = (bcp_inputs.W_cons.detach() > 0.5).float().cpu().numpy()
            hard_thresholds = bcp_inputs.thresholds.detach().cpu().numpy()
            n_steps = 10
        else:
            n_preds = hard_tt.shape[2] // 2
            hard_W_rule = np.zeros((hard_tt.shape[0], 2 * n_preds, 1))
            hard_W_cons = np.zeros((hard_tt.shape[0], 1, 2 * n_preds))
            hard_thresholds = np.ones((hard_tt.shape[0], 1))
            n_steps = 0

        for local_idx, batch_idx in enumerate(active.tolist()):
            answer = self.hard_engine.solve(
                hard_tt[local_idx], hard_W_rule[local_idx], hard_W_cons[local_idx],
                hard_thresholds[local_idx], q_ent[local_idx], q_pred[local_idx],
                n_steps=n_steps,
            )
            pred_pos = int(context["prediction_positions"][batch_idx, 0].item())
            self.last_answers[batch_idx] = (answer, pred_pos)

        return hidden_states

    def forward(self, hidden_states: torch.Tensor, context: dict[str, Any] | None) -> torch.Tensor:
        """Single-layer mode: extract + infer in one call (backward compat)."""
        self.extract(hidden_states, context)
        return self.infer(hidden_states, context)

    def _device(self) -> torch.device:
        return self.logit_boost.device

    def soft_answer_loss(self, oracle_answers: dict[int, int]) -> torch.Tensor:
        """Decomposed loss between SoftBCPEngine two-headed outputs and oracle labels."""
        if self.last_soft_output is None or not oracle_answers:
            return torch.tensor(0.0, device=self._device())
        is_nli = self._last_is_nli
        active = torch.where(is_nli)[0].tolist()
        targets: list[int] = []
        indices: list[int] = []
        for local_idx, batch_idx in enumerate(active):
            if batch_idx in oracle_answers:
                indices.append(local_idx)
                targets.append(oracle_answers[batch_idx])
        if not indices:
            return torch.tensor(0.0, device=self._device())
        return 0.3 * self._decomposed_loss(self.last_soft_output, indices, targets) + 0.7 * self._combined_loss(self.last_soft_output, indices, targets)

    def _decomposed_loss(
        self,
        output: SoftBCPOutput,
        indices: list[int],
        targets: list[int],
    ) -> torch.Tensor:
        device = output.known_logits.device
        known_targets = torch.tensor(
            [0 if t < 2 else 1 for t in targets], device=device,
        )
        known_logits = output.known_logits[indices]
        known_loss = F.cross_entropy(known_logits, known_targets, label_smoothing=0.05)

        known_example_indices = [i for i, t in enumerate(targets) if t < 2]
        if known_example_indices:
            pol_local = [indices[i] for i in known_example_indices]
            pol_logits = output.polarity_logits[pol_local]
            pol_targets = torch.tensor(
                [targets[i] for i in known_example_indices], device=device,
            )
            polarity_loss = F.cross_entropy(pol_logits, pol_targets, label_smoothing=0.05)
        else:
            polarity_loss = torch.tensor(0.0, device=device)

        return known_loss + polarity_loss

    def _combined_loss(
        self,
        output: SoftBCPOutput,
        indices: list[int],
        targets: list[int],
    ) -> torch.Tensor:
        target_tensor = torch.tensor(targets, device=output.answer_logits.device)
        return F.nll_loss(output.answer_logits[indices], target_tensor)

    def text_answer_loss(self, text_answers: dict[int, int]) -> torch.Tensor:
        """Decomposed loss using text-derived labels instead of oracle labels."""
        if self.last_soft_output is None or not text_answers:
            return torch.tensor(0.0, device=self._device())
        is_nli = self._last_is_nli
        active = torch.where(is_nli)[0].tolist()
        targets: list[int] = []
        indices: list[int] = []
        for local_idx, batch_idx in enumerate(active):
            if batch_idx in text_answers:
                indices.append(local_idx)
                targets.append(text_answers[batch_idx])
        if not indices:
            return torch.tensor(0.0, device=self._device())
        return 0.3 * self._decomposed_loss(self.last_soft_output, indices, targets) + 0.7 * self._combined_loss(self.last_soft_output, indices, targets)

    def fact_classification_loss(
        self,
        oracle_targets: dict[int, tuple],
        pos_weight: float = 1.0,
    ) -> torch.Tensor:
        """Supervise known gate and polarity logits directly.

        oracle_targets: {batch_idx: (known_target, polarity_target, known_mask, polarity_mask)}
        or legacy format {batch_idx: (target_tt, mask)} for backward compat.
        Supervises raw logits for clean gradient flow to both bilinear scorers.
        """
        if self.last_bcp_inputs is None or not oracle_targets:
            return torch.tensor(0.0, device=self._device())

        known_logits = self.fact_classifier.last_known_logits   # (n_active, K, P)
        fact_logits = self.fact_classifier.last_fact_logits      # (n_active, K, P)
        is_nli = self._last_is_nli
        active = torch.where(is_nli)[0].tolist()
        dev = self._device()

        losses = []
        for local_idx, batch_idx in enumerate(active):
            if batch_idx not in oracle_targets:
                continue
            entry = oracle_targets[batch_idx]
            if len(entry) == 4:
                known_target, polarity_target, known_mask, polarity_mask = entry
            else:
                # Legacy 2-tuple format: (target_tt, mask) — fall back to old behavior
                target_tt, mask = entry
                target_tt = target_tt.to(dev, dtype=torch.float32)
                mask = mask.to(dev, dtype=torch.float32)
                pred_tt = self.last_bcp_inputs.truth_table[local_idx].float()
                pred_tt = torch.where(torch.isfinite(pred_tt), pred_tt, torch.zeros_like(pred_tt))
                pred_tt = pred_tt.clamp(1e-7, 1.0 - 1e-7)
                cell_weight = mask * torch.where(target_tt > 0.5, pos_weight, 1.0)
                with torch.amp.autocast('cuda', enabled=False):
                    cell_loss = F.binary_cross_entropy(pred_tt, target_tt, weight=cell_weight, reduction='sum')
                cell_loss = cell_loss / cell_weight.sum().clamp(min=1)
                losses.append(cell_loss)
                continue

            known_target = known_target.to(dev, dtype=torch.float32)
            polarity_target = polarity_target.to(dev, dtype=torch.float32)
            known_mask = known_mask.to(dev, dtype=torch.float32)
            polarity_mask = polarity_mask.to(dev, dtype=torch.float32)

            kl = known_logits[local_idx]  # (K, P)
            fl = fact_logits[local_idx]    # (K, P)

            # Known loss: BCE on raw known_logits, weighted by known_mask
            # Up-weight positive (known=1) cells to counteract sparsity
            known_weight = known_mask * torch.where(known_target > 0.5, pos_weight, 1.0)
            with torch.amp.autocast('cuda', enabled=False):
                known_loss = F.binary_cross_entropy_with_logits(
                    kl.float(), known_target, weight=known_weight, reduction='sum',
                )
            known_loss = known_loss / known_weight.sum().clamp(min=1)

            # Polarity loss: BCE on raw fact_logits, only where fact is stated
            pol_weight_sum = polarity_mask.sum().clamp(min=1)
            with torch.amp.autocast('cuda', enabled=False):
                polarity_loss = F.binary_cross_entropy_with_logits(
                    fl.float(), polarity_target, weight=polarity_mask, reduction='sum',
                )
            polarity_loss = polarity_loss / pol_weight_sum

            losses.append(known_loss + polarity_loss)

        if not losses:
            return torch.tensor(0.0, device=self._device())
        return torch.stack(losses).mean()

    def rule_classification_loss(
        self,
        oracle_rule_targets: dict[int, tuple],
        pos_weight: float = 1.0,
    ) -> torch.Tensor:
        """Supervise rule/cons heads and thresholds against oracle rule matrices.

        oracle_rule_targets: {batch_idx: (rule_target_pos, rule_target_neg,
                              cons_target_pos, cons_target_neg,
                              threshold_target,
                              rule_mask, cons_mask, threshold_mask)}
        """
        if self.last_bcp_inputs is None or not oracle_rule_targets:
            return torch.tensor(0.0, device=self._device())

        is_nli = self._last_is_nli
        active = torch.where(is_nli)[0].tolist()
        dev = self._device()

        rule_logits_pos = self.fact_classifier.last_rule_logits_pos   # (n_active, P, n_rules)
        rule_logits_neg = self.fact_classifier.last_rule_logits_neg   # (n_active, P, n_rules)
        cons_logits_pos = self.fact_classifier.last_cons_logits_pos   # (n_active, P, n_rules)
        cons_logits_neg = self.fact_classifier.last_cons_logits_neg   # (n_active, P, n_rules)

        losses = []
        thresh_losses = []
        for local_idx, batch_idx in enumerate(active):
            if batch_idx not in oracle_rule_targets:
                continue
            (rt_pos, rt_neg, ct_pos, ct_neg,
             thresh_target, rule_mask, cons_mask, thresh_mask) = oracle_rule_targets[batch_idx]

            rt_pos = rt_pos.to(dev, dtype=torch.float32)
            rt_neg = rt_neg.to(dev, dtype=torch.float32)
            ct_pos = ct_pos.to(dev, dtype=torch.float32)
            ct_neg = ct_neg.to(dev, dtype=torch.float32)
            thresh_target = thresh_target.to(dev, dtype=torch.float32)
            rule_mask = rule_mask.to(dev, dtype=torch.float32)
            cons_mask = cons_mask.to(dev, dtype=torch.float32)
            thresh_mask = thresh_mask.to(dev, dtype=torch.float32)

            # Rule antecedent loss: BCE with logits, shape (P, n_rules)
            rl_pos = rule_logits_pos[local_idx]  # (P, n_rules)
            rl_neg = rule_logits_neg[local_idx]  # (P, n_rules)
            rule_weight_pos = rule_mask * torch.where(rt_pos > 0.5, pos_weight, 1.0)
            rule_weight_neg = rule_mask * torch.where(rt_neg > 0.5, pos_weight, 1.0)
            with torch.amp.autocast('cuda', enabled=False):
                rule_loss_pos = F.binary_cross_entropy_with_logits(
                    rl_pos.float(), rt_pos, weight=rule_weight_pos, reduction='sum',
                )
                rule_loss_neg = F.binary_cross_entropy_with_logits(
                    rl_neg.float(), rt_neg, weight=rule_weight_neg, reduction='sum',
                )
            rule_denom = (rule_weight_pos.sum() + rule_weight_neg.sum()).clamp(min=1)
            losses.append((rule_loss_pos + rule_loss_neg) / rule_denom)

            # Consequent loss: cons_logits is (P, n_rules), target is (n_rules, P) → transpose logits
            cl_pos = cons_logits_pos[local_idx].T  # (n_rules, P)
            cl_neg = cons_logits_neg[local_idx].T  # (n_rules, P)
            cons_weight_pos = cons_mask * torch.where(ct_pos > 0.5, pos_weight, 1.0)
            cons_weight_neg = cons_mask * torch.where(ct_neg > 0.5, pos_weight, 1.0)
            with torch.amp.autocast('cuda', enabled=False):
                cons_loss_pos = F.binary_cross_entropy_with_logits(
                    cl_pos.float(), ct_pos, weight=cons_weight_pos, reduction='sum',
                )
                cons_loss_neg = F.binary_cross_entropy_with_logits(
                    cl_neg.float(), ct_neg, weight=cons_weight_neg, reduction='sum',
                )
            cons_denom = (cons_weight_pos.sum() + cons_weight_neg.sum()).clamp(min=1)
            losses.append((cons_loss_pos + cons_loss_neg) / cons_denom)

            # Threshold loss: MSE on softplus(threshold_logits) vs oracle
            pred_thresholds = F.softplus(self.fact_classifier.threshold_logits)
            with torch.amp.autocast('cuda', enabled=False):
                t_loss = ((pred_thresholds.float() - thresh_target) ** 2 * thresh_mask).sum()
            t_denom = thresh_mask.sum().clamp(min=1)
            thresh_losses.append(t_loss / t_denom)

        if not losses:
            return torch.tensor(0.0, device=self._device())
        total = torch.stack(losses).mean()
        if thresh_losses:
            total = total + torch.stack(thresh_losses).mean()
        return total

    def rule_sparsity_loss(self) -> torch.Tensor:
        """Binary entropy on W_rule/W_cons: pushes cells toward 0 or 1."""
        if self.last_bcp_inputs is None:
            return torch.tensor(0.0, device=self._device())
        eps = 1e-7
        def binary_entropy(W):
            return -(W * (W + eps).log() + (1 - W) * (1 - W + eps).log())
        return binary_entropy(self.last_bcp_inputs.W_rule).mean() \
             + binary_entropy(self.last_bcp_inputs.W_cons).mean()

    def query_classification_loss(self, query_targets: dict[int, tuple[int, int]]) -> torch.Tensor:
        """Direct CE loss on query_entity and query_pred predictions.

        Uses pre-softmax logits from FactClassifier for numerical stability
        (avoids log(softmax(x)) which can produce -inf in bfloat16).

        query_targets: {batch_idx: (entity_slot_idx, pred_slot_idx)}
        """
        if self.last_bcp_inputs is None or not query_targets:
            return torch.tensor(0.0, device=self._device())
        is_nli = self._last_is_nli
        active = torch.where(is_nli)[0].tolist()

        # Get pre-softmax logits and validity masks from the FactClassifier
        ent_raw_logits = self.fact_classifier.last_query_entity_logits  # (n_active, n_entity_slots)
        pred_raw_logits = self.fact_classifier.last_query_pred_logits  # (n_active, 2*n_pred_slots)
        ent_mask = self.fact_classifier.last_entity_mask  # (n_active, n_entity_slots)
        pred_mask = self.fact_classifier.last_pred_mask  # (n_active, n_pred_slots)

        ent_logits_list, ent_targets = [], []
        pred_logits_list, pred_targets = [], []

        for local_idx, batch_idx in enumerate(active):
            if batch_idx not in query_targets:
                continue
            ent_target, pred_target = query_targets[batch_idx]
            # Only supervise if the target slot has a valid position
            if ent_target >= 0 and ent_target < ent_mask.shape[1] and ent_mask[local_idx, ent_target] > 0:
                ent_logits_list.append(ent_raw_logits[local_idx])
                ent_targets.append(ent_target)
            n_pred_slots = pred_mask.shape[1]
            pred_slot = pred_target if pred_target < n_pred_slots else pred_target - n_pred_slots
            if pred_target >= 0 and 0 <= pred_slot < n_pred_slots and pred_mask[local_idx, pred_slot] > 0:
                pred_logits_list.append(pred_raw_logits[local_idx])
                pred_targets.append(pred_target)

        loss = torch.tensor(0.0, device=self._device())
        if ent_logits_list:
            ent_logits = torch.stack(ent_logits_list).float()
            ent_tgt = torch.tensor(ent_targets, device=self._device())
            loss = loss + F.cross_entropy(ent_logits, ent_tgt)
        if pred_logits_list:
            pred_logits = torch.stack(pred_logits_list).float()
            pred_tgt = torch.tensor(pred_targets, device=self._device())
            loss = loss + F.cross_entropy(pred_logits, pred_tgt)
        return loss


    def attention_supervision_loss(
        self,
        oracle_targets: dict[int, tuple[torch.Tensor, torch.Tensor]],
        predicate_positions: dict[int, list[int]],
    ) -> torch.Tensor:
        """Loss encouraging entity positions to attend to their true predicate tokens.

        For each entity with oracle predicate j = 1, the attention weight at
        (entity_pos, pred_positions[j]) should be high. Uses KL divergence
        between predicted attention and a target distribution concentrated on
        the true-predicate positions.

        Uses the last (deepest) context layer's attention weights.
        """
        if self.last_bcp_inputs is None or not oracle_targets:
            return torch.tensor(0.0, device=self._device())
        attn_weights_list = self.fact_classifier.last_attn_weights
        if not attn_weights_list:
            return torch.tensor(0.0, device=self._device())

        # Use last context layer's attention: (n_active, S, S)
        attn = attn_weights_list[-1]
        is_nli = self._last_is_nli
        active = torch.where(is_nli)[0].tolist()
        dev = self._device()

        losses = []
        for local_idx, batch_idx in enumerate(active):
            if batch_idx not in oracle_targets or batch_idx not in predicate_positions:
                continue
            target_tt, mask = oracle_targets[batch_idx]
            pred_pos = predicate_positions[batch_idx]  # list of 14 positions (-1 if not found)

            # For each entity that has a valid position
            entity_positions = []
            ctx = getattr(self, '_last_entity_positions_context', None)
            if ctx is not None:
                entity_positions = ctx.get(batch_idx, [])
            else:
                # Fall back: read from the stored context
                ep = getattr(self, '_last_extract_context', {})
                entity_positions = ep.get('_entity_positions', {}).get(batch_idx, [])

            if not entity_positions:
                continue

            n_pred = 14  # N_PRED
            S = attn.shape[-1]

            for ent_i, ent_pos in enumerate(entity_positions):
                if ent_pos < 0 or ent_pos >= S:
                    continue
                if ent_i >= target_tt.shape[0]:
                    continue

                # Find predicate positions where this entity has a true fact
                true_pred_positions = []
                for p_i in range(n_pred):
                    if mask[ent_i, p_i] > 0.5 and target_tt[ent_i, p_i] > 0.5:
                        pp = pred_pos[p_i] if p_i < len(pred_pos) else -1
                        if 0 <= pp < S:
                            true_pred_positions.append(pp)

                if not true_pred_positions:
                    continue

                # Build target: uniform over true predicate positions
                target_dist = torch.zeros(S, device=dev, dtype=torch.float32)
                for pp in true_pred_positions:
                    target_dist[pp] = 1.0
                target_dist = target_dist / target_dist.sum()

                # Predicted attention at this entity position
                pred_attn = attn[local_idx, ent_pos, :S].float()
                pred_attn = pred_attn.clamp(min=1e-8)
                pred_attn = pred_attn / pred_attn.sum()

                # Cross-entropy loss: -sum(target * log(pred))
                loss = -(target_dist * torch.log(pred_attn)).sum()
                losses.append(loss)

        if not losses:
            return torch.tensor(0.0, device=self._device())
        return torch.stack(losses).mean()



from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GPT2LMHeadModel

from embedded_programs.compiled_models.arc.arc_grid_codec import ARCGridDecoder, ARCGridEncoder
from embedded_programs.compiled_models.arc.arc_program_selector import (
    ARCProgramSelector,
    MAX_COMPOSITION_STEPS,
)
from embedded_programs.compiled_models.arc.grid_primitives import (
    MAX_PARAM_DIM,
    NUM_COLORS,
    NUM_PRIMITIVES,
    build_primitive_library,
)
from embedded_programs.compiled_models.arc.verification import (
    VerificationProxy,
    VerificationScorer,
)
from embedded_programs.constants import DEFAULT_LAYER_INDEX, GPT2_DIM
from embedded_programs.data.arc import NUM_COLORS as ARC_NUM_COLORS


class ARCEmbeddedProgram(nn.Module):
    def __init__(
        self,
        hidden_dim: int = GPT2_DIM,
        n_primitives: int = NUM_PRIMITIVES,
        max_steps: int = MAX_COMPOSITION_STEPS,
    ):
        super().__init__()
        self.grid_encoder = ARCGridEncoder(hidden_dim)
        self.grid_decoder = ARCGridDecoder(hidden_dim)
        self.program_selector = ARCProgramSelector(
            hidden_dim=hidden_dim,
            n_primitives=n_primitives,
            max_steps=max_steps,
        )
        self.primitive_library = build_primitive_library()
        self.verification_proxy = VerificationProxy(
            n_primitives=n_primitives, max_steps=max_steps,
        )
        self.max_steps = max_steps
        self.use_verification = True
        self.verification_lambda = 1.0

        self.last_predicted_grids: dict[int, torch.Tensor] = {}
        self.last_encoder_logits: dict[int, torch.Tensor] = {}
        self.last_primitive_logits: dict[int, torch.Tensor] = {}
        self.last_pooled: dict[int, torch.Tensor] = {}

    def _extract_gsep_descriptors(
        self,
        hidden_states: torch.Tensor,
        gsep_positions: list[int],
    ) -> torch.Tensor:
        if not gsep_positions:
            return hidden_states[:1].unsqueeze(0)
        indices = [p for p in gsep_positions if p < hidden_states.shape[0]]
        if not indices:
            return hidden_states[:1].unsqueeze(0)
        return hidden_states[indices].unsqueeze(0)

    def execute_standalone(
        self,
        input_grid_oh: torch.Tensor,
        primitive_indices: list[int],
        primitive_params_list: list[torch.Tensor | None],
    ) -> torch.Tensor:
        grid = input_grid_oh.unsqueeze(0) if input_grid_oh.dim() == 3 else input_grid_oh
        B = grid.shape[0]
        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            with torch.no_grad():
                for step_idx, prim_idx in enumerate(primitive_indices):
                    if step_idx >= self.max_steps:
                        break
                    prim = self.primitive_library[prim_idx]
                    params = primitive_params_list[step_idx] if step_idx < len(primitive_params_list) else None
                    if params is not None and params.dim() == 1:
                        params = params.unsqueeze(0).expand(B, -1)
                    grid = prim(grid, params)
            return grid
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def _execute_program(
        self,
        input_grid: torch.Tensor,
        primitive_logits: torch.Tensor,
        primitive_params: torch.Tensor,
        step_mask: torch.Tensor,
        differentiable: bool = False,
    ) -> torch.Tensor:
        grid = input_grid
        B = grid.shape[0]

        prev_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for step in range(self.max_steps):
                gate = step_mask[:, step]
                step_logits = primitive_logits[:, step]
                step_params = primitive_params[:, step]
                prim_probs = F.softmax(step_logits, dim=-1)
                hard_idx = prim_probs.argmax(dim=-1)

                if differentiable:
                    N_PRIMS = len(self.primitive_library)
                    TOP_K = min(6, N_PRIMS)
                    topk_vals, topk_ids = torch.topk(step_logits, TOP_K, dim=-1)
                    topk_probs = F.softmax(topk_vals, dim=-1)
                    topk_hard_idx = topk_probs.argmax(dim=-1)

                    _QUADRATIC_PRIMS = {"flood_fill", "connected_components"}
                    grid_cells = grid.shape[1] * grid.shape[2]
                    all_outputs = []
                    target_h, target_w = grid.shape[1], grid.shape[2]
                    for k in range(TOP_K):
                        p_idx = int(topk_ids[0, k].item())
                        prim = self.primitive_library[p_idx]
                        if getattr(prim, "name", "") in _QUADRATIC_PRIMS and grid_cells > 900:
                            p_out = grid.clone()
                        else:
                            p_out = prim(grid, step_params)
                        ph, pw = p_out.shape[1], p_out.shape[2]
                        target_h = max(target_h, ph)
                        target_w = max(target_w, pw)
                        all_outputs.append(p_out)

                    for i in range(len(all_outputs)):
                        p_out = all_outputs[i]
                        if p_out.shape[1] < target_h or p_out.shape[2] < target_w:
                            padded = torch.zeros(B, target_h, target_w, NUM_COLORS, device=grid.device, dtype=grid.dtype)
                            padded[:, :p_out.shape[1], :p_out.shape[2]] = p_out
                            all_outputs[i] = padded

                    stacked = torch.stack(all_outputs, dim=1)
                    weights = topk_probs.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                    soft_result = (stacked * weights).sum(dim=1)

                    hard_one_hot = F.one_hot(topk_hard_idx, TOP_K).float()
                    hard_weights = hard_one_hot.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
                    hard_result = (stacked * hard_weights).sum(dim=1)

                    result = hard_result + soft_result - soft_result.detach()
                    max_h, max_w = target_h, target_w
                else:
                    with torch.no_grad():
                        selected_set = hard_idx.unique().tolist()
                        per_sample_out = [None] * B
                        for p_idx in selected_set:
                            mask_b = (hard_idx == p_idx).nonzero(as_tuple=True)[0]
                            sub_grid = grid[mask_b]
                            sub_params = step_params[mask_b]
                            p_out = self.primitive_library[p_idx](sub_grid, sub_params)
                            for i, bi in enumerate(mask_b.tolist()):
                                per_sample_out[bi] = p_out[i]

                        max_h = max(o.shape[0] for o in per_sample_out)
                        max_w = max(o.shape[1] for o in per_sample_out)
                        max_h = max(max_h, grid.shape[1])
                        max_w = max(max_w, grid.shape[2])
                        result = torch.zeros(B, max_h, max_w, NUM_COLORS, device=grid.device, dtype=grid.dtype)
                        for bi, o in enumerate(per_sample_out):
                            result[bi, :o.shape[0], :o.shape[1]] = o

                if grid.shape[1] != max_h or grid.shape[2] != max_w:
                    new_grid = torch.zeros(B, max_h, max_w, NUM_COLORS, device=grid.device, dtype=grid.dtype)
                    new_grid[:, :grid.shape[1], :grid.shape[2]] = grid
                    grid = new_grid

                gate_expanded = gate.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1).expand_as(result)
                grid = grid * (1 - gate_expanded) + result * gate_expanded

            return grid
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_tf32

    def forward(
        self,
        hidden_states: torch.Tensor,
        context: dict[str, Any] | None,
    ) -> torch.Tensor:
        self.last_predicted_grids = {}
        self.last_encoder_logits = {}
        self.last_primitive_logits = {}
        self.last_pooled = {}

        if context is None:
            return hidden_states

        is_arc = context.get("is_arc")
        if is_arc is None or not is_arc.any():
            return hidden_states

        meta_list = context.get("_meta", [])
        batch_size = hidden_states.shape[0]
        device = hidden_states.device

        active_indices = []
        active_metas = []
        for b in range(batch_size):
            if is_arc[b] and b < len(meta_list):
                active_indices.append(b)
                active_metas.append(meta_list[b])

        if not active_indices:
            return hidden_states

        descriptor_list = []
        max_desc_len = 0
        for b, meta in zip(active_indices, active_metas):
            gsep_positions = meta.get("gsep_positions", [])
            indices = [p for p in gsep_positions if p < hidden_states.shape[1]]
            if not indices:
                indices = [0]
            descriptor_list.append(hidden_states[b, indices].detach())
            max_desc_len = max(max_desc_len, len(indices))

        padded_descs = torch.zeros(len(active_indices), max_desc_len, hidden_states.shape[-1], device=device, dtype=hidden_states.dtype)
        desc_mask = torch.zeros(len(active_indices), max_desc_len, device=device, dtype=torch.bool)
        for i, desc in enumerate(descriptor_list):
            padded_descs[i, :desc.shape[0]] = desc
            desc_mask[i, :desc.shape[0]] = True

        all_prim_logits, all_prim_params, all_step_mask, all_pooled = self.program_selector(padded_descs, desc_mask)

        if self.use_verification:
            for i, (b, meta) in enumerate(zip(active_indices, active_metas)):
                train_pairs_raw = meta.get("train_pairs", [])
                if train_pairs_raw:
                    train_pairs_oh = []
                    for inp_grid, out_grid in train_pairs_raw:
                        inp_t = torch.tensor(inp_grid, device=device, dtype=torch.long)
                        out_t = torch.tensor(out_grid, device=device, dtype=torch.long)
                        inp_oh = F.one_hot(inp_t, NUM_COLORS).float()
                        out_oh = F.one_hot(out_t, NUM_COLORS).float()
                        train_pairs_oh.append((inp_oh, out_oh))

                    v_features = VerificationScorer.score(
                        all_prim_logits[i:i+1],
                        all_prim_params[i:i+1],
                        all_step_mask[i:i+1],
                        train_pairs_oh,
                        self.primitive_library,
                        self.max_steps,
                    )

                    adjustments = self.verification_proxy(
                        all_pooled[i:i+1], v_features,
                    )
                    all_prim_logits[i:i+1] = all_prim_logits[i:i+1] + self.verification_lambda * adjustments

        for i, b in enumerate(active_indices):
            self.last_primitive_logits[b] = all_prim_logits[i:i+1]
            self.last_pooled[b] = all_pooled[i:i+1]

        grids_to_execute = []
        grid_batch_map = []
        for i, (b, meta) in enumerate(zip(active_indices, active_metas)):
            test_input_grid = meta.get("test_input_grid")
            if test_input_grid is None:
                continue
            grid_t = torch.tensor(test_input_grid, device=device, dtype=torch.long)
            grid_oh = F.one_hot(grid_t, NUM_COLORS).float()
            grids_to_execute.append(grid_oh)
            grid_batch_map.append((i, b))

        if grids_to_execute:
            max_gh = max(g.shape[0] for g in grids_to_execute)
            max_gw = max(g.shape[1] for g in grids_to_execute)
            batched_grids = torch.zeros(len(grids_to_execute), max_gh, max_gw, NUM_COLORS, device=device)
            for j, g in enumerate(grids_to_execute):
                batched_grids[j, :g.shape[0], :g.shape[1]] = g

            sel_indices = [i for i, b in grid_batch_map]
            batched_logits = all_prim_logits[sel_indices]
            batched_params = all_prim_params[sel_indices]
            batched_mask = all_step_mask[sel_indices]

            predicted = self._execute_program(batched_grids, batched_logits, batched_params, batched_mask)

            for j, (_, b) in enumerate(grid_batch_map):
                self.last_predicted_grids[b] = predicted[j]

        all_cell_hidden = []
        all_cell_targets_info = []
        for i, (b, meta) in enumerate(zip(active_indices, active_metas)):
            test_positions = meta.get("grid_positions", [])
            test_start = meta.get("test_input_start", 0)
            answer_start = meta.get("answer_start", len(test_positions))
            test_grid_positions = [p for p in test_positions if test_start <= p < answer_start]
            if test_grid_positions:
                cell_hidden = hidden_states[b, test_grid_positions].detach()
                all_cell_hidden.append(cell_hidden)
                all_cell_targets_info.append((b, cell_hidden.shape[0]))

        if all_cell_hidden:
            cat_hidden = torch.cat(all_cell_hidden, dim=0)
            cat_logits = self.grid_encoder.classify_colors(cat_hidden)
            offset = 0
            for b, n in all_cell_targets_info:
                self.last_encoder_logits[b] = cat_logits[offset:offset + n]
                offset += n

        return hidden_states

    def encoder_supervision_loss(self, batch: dict[str, Any]) -> torch.Tensor:
        device = next(self.parameters()).device
        if not self.last_encoder_logits:
            return torch.tensor(0.0, device=device)
        total_loss = torch.tensor(0.0, device=device)
        count = 0
        meta_list = batch.get("_meta", [])
        for b, enc_logits in self.last_encoder_logits.items():
            if b >= len(meta_list):
                continue
            meta = meta_list[b]
            test_input = meta.get("test_input_grid")
            if test_input is None:
                continue
            target_colors = []
            for row in test_input:
                target_colors.extend(row)
            n = min(len(target_colors), enc_logits.shape[0])
            if n == 0:
                continue
            target = torch.tensor(target_colors[:n], device=device, dtype=torch.long)
            total_loss = total_loss + F.cross_entropy(enc_logits[:n], target)
            count += 1
        return total_loss / max(count, 1)

    def grid_reconstruction_loss(self, batch: dict[str, Any]) -> torch.Tensor:
        device = next(self.parameters()).device
        if not self.last_predicted_grids:
            return torch.tensor(0.0, device=device)
        total_loss = torch.tensor(0.0, device=device)
        count = 0
        meta_list = batch.get("_meta", [])
        for b, pred_grid in self.last_predicted_grids.items():
            if b >= len(meta_list):
                continue
            meta = meta_list[b]
            target = meta.get("test_output_grid")
            if target is None:
                continue
            target_t = torch.tensor(target, device=device, dtype=torch.long)
            tH, tW = target_t.shape
            pH, pW = pred_grid.shape[0], pred_grid.shape[1]
            mH = min(tH, pH)
            mW = min(tW, pW)
            pred_flat = pred_grid[:mH, :mW].reshape(-1, NUM_COLORS)
            target_flat = target_t[:mH, :mW].reshape(-1)
            total_loss = total_loss + F.cross_entropy(pred_flat, target_flat)
            count += 1
        return total_loss / max(count, 1)


class GPT2BlockWithARCProgram(nn.Module):
    def __init__(self, block: nn.Module, embedded_program: ARCEmbeddedProgram):
        super().__init__()
        self.block = block
        self.embedded_program = embedded_program
        self.context: dict[str, Any] | None = None

    def set_context(self, context: dict[str, Any] | None) -> None:
        self.context = context

    def forward(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        outputs = self.block(*args, **kwargs)
        if isinstance(outputs, torch.Tensor):
            return self.embedded_program(outputs, self.context)
        hidden_states = self.embedded_program(outputs[0], self.context)
        return (hidden_states,) + tuple(outputs[1:])


class HybridARCGPT2LM(nn.Module):
    def __init__(
        self,
        layer_index: int = DEFAULT_LAYER_INDEX,
        n_extra_tokens: int = 12,
    ):
        super().__init__()
        self.model = GPT2LMHeadModel.from_pretrained("gpt2", attn_implementation="sdpa")
        self.model.config.use_cache = False
        self.model.resize_token_embeddings(self.model.config.vocab_size + n_extra_tokens)
        self.ep_layer = ARCEmbeddedProgram()
        self.layer_index = layer_index
        wrapped_block = GPT2BlockWithARCProgram(
            self.model.transformer.h[layer_index],
            self.ep_layer,
        )
        self.model.transformer.h[layer_index] = wrapped_block
        self.wrapper = wrapped_block
        self._color_token_ids: list[int] | None = None

    def set_color_token_ids(self, ids: list[int]) -> None:
        self._color_token_ids = ids

    def forward(self, batch: dict[str, Any]) -> Any:
        context = {
            "is_arc": batch.get("is_arc", torch.zeros(batch["input_ids"].shape[0], dtype=torch.bool)),
            "program_mask": batch.get("program_mask", torch.zeros_like(batch["input_ids"])),
            "_meta": batch.get("_meta", []),
        }
        self.wrapper.set_context(context)
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=None,
            use_cache=False,
        )
        # NOTE: do NOT clear context — gradient checkpointing re-executes
        # the layer during backward and needs self.context to still be set.

        logits = outputs.logits
        if self._color_token_ids is not None and self.ep_layer.last_predicted_grids:
            boost_val = float(self.ep_layer.grid_decoder.logit_boost.item())
            boost_tensor = torch.zeros_like(logits)
            meta_list = batch.get("_meta", [])
            for b, pred_grid in self.ep_layer.last_predicted_grids.items():
                if b >= len(meta_list):
                    continue
                meta = meta_list[b]
                answer_positions = meta.get("answer_positions", [])
                pred_colors = pred_grid.detach().argmax(dim=-1).reshape(-1)
                n_cells = min(len(answer_positions), len(pred_colors))
                for i in range(n_cells):
                    pos = answer_positions[i]
                    if pos < logits.shape[1]:
                        color = int(pred_colors[i].item())
                        tid = self._color_token_ids[color]
                        boost_tensor[b, pos, tid] = boost_val
            logits = logits + boost_tensor

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = batch["labels"][:, 1:].contiguous()
        outputs.loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
        )
        return outputs

    def save_checkpoint(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"hybrid_arc_state_dict": self.state_dict()}, path)

    def load_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        self.load_state_dict(payload["hybrid_arc_state_dict"], strict=False)

    def test_time_adapt(
        self,
        task: Any,
        token_map: dict[str, int],
        device: torch.device,
        n_steps: int = 50,
        lr: float = 1e-3,
    ) -> list[tuple[list[int], torch.Tensor]]:
        from embedded_programs.data.arc import build_arc_example, collate_arc_batch, move_arc_batch, ARCTask

        selector_state = copy.deepcopy(self.ep_layer.program_selector.state_dict())
        proxy_state = copy.deepcopy(self.ep_layer.verification_proxy.state_dict())

        for p in self.ep_layer.program_selector.parameters():
            p.requires_grad_(True)
        for p in self.ep_layer.verification_proxy.parameters():
            p.requires_grad_(True)

        ttt_params = list(self.ep_layer.program_selector.parameters()) + list(self.ep_layer.verification_proxy.parameters())
        optimizer = torch.optim.Adam(ttt_params, lr=lr)

        cached_descs = []
        cached_grids = []
        cached_targets = []
        for train_input, train_output in task.train:
            proxy_task = ARCTask(
                task_id=f"ttt_{task.task_id}",
                train=task.train,
                test=[(train_input, train_output)],
            )
            ex = build_arc_example(proxy_task, token_map)
            if ex is None:
                continue
            batch = collate_arc_batch([ex])
            batch = move_arc_batch(batch, device)
            meta = batch["_meta"][0]
            gsep_positions = meta.get("gsep_positions", [])

            with torch.no_grad():
                hidden = self.model.transformer.wte(batch["input_ids"])
                pos_ids = torch.arange(batch["input_ids"].shape[1], device=device).unsqueeze(0)
                hidden = hidden + self.model.transformer.wpe(pos_ids)
                hidden = self.model.transformer.drop(hidden)
                for i, block in enumerate(self.model.transformer.h):
                    if i == self.layer_index:
                        block_out = block.block(hidden)
                        hidden = block_out[0] if isinstance(block_out, tuple) else block_out
                        break
                    else:
                        block_out = block(hidden)
                        hidden = block_out[0] if isinstance(block_out, tuple) else block_out

            indices = [p for p in gsep_positions if p < hidden.shape[1]]
            if not indices:
                indices = [0]
            desc = hidden[0, indices].detach().unsqueeze(0)
            desc_mask = torch.ones(1, len(indices), device=device, dtype=torch.bool)

            test_input_grid = meta.get("test_input_grid")
            target = meta.get("test_output_grid")
            if test_input_grid is not None and target is not None:
                grid_t = torch.tensor(test_input_grid, device=device, dtype=torch.long)
                grid_oh = F.one_hot(grid_t, NUM_COLORS).float().unsqueeze(0)
                target_t = torch.tensor(target, device=device, dtype=torch.long)
                cached_descs.append((desc, desc_mask))
                cached_grids.append(grid_oh)
                cached_targets.append(target_t)

        cached_train_pairs_oh = []
        for train_input, train_output in task.train:
            inp_t = torch.tensor(train_input, device=device, dtype=torch.long)
            out_t = torch.tensor(train_output, device=device, dtype=torch.long)
            cached_train_pairs_oh.append((
                F.one_hot(inp_t, NUM_COLORS).float(),
                F.one_hot(out_t, NUM_COLORS).float(),
            ))

        if not cached_descs:
            self.ep_layer.program_selector.load_state_dict(selector_state)
            self.ep_layer.verification_proxy.load_state_dict(proxy_state)
            return []

        for step in range(n_steps):
            optimizer.zero_grad()
            for (desc, desc_mask), grid_oh, target_t in zip(cached_descs, cached_grids, cached_targets):
                prim_logits, prim_params, step_mask_val, pooled = self.ep_layer.program_selector(desc, desc_mask)

                if self.ep_layer.use_verification:
                    v_features = VerificationScorer.score(
                        prim_logits, prim_params, step_mask_val,
                        cached_train_pairs_oh, self.ep_layer.primitive_library,
                        self.ep_layer.max_steps,
                    )
                    adjustments = self.ep_layer.verification_proxy(pooled, v_features)
                    prim_logits = prim_logits + self.ep_layer.verification_lambda * adjustments

                predicted = self.ep_layer._execute_program(
                    grid_oh, prim_logits, prim_params, step_mask_val, differentiable=True
                )
                tH, tW = target_t.shape
                pH, pW = predicted.shape[1], predicted.shape[2]
                mH, mW = min(tH, pH), min(tW, pW)
                pred_flat = predicted[0, :mH, :mW].reshape(-1, NUM_COLORS)
                target_flat = target_t[:mH, :mW].reshape(-1)
                pair_loss = F.cross_entropy(pred_flat, target_flat) / len(cached_descs)
                pair_loss.backward()
            torch.nn.utils.clip_grad_norm_(ttt_params, 1.0)
            optimizer.step()

        candidates = []
        with torch.no_grad():
            proxy_task = ARCTask(
                task_id=f"ttt_{task.task_id}",
                train=task.train,
                test=[task.test[0]],
            )
            ex = build_arc_example(proxy_task, token_map)
            if ex is not None:
                batch = collate_arc_batch([ex])
                batch = move_arc_batch(batch, device)
                context = {
                    "is_arc": batch.get("is_arc", torch.zeros(1, dtype=torch.bool)),
                    "program_mask": batch.get("program_mask", torch.zeros_like(batch["input_ids"])),
                    "_meta": batch.get("_meta", []),
                }
                self.wrapper.set_context(context)
                self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=None,
                    use_cache=False,
                )
                # NOTE: do NOT clear context — gradient checkpointing re-executes
                # the layer during backward and needs self.context to still be set.

                if 0 in self.ep_layer.last_primitive_logits:
                    logits = self.ep_layer.last_primitive_logits[0]
                    for step_idx in range(logits.shape[1]):
                        step_logits = logits[0, step_idx]
                        topk = torch.topk(step_logits, min(8, step_logits.shape[0]))
                        candidates.append((topk.indices.tolist(), topk.values))

        self.ep_layer.program_selector.load_state_dict(selector_state)
        self.ep_layer.verification_proxy.load_state_dict(proxy_state)
        for p in self.ep_layer.program_selector.parameters():
            p.requires_grad_(True)
        for p in self.ep_layer.verification_proxy.parameters():
            p.requires_grad_(True)

        self.ep_layer.last_predicted_grids.clear()
        self.ep_layer.last_encoder_logits.clear()
        self.ep_layer.last_primitive_logits.clear()
        self.ep_layer.last_pooled.clear()
        del cached_descs, cached_grids, cached_targets, cached_train_pairs_oh, optimizer
        torch.cuda.empty_cache()

        return candidates

    def load_baseline_checkpoint(self, path: Path) -> None:
        payload = torch.load(path, map_location="cpu")
        key = "gpt2_state_dict" if "gpt2_state_dict" in payload else "hybrid_arc_state_dict"
        self.model.load_state_dict(payload[key], strict=False)

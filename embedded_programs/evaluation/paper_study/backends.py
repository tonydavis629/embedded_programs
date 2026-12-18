"""Study adapters around the existing model/loss implementations.

Prediction accepts only public manifest rows. Training labels are a separate argument;
argument SFT never falls back to an answer string when an argument target is unavailable.
"""
from __future__ import annotations

from dataclasses import replace
import math
from pathlib import Path

import torch
import torch.nn.functional as F

from embedded_programs.gsm8k.data.answer_only import pad_ids
from embedded_programs.clutrr.data import KinshipRow
from embedded_programs.core.lm_family import MODEL_PATHS, apply_lora, chat_prompt, eos_ids, load_causal_lm
from embedded_programs.superclevr.reader.text_baseline import target_text_nll
from embedded_programs.training.grpo_text import advantages, expand_advantages, generate, seq_logprobs, train_step
from embedded_programs.training.rlcr import CONFIDENCE_INSTRUCTION
from embedded_programs.training.text_tasks import get_task
from embedded_programs.evaluation.inference import InferenceTimer


def kinship_row(row) -> KinshipRow:
    data = row["input"]
    pairs = tuple(tuple(x) for x in data["edge_pairs"])
    return KinshipRow(id=row["id"], story=data["story"], query=tuple(data["query"]), target="",
                      path_edges=tuple((i, i + 1) for i in range(len(pairs))), path_matches_gold=False,
                      edge_pairs=pairs, edge_sentences=tuple(data["edge_sentences"]),
                      edge_sentence_hits=(), edge_relations=(), proof_compositions=(), split="public")


CLUTRR_RULES = ("For each of the supplied directed edges, give what the next person is to the previous person. "
                "The supplied chain fixes the people and their order.")


def text_instruction(task: str) -> str:
    if task == 'sat':
        from embedded_programs.sat.reader.generation import sat_cot_messages
        return sat_cot_messages('', grammar='coord')[0]['content']
    if task == "gsm8k":
        from embedded_programs.gsm8k.tool import arithmetic_instruction
        return arithmetic_instruction()
    if task == "clutrr":
        from embedded_programs.clutrr.algebra import EDGE_RELATIONS
        return (CLUTRR_RULES + " Write only `relations = [\"relation\", ...]`, "
                "with exactly one relation per edge. Use only " + ", ".join(EDGE_RELATIONS) + ".")
    return get_task(task).instruction("tool").removesuffix("\n" + CONFIDENCE_INSTRUCTION) + (
        " Write only the tool call.")


def clutrr_edges(data: dict) -> str:
    """The story and its numbered directed edges, without any reply-format sentence."""
    queries = "\n".join(f"{i + 1}. {tail} is {head}'s what?" for i, (head, tail) in enumerate(data["edge_pairs"]))
    return data["story"] + "\n\nRead these directed edges in order:\n" + queries


def text_body(task: str, row: dict) -> str:
    if task == 'sat':
        from embedded_programs.sat.reader.scratchpad import sat_problem_text
        public = {k: row['input'].get(k) for k in ('scenario', 'variable_mapping', 'conditions', 'question')}
        return sat_problem_text({'raw': public})
    if task == "clutrr":
        return (clutrr_edges(row["input"])
                + f"\nReturn exactly {len(row['input']['edge_pairs'])} relation names, one for each numbered edge.")
    return get_task(task).body(row["input"])


def argument_targets(rows, labels) -> list[str]:
    targets = [labels[r["id"]].get("tool_target") for r in rows]
    if any(not target for target in targets):
        raise ValueError("missing argument target; answer-token SFT is not a substitute")
    return targets


def completion_truncated(completion, tokenizer, *, max_new, eos, stop_strings=None):
    """A declared end marker at the token cap is a completed response."""
    if len(completion) < max_new or completion[-1] in eos:
        return False
    text = tokenizer.decode(completion, skip_special_tokens=True)
    return not any(text.endswith(stop) for stop in (stop_strings or ()))


def generate_with_oom_fallback(generate_fn, model, tokenizer, prompts, *, batches, device, **kwargs):
    """Retry generation at smaller chunks without consuming a different RNG stream."""
    cpu_rng = torch.get_rng_state()
    cuda = torch.device(device).type == 'cuda'
    cuda_rng = torch.cuda.get_rng_state(device) if cuda else None
    failed = []
    for batch in batches:
        torch.set_rng_state(cpu_rng)
        if cuda:
            torch.cuda.set_rng_state(cuda_rng, device)
        try:
            return generate_fn(model, tokenizer, prompts, batch=batch, device=device, **kwargs), batch, failed
        except torch.cuda.OutOfMemoryError:
            failed.append(batch)
            torch.cuda.empty_cache()
    raise torch.cuda.OutOfMemoryError(f'generation OOM at every configured batch: {failed}')


class Backend:
    def runtime_metadata(self):
        return {"backend": type(self).__name__, "torch_version": torch.__version__,
                "trainable_parameter_names": [n for n, p in self.model.named_parameters() if p.requires_grad]}

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        torch.save({n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad},
                   directory / "trainable.pt")

    def restore(self, directory):
        weights = torch.load(Path(directory) / "trainable.pt", map_location=self.device, weights_only=True)
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                if parameter.requires_grad:
                    parameter.copy_(weights[name])

    @property
    def stops(self):
        return eos_ids(self.tokenizer, self.model)

    def sft_targets(self, rows, labels):
        """Reply text after the prompt; the declared response prefix is already in the prompt."""
        targets = argument_targets(rows, labels)
        prefix = self.cfg.get("response_prefix", "")
        if any(not target.startswith(prefix) for target in targets):
            raise ValueError("argument target does not match the declared response prefix")
        return [target[len(prefix):] for target in targets]

    def parameter_counts(self):
        return {"total": sum(p.numel() for p in self.model.parameters()),
                "trainable": sum(p.numel() for p in self.model.parameters() if p.requires_grad)}


class ClutrrSpace(Backend):
    def __init__(self, cfg):
        from embedded_programs.clutrr.reader import build_model
        from embedded_programs.clutrr.algebra import KinshipAlgebra
        from embedded_programs.clutrr.program import KinshipExecutor

        self.cfg, self.device = cfg, cfg["device"]
        if cfg["supervision"]["program"] == "direct" and cfg["supervision"]["answers"]:
            raise ValueError("this CLUTRR program-supervised objective uses argument labels only; declare answers:false")
        self.algebra = KinshipAlgebra()
        self.executor = KinshipExecutor(self.algebra).to(self.device)
        self.model = build_model(cfg).to(self.device)
        trunk, head = [], []
        for name, parameter in self.model.named_parameters():
            if parameter.requires_grad:
                (trunk if name.startswith("trunk.") else head).append(parameter)
        self.optimizer = torch.optim.AdamW([
            {"params": trunk, "lr": cfg["learning_rate"]},
            {"params": head, "lr": cfg["head_learning_rate"]}], weight_decay=.01)

    def runtime_metadata(self):
        return super().runtime_metadata() | {
            "objective": ("edge_nll" if self.cfg["supervision"]["program"] == "direct" else
                          "adapter_grpo" if self.cfg.get("objective") == "grpo" else "answer_nll"),
            "read_layer": self.cfg["read_layer"], "reader": self.cfg["reader"],
            "confidence_kind": "probability of predicted answer under each readout's law"}

    def step(self, rows, labels):
        from embedded_programs.clutrr.reader import loss_for

        self.model.train()
        direct = self.cfg["supervision"]["program"] == "direct"
        train = [replace(kinship_row(r), target=labels[r["id"]]["answer"],
                         edge_relations=tuple(labels[r["id"]]["edge_relations"]) if direct else ()) for r in rows]
        self.optimizer.zero_grad(set_to_none=True)
        # Adapter GRPO keeps the reader, adapter, executor and data; only the answer signal changes:
        # G complete edge labelings drawn from the same beliefs, discrete execution, binary reward.
        grpo = self.cfg.get("objective", "exact") == "grpo"
        arm = "factored_oracle" if direct else "factored_reinforce" if grpo else "factored_answer"
        cfg = self.cfg | {"reinforce_samples": self.cfg["G"]} if grpo else self.cfg
        loss, extras, cost = loss_for(arm, self.model, train, cfg, self.algebra, self.executor, self.device)
        loss.backward()
        gradient_norms = {}
        for module in ("trunk", "project", "heads"):
            gradients = [p.grad.detach().float().square().sum() for n, p in self.model.named_parameters()
                         if n.startswith(module + ".") and p.grad is not None]
            gradient_norms[module] = float(torch.stack(gradients).sum().sqrt()) if gradients else 0.
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.optimizer.step()
        # Match actual edge prompts, including fallback-to-full-story inputs.
        pairs = [pair for row in train for pair in row.edge_inputs(self.cfg["markers"])]
        tokens = int(self.model.encode(pairs, self.cfg["max_edge_length"])["attention_mask"].sum())
        return {"loss": float(loss.detach()), **extras, **cost, "gradient_norms": gradient_norms,
                "grad_norm": float(norm), "tokens": tokens, "prompt_tokens": tokens,
                "generated_tokens": 0, "backward_tokens": tokens}

    @torch.no_grad()
    def predict(self, rows, *, readout=None, profile=False):
        from embedded_programs.clutrr.reader import edge_readings

        modes = ('soft', 'commit') if readout is None else (readout,)
        if any(mode not in ('soft', 'commit') for mode in modes):
            raise ValueError(f'unknown CLUTRR SPACE readout: {readout}')
        self.model.eval()
        timer, counts = InferenceTimer(self.device, profile), {'generated_tokens': 0}
        with timer.phase('reader'):
            public = [kinship_row(row) for row in rows]
            beliefs, lengths, _ = edge_readings(self.model, public, self.cfg, self.device,
                                                stats=counts if profile else None)
        predictions = []
        for mode in modes:
            with timer.phase('execution'):
                inputs = beliefs if mode == 'soft' else F.one_hot(beliefs.argmax(-1), beliefs.shape[-1]).to(beliefs.dtype)
                law, legal_mass = self.executor.forward_with_legal_mass(inputs, lengths)
            with timer.phase('serialization'):
                for row, probabilities, mass in zip(rows, law.cpu(), legal_mass.cpu(), strict=True):
                    confidence, index = probabilities.max(-1)
                    pred = self.algebra.relations[int(index)] if probabilities.sum() > 0 else None
                    predictions.append({"id": row["id"], "readout": mode, "pred": pred,
                                        "conf": float(confidence), "confidence_kind": "readout_answer_probability",
                                        "probs": probabilities.tolist(), "legal_mass": float(mass),
                                        "missing_conf": False,
                                        "truncated": False, **row["metadata"]})
        return timer.finish(predictions, counts)


class TextTool(Backend):
    extension = None  # a task extension's hooks, when the task is not built in

    def __init__(self, cfg):
        self.cfg, self.device = cfg, cfg["device"]
        self.task = get_task('satbench' if cfg['task'] == 'sat' else cfg['task'])
        self.model, self.tokenizer = load_causal_lm(MODEL_PATHS[cfg["backbone"]], device=self.device,
                                                   padding_side="left")
        self.model = apply_lora(self.model, rank=cfg["lora_rank"], alpha=cfg["lora_alpha"], dropout=0.)
        if cfg.get("gradient_checkpointing"):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                          lr=cfg["learning_rate"], weight_decay=0., betas=(.9, .99))
        terminal = "<|im_end|>" if cfg["backbone"] == "qwen" else "<turn|>"
        self.end_id = self.tokenizer.convert_tokens_to_ids(terminal)
        self.instruction = text_instruction(cfg["task"])
        if cfg['task'] == 'sat':
            from embedded_programs.sat.tool import SatTool
            self.sat = SatTool(self.tokenizer, device=self.device,
                               prefix=cfg.get('response_prefix', ''), **cfg['sat_tool'])
        if cfg["task"] == "gsm8k":
            from embedded_programs.gsm8k.tool import ArithmeticTool, arithmetic_instruction
            self.arithmetic = ArithmeticTool(self.tokenizer, device=self.device, max_ops=cfg.get("max_ops", 10))
            self.instruction = arithmetic_instruction(self.arithmetic.max_ops)

    def runtime_metadata(self):
        return super().runtime_metadata() | {
            "objective": "argument_token_nll_per_example" if self.cfg["method"] == "SFT" else "binary_answer_reward",
            "instruction": self.instruction,
            "response_prefix": self.cfg.get("response_prefix", ""), "stop_strings": self.cfg.get("stop_strings"),
            "confidence_kind": "sequence geometric mean token probability; requires development calibration"}

    def bodies(self, rows):
        return (self.arithmetic.bodies(rows) if self.cfg["task"] == "gsm8k"
                else [text_body(self.cfg["task"], row) for row in rows])

    def prompts(self, rows):
        return [self.tokenizer.encode(chat_prompt(self.tokenizer, self.instruction, body, thinking=False)
                                      + self.cfg.get("response_prefix", ""),
                                      add_special_tokens=False) for body in self.bodies(rows)]

    def complete(self, prompts, rows):
        return generate(self.model, self.tokenizer, prompts, max_new=self.cfg["max_new"],
                        batch=self.cfg["gen_batch"], device=self.device, sample=False, include_eos=True,
                        stop_strings=self.cfg.get("stop_strings"))

    def truncated(self, completion):
        return completion_truncated(completion, self.tokenizer, max_new=self.cfg["max_new"], eos=self.stops,
                                    stop_strings=self.cfg.get("stop_strings"))

    def decode(self, tokens):
        return self.tokenizer.decode(tokens, skip_special_tokens=True)

    def execute(self, row, tokens):
        if self.cfg['task'] == 'sat':
            return self.sat.execute_many([row], [tokens])[0]
        if self.cfg["task"] == "gsm8k":
            return self.arithmetic.execute(row, self.cfg.get("response_prefix", "")
                                           + self.tokenizer.decode(tokens, skip_special_tokens=True))
        context = ({"query": tuple(row["input"]["query"]),
                    "edge_pairs": tuple(tuple(p) for p in row["input"]["edge_pairs"])}
                   if self.cfg["task"] == "clutrr" else {})
        result = self.task.predict("tool", self.cfg.get("response_prefix", "")
                                   + self.tokenizer.decode(tokens, skip_special_tokens=True), context)
        return str(result) if result is not None and self.cfg["task"] == "gsm8k" else result

    def execute_many(self, rows, completions):
        if self.cfg['task'] == 'sat':
            return self.sat.execute_many(rows, completions)
        if self.cfg["task"] == "gsm8k":
            texts = [self.cfg.get("response_prefix", "") + self.tokenizer.decode(c, skip_special_tokens=True)
                     for c in completions]
            return self.arithmetic.execute_many(rows, texts)
        return [self.execute(row, c) for row, c in zip(rows, completions)]

    def step(self, rows, labels):
        prompts = self.prompts(rows)
        if self.cfg["method"] == "SFT":
            targets = self.sft_targets(rows, labels)
            self.model.train()
            self.optimizer.zero_grad(set_to_none=True)
            loss_total = 0.
            micro = self.cfg["micro_batch"]
            if self.cfg.get("max_gradient_tokens"):
                longest = max(len(p) + len(self.tokenizer.encode(t, add_special_tokens=False)) + 1
                              for p, t in zip(prompts, targets))
                micro = min(micro, max(1, self.cfg["max_gradient_tokens"] // longest))
            for start in range(0, len(rows), micro):
                chunk = targets[start:start + micro]
                ids, mask = pad_ids(prompts[start:start + micro], int(self.tokenizer.pad_token_id), side="left")
                loss = target_text_nll(self.model, self.tokenizer,
                                       {"input_ids": ids.to(self.device), "attention_mask": mask.to(self.device)},
                                       chunk, end_id=self.end_id, per_example=True)
                (loss * len(chunk) / len(rows)).backward()
                loss_total += float(loss.detach()) * len(chunk) / len(rows)
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
            self.optimizer.step()
            target_tokens = sum(len(self.tokenizer.encode(t, add_special_tokens=False)) + 1 for t in targets)
            tokens = sum(map(len, prompts)) + target_tokens
            return {"loss": loss_total, "grad_norm": float(norm), "tokens": tokens,
                    "gradient_micro_batch": micro,
                    "prompt_tokens": sum(map(len, prompts)), "target_tokens": target_tokens,
                    "generated_tokens": 0, "backward_tokens": tokens}
        self.model.eval()
        group = self.cfg["G"]
        batches = [self.cfg['gen_batch'], *self.cfg.get('gen_batch_fallbacks', [])]
        # An optional grammar on rollouts (native CLUTRR calls), applied in sampling and in the policy gradient.
        constraint = getattr(self, 'rollout_constraint', None)
        if constraint is not None:
            constraint.bind([r for r in rows for _ in range(group)], [p for p in prompts for _ in range(group)])
        completions, generation_batch, failed_batches = generate_with_oom_fallback(
            generate, self.model, self.tokenizer, [p for p in prompts for _ in range(group)],
            batches=batches, max_new=self.cfg['max_new'], device=self.device, sample=True,
            temperature=self.cfg['temperature'], include_eos=True,
            stop_strings=self.cfg.get('stop_strings'), constraint=constraint)
        # Keep the first fitting chunk size for subsequent updates.
        self.cfg['gen_batch'] = generation_batch
        self.cfg['gen_batch_fallbacks'] = [b for b in batches if b < generation_batch]
        from embedded_programs.evaluation.paper_study.supervision import answer_correct
        predicted = self.execute_many([rows[i // group] for i in range(len(completions))], completions)
        rewards = [float(answer_correct(self.cfg["task"], p, labels[rows[i // group]["id"]]["answer"]))
                   for i, p in enumerate(predicted)]
        credit = advantages(rewards, G=group, baseline="mean_center")
        expanded = expand_advantages(credit, completions)
        self.model.train()
        # Pack each gradient chunk within the token budget. A rare long rollout
        # must not force every short rollout into a singleton batch.
        micro = self.cfg["micro_batch"]
        stats = train_step(self.model, self.tokenizer, self.optimizer,
                           [(prompts[i // group], c, a) for i, (c, a) in enumerate(zip(completions, expanded))],
                           micro=micro, w_kl=self.cfg["w_kl"], device=self.device,
                           max_gradient_tokens=self.cfg.get("max_gradient_tokens"), constraint=constraint)
        generated = sum(map(len, completions))
        forward = group * sum(map(len, prompts)) + generated
        return {**stats, "reward": sum(rewards) / len(rewards),
                "gradient_micro_batch": stats.get("gradient_micro_batch_max", micro),
                "generation_batch": generation_batch,
                "generation_batch_oom_fallbacks": failed_batches,
                "nonzero_advantage_rate": sum(a != 0 for a in credit) / len(credit),
                "valid_call_rate": sum(p is not None for p in predicted) / len(predicted),
                "tokens": forward * (2 + int(self.cfg["w_kl"] > 0)),
                "prompt_tokens": group * sum(map(len, prompts)), "generated_tokens": generated,
                "backward_tokens": forward,
                "sample_text": self.tokenizer.decode(completions[0], skip_special_tokens=True)}

    @torch.no_grad()
    def predict(self, rows, *, readout=None, profile=False):
        if readout not in (None, 'text'):
            raise ValueError(f'unknown text-tool readout: {readout}')
        self.model.eval()
        timer = InferenceTimer(self.device, profile)
        with timer.phase('preparation'):
            prompts = self.prompts(rows)
        with timer.phase('generation'):
            completions = self.complete(prompts, rows)
        predictions = []
        counts = {'prompt_tokens': sum(map(len, prompts)), 'generated_tokens': sum(map(len, completions)),
                  'confidence_scored_tokens': 0, 'confidence_input_tokens': 0}
        with timer.phase('execution'):
            values = self.execute_many(rows, completions)
        for row, prompt, completion, value in zip(rows, prompts, completions, values):
            confidence = 0.
            with timer.phase('confidence'):
                if completion:
                    ids = torch.tensor([prompt + completion], device=self.device)
                    logp, mask = seq_logprobs(self.model, ids, torch.ones_like(ids), [len(prompt)])
                    scored_tokens = int(mask.sum())
                    confidence = math.exp(float(logp.sum()) / scored_tokens)
                    counts['confidence_scored_tokens'] += scored_tokens
                    counts['confidence_input_tokens'] += len(prompt) + len(completion)
            with timer.phase('serialization'):
                predictions.append({"id": row["id"], "readout": "text", "pred": value,
                                    "conf": confidence, "confidence_kind": "sequence_geometric_mean_probability",
                                    "missing_conf": False, "tokens": len(completion),
                                    "truncated": self.truncated(completion),
                                    "text": self.decode(completion), **row["metadata"]})
        return timer.finish(predictions, counts)


def build_backend(cfg):
    if cfg["supervision"].get("inherited"):
        raise NotImplementedError("task-checkpoint initialization needs an explicit loader; refusing to ignore provenance")
    if cfg['method'] == 'SPACE' and cfg['task'] == 'sat':
        from embedded_programs.sat.space import SatSpace
        return SatSpace(cfg)
    if cfg.get("native_tool"):
        if cfg["task"] in ("cub", "superclevr"):
            from embedded_programs.evaluation.paper_study.native_image_tool import NativeImageTool
            return NativeImageTool(cfg)
        from embedded_programs.evaluation.paper_study.native_tool import NativeTool
        return NativeTool(cfg)
    if cfg["method"] in {"GRPO", "SFT"} and cfg["task"] in {"clutrr", "gsm8k", "sat"}:
        return TextTool(cfg)
    if cfg["method"] in {"GRPO", "SFT"} and cfg["task"] == "superclevr":
        from embedded_programs.superclevr.text import SuperClevrTextTool
        return SuperClevrTextTool(cfg)
    if cfg["method"] in {"GRPO", "SFT"} and cfg["task"] == "cub":
        from embedded_programs.cub.text import CubTextTool
        return CubTextTool(cfg)
    if cfg["method"] == "SPACE" and cfg["task"] == "clutrr":
        return ClutrrSpace(cfg)
    if cfg["method"] == "SPACE" and cfg["task"] == "gsm8k":
        from embedded_programs.gsm8k.space import ArithmeticSpace
        return ArithmeticSpace(cfg)
    if cfg["method"] == "SPACE" and cfg["task"] == "superclevr":
        from embedded_programs.superclevr.space import SuperClevrSpace
        return SuperClevrSpace(cfg)
    raise NotImplementedError(f"study backend not yet implemented: {cfg['task']}/{cfg['method']}")

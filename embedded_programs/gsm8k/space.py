"""Fresh-base arithmetic SPACE with answer loss outside its public-input forward pass."""
from __future__ import annotations

from dataclasses import asdict
from decimal import Decimal

import torch
from torch import nn
import torch.nn.functional as F

from embedded_programs.gsm8k.arguments import OPERATIONS
from embedded_programs.evaluation.paper_study.backends import Backend
from embedded_programs.evaluation.paper_study.data import read_jsonl
from embedded_programs.evaluation.inference import InferenceTimer
from embedded_programs.gsm8k.program.arith_kernels import gold_mass_logprob
from embedded_programs.gsm8k.program.op_head import OP_NOOP
from embedded_programs.gsm8k.program.number_extractor import ArithNumberExtractor
from embedded_programs.gsm8k.data.numeric_surface import value_to_sci_components
from embedded_programs.gsm8k.data.answer_only import pad_ids
from embedded_programs.gsm8k.reader.constant_bank import DEFAULT_CONSTANTS
from embedded_programs.gsm8k.program.number_extractor import tokenize_prompt
from embedded_programs.core.lm_family import MODEL_PATHS
from embedded_programs.gsm8k.reader.build import (
    ParallelSftConfig, _load_model_and_tokenizer, build_head, build_optimizer, run_llm,
)
from embedded_programs.gsm8k.reader.solver_head import _ptr_ce

LAWS = ("p_op", "p_left", "p_right", "p_tgt")


def answer_loss(result, answers):
    """Compare labels with the already-computed law; never insert a labeled candidate."""
    targets = [value_to_sci_components(a) for a in answers]
    if any(t is None for t in targets):
        raise ValueError("training answer is outside the declared numeric representation")
    target = torch.tensor(targets, device=result.ans_p.device)
    loss = -gold_mass_logprob(result.ans_m, result.ans_e, result.ans_p, target[:, 0], target[:, 1],
                             failure_p=getattr(result, "failure_p", None)).mean()
    matching = (result.ans_m == target[:, :1]) & (result.ans_e == target[:, 1:]) & (result.ans_p > 0)
    return loss, float(matching.any(-1).float().mean())


def committed_result(solver, outputs):
    laws = [F.one_hot(outputs[k].argmax(-1), outputs[k].shape[-1]).to(outputs[k].dtype) for k in LAWS]
    return solver(outputs["leaf_m"], outputs["leaf_e"], outputs["num_operands"], *laws)


def answer_distribution(result, index):
    """Serialize the public forward's numeric law, including absorbing failure."""
    mass = result.ans_p[index].detach().double().cpu()
    failure = float(result.failure_p[index]) if result.failure_p is not None else 0.
    total = float(mass.sum()) + failure
    support = [str(Decimal(m).scaleb(e)) for m, e in
               zip(result.ans_m[index].tolist(), result.ans_e[index].tolist(), strict=True)]
    return {'answer_support': support, 'probs': (mass / max(total, 1e-30)).tolist(),
            'failure_p': failure / max(total, 1e-30)}


def order_targets(programs, num_operands, max_ops):
    """Reference programs -> operation per step (NOOP after the last), write slot and operand slots.

    Programs index leaves as text numbers, then constants, then results: step j writes slot
    ``num_operands + j`` (the argument builder's convention). Operand slots are -1 off a program.
    """
    op = torch.full((len(programs), max_ops), OP_NOOP, dtype=torch.long)
    args = torch.full((len(programs), max_ops, 2), -1, dtype=torch.long)
    for i, program in enumerate(programs):
        for j, (name, left, right) in enumerate(program or ()):
            op[i, j], args[i, j] = OPERATIONS.index(name), torch.tensor([left, right])
    device = num_operands.device
    args = args.to(device)
    return {"op": op.to(device), "args": args, "result": args >= num_operands[:, None, None],
            "tgt": num_operands[:, None] + torch.arange(max_ops, device=device), "real": args[..., 0] >= 0,
            "has": torch.tensor([p is not None for p in programs], device=device)}


def clamp_order(outputs, programs):
    """Arm A: the reference operation per step, its write slot and every operand that reads an
    earlier result enter as one-hot inputs. Operands that read a text number or constant keep the
    learned pointer, renormalized over leaf slots, so they are learned from the answer alone.
    Rows without a program (None) are unchanged."""
    p_op, p_tgt = outputs["p_op"], outputs["p_tgt"]
    t = order_targets(programs, outputs["num_operands"], p_op.shape[1])
    has = t["has"][:, None, None]
    leaf = torch.arange(p_tgt.shape[-1], device=p_tgt.device) < outputs["num_operands"][:, None, None]
    clamped = {"p_op": torch.where(has, F.one_hot(t["op"], p_op.shape[-1]).to(p_op.dtype), p_op),
               "p_tgt": torch.where(has, F.one_hot(t["tgt"], p_tgt.shape[-1]).to(p_tgt.dtype), p_tgt)}
    for k, name in enumerate(("p_left", "p_right")):
        p, gold = outputs[name], t["args"][..., k]
        learned = p * leaf / (p * leaf).sum(-1, keepdim=True).clamp_min(1e-30)
        fixed = F.one_hot(gold.clamp_min(0), p.shape[-1]).to(p.dtype)
        clamped[name] = torch.where(t["result"][..., k, None], fixed,
                                    torch.where((gold >= 0)[..., None], learned, p))
    return outputs | clamped


def order_loss(outputs, programs):
    """Arm B: NLL of the reference operation on every step (NOOP tail included) plus NLL of the
    write slot and of result-reading operands on reference steps, each averaged over its terms.
    Text-number and constant operands get no term; rows without a program contribute nothing."""
    t = order_targets(programs, outputs["num_operands"], outputs["p_op"].shape[1])
    wiring = torch.cat([outputs[k] for k in ("p_tgt", "p_left", "p_right")], 1)
    gold = torch.cat([t["tgt"], t["args"][..., 0], t["args"][..., 1]], 1)
    mask = torch.cat([t["real"], t["result"][..., 0], t["result"][..., 1]], 1)
    return (_ptr_ce(outputs["p_op"], t["op"], t["has"][:, None].expand_as(t["op"]))
            + _ptr_ce(wiring, gold, mask))


class ArithmeticSpaceModel(nn.Module):
    """Token IDs -> compiled extraction -> LoRA/adapter argument laws -> compiled execution."""
    def __init__(self, trunk, head, extractor):
        super().__init__()
        self.trunk, self.head, self.extractor = trunk, head, extractor

    def forward(self, input_ids, attention_mask, *, read_only=False, programs=None):
        positions, m, e, n = self.extractor(input_ids)
        hidden, attention, step_hidden = run_llm(self.trunk, self.head,
                                                {"input_ids": input_ids, "attention_mask": attention_mask})
        law = self.head.read(hidden.float(), attention, m, e, n, input_positions=positions,
                             step_hidden=step_hidden.float())
        # No answer is an input. Reference programs enter only in the declared oracle arm.
        if programs is not None:
            law = clamp_order(law, programs)
        return law if read_only else law | {"result": self.head.solver(
            *(law[k] for k in ("leaf_m", "leaf_e", "num_operands", *LAWS)))}


class ArithmeticSpace(Backend):
    def __init__(self, cfg):
        # None: the paper's answer-only recipe. "clamp": reference order and wiring as input in
        # training and evaluation (oracle diagnostic). "ce": order and wiring CE in training only.
        order = cfg.get("order_supervision")
        if (not cfg["supervision"]["answers"] or order not in (None, "clamp", "ce")
                or (cfg["supervision"]["program"] == "none") != (order is None)
                or (order == "clamp") != bool(cfg.get("eval_oracle_programs"))):
            raise ValueError("arithmetic SPACE learns from answers; reference order needs a declared objective")
        self.oracle = {r["id"]: r["program"] for path in cfg.get("eval_oracle_programs", [])
                       for r in read_jsonl(path)}
        self.cfg, self.device = cfg, cfg["device"]
        arch = ParallelSftConfig(train_jsonl="unused: isolated manifest loader", output_dir=cfg["output_dir"],
            model_name_or_path=MODEL_PATHS[cfg["backbone"]], model=cfg["backbone"], device=self.device,
            layer=cfg["read_layer"], max_operands=16 + len(DEFAULT_CONSTANTS), max_ops=cfg["max_ops"],
            constants=list(DEFAULT_CONSTANTS), top_k=cfg["top_k"], k_in=cfg["k_in"],
            d_op=cfg.get("d_op", 1024), attn_dim=cfg.get("attn_dim", 256),
            depth_invariant=True, lora_rank=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"],
            learning_rate=cfg["learning_rate"], head_learning_rate=cfg["head_learning_rate"],
            w_op=0., w_ptr=0., w_val=0., w_implicit=0., scaffold_frac=0., w_fiber=0., w_ans=1.)
        trunk, self.tokenizer = _load_model_and_tokenizer(arch, torch.device(self.device))
        head = build_head(arch, trunk.get_input_embeddings().weight.shape[-1], self.tokenizer).to(self.device)
        extractor = ArithNumberExtractor(self.tokenizer, max_operands=16, n_slots=head.n_slots).to(self.device)
        self.model = ArithmeticSpaceModel(trunk, head, extractor)
        self.optimizer, _ = build_optimizer(trunk, head, arch)
        self.architecture = asdict(arch)

    def runtime_metadata(self):
        return super().runtime_metadata() | {
            "objective": {None: "answer_nll_after_public_forward; no gold-support injection",
                "clamp": "answer_nll with reference operation order and result wiring as input (oracle)",
                "ce": "answer_nll + reference operation-order and result-wiring CE (training only)",
                }[self.cfg.get("order_supervision")],
            "architecture": self.architecture,
            "confidence_kind": "predicted-answer mass including execution failure in the total law",
            "approximation": "top-K conditional slot marginals; not a joint whole-program marginal",
            "failure_semantics": "invalid operations, invalid writes and pruned mass remain absorbing failure",
            "validity_evidence": self.cfg.get("validity_evidence", [])}

    def tokens(self, rows):
        ids, mask = pad_ids([tokenize_prompt(self.tokenizer, r["input"]["question"]) for r in rows],
                            self.tokenizer.pad_token_id, side="right")
        return {"input_ids": ids.to(self.device), "attention_mask": mask.to(self.device)}

    def step(self, rows, labels):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        order = self.cfg.get("order_supervision")
        total_loss, order_total, coverage, token_count = 0., 0., 0., 0
        for start in range(0, len(rows), self.cfg["micro_batch"]):
            chunk = rows[start:start + self.cfg["micro_batch"]]
            tokens = self.tokens(chunk)
            programs = [labels[r["id"]].get("program") for r in chunk] if order else None
            output = self.model(**tokens, programs=programs if order == "clamp" else None)
            loss, present = answer_loss(output["result"], [labels[r["id"]]["answer"] for r in chunk])
            if order == "ce":
                order_term = order_loss(output, programs)
                loss = loss + order_term
                order_total += float(order_term.detach()) * len(chunk) / len(rows)
            weight = len(chunk) / len(rows)
            (loss * weight).backward()
            total_loss += float(loss.detach()) * weight
            coverage += present * weight
            token_count += int(tokens["attention_mask"].sum()) + len(chunk) * self.model.head.n_latent
        gradients = {}
        for name, module in (("trunk", self.model.trunk), ("head", self.model.head)):
            pieces = [p.grad.detach().float().square().sum() for p in module.parameters() if p.grad is not None]
            gradients[name] = float(torch.stack(pieces).sum().sqrt()) if pieces else 0.
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.optimizer.step()
        return {"loss": total_loss, "order_loss": order_total, "grad_norm": float(norm), "gradient_norms": gradients,
                "training_answer_mass_coverage": coverage, "tokens": token_count,
                "peak_memory_allocated_bytes": (torch.cuda.max_memory_allocated(self.device)
                    if str(self.device).startswith("cuda") else None),
                "peak_memory_reserved_bytes": (torch.cuda.max_memory_reserved(self.device)
                    if str(self.device).startswith("cuda") else None),
                "prompt_tokens": token_count, "generated_tokens": 0, "backward_tokens": token_count}

    @torch.no_grad()
    def predict(self, rows, *, readout=None, profile=False):
        if readout not in (None, 'soft', 'commit'):
            raise ValueError(f'unknown arithmetic readout: {readout}')
        self.model.eval()
        timer = InferenceTimer(self.device, profile)
        with timer.phase('preparation'):
            tokens = self.tokens(rows)
        # Only the oracle arm reads reference programs at prediction; rows without one run unclamped.
        oracle = self.cfg.get("order_supervision") == "clamp"
        programs = [self.oracle.get(r["id"]) for r in rows] if oracle else None
        with timer.phase('reader'):
            outputs = self.model(**tokens, read_only=True, programs=programs)
        counts = {'prompt_tokens': int(tokens['attention_mask'].sum()),
                  'latent_tokens': len(rows) * self.model.head.n_latent, 'generated_tokens': 0}
        predictions = []
        for mode in ('soft', 'commit') if readout is None else (readout,):
            with timer.phase('execution'):
                result = (committed_result(self.model.head.solver, outputs) if mode == 'commit'
                    else self.model.head.solver(*(outputs[k] for k in ('leaf_m', 'leaf_e', 'num_operands', *LAWS))))
            with timer.phase('serialization'):
                for i, row in enumerate(rows):
                    predictions.append({"id": row["id"], "readout": mode,
                        "pred": str(Decimal(int(result.answer_m[i])).scaleb(int(result.answer_e[i])))
                                if result.answer_valid[i] else None,
                        "conf": float(result.confidence[i]), "confidence_kind": "answer_mass_including_failure",
                        "truncated": False, "missing_conf": False, **row["metadata"],
                        **({"oracle_order": programs[i] is not None} if oracle else {}),
                        **(answer_distribution(result, i) if self.cfg.get('save_distributions') else {})})
        return timer.finish(predictions, counts)

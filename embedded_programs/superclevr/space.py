"""Fresh joint program/part SPACE; training labels enter after its public forward."""
import json
from pathlib import Path

import torch
from torch import nn

from embedded_programs.superclevr.program.belief_executor import execute_programs, plan_of
from embedded_programs.superclevr.program.program_inventory import candidate_laws
from embedded_programs.superclevr.program.belief_tables import constants
from embedded_programs.superclevr.program.part_belief import default_part_space
from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE, SceneBelief, argmax_scene
from embedded_programs.superclevr.program.programs import parse
from embedded_programs.superclevr.data.dataset import ANSWER_INDEX, ANSWER_VOCAB
from embedded_programs.core.lm_family import MODEL_PATHS, text_decoder
from embedded_programs.superclevr.reader.heads import LexicalProgramHead, ProgramHead, coverage_loss
from embedded_programs.superclevr.reader.objectives import exact_nll, program_supervision_loss
from embedded_programs.superclevr.reader.part_head import PartReadHead
from embedded_programs.superclevr.reader.reader import ProgramBelief, mixture_law
from embedded_programs.superclevr.reader.sampled import belief_entropy, grpo_loss, sample_arguments, sampled_answers
from embedded_programs.superclevr.reader.vlm import attach_lora, load_vlm, lora_kwargs
from embedded_programs.evaluation.paper_study.backends import Backend
from embedded_programs.evaluation.paper_study.data import file_digest
from embedded_programs.evaluation.inference import InferenceTimer
from embedded_programs.superclevr.data.grammar import load_public_inventory, load_public_lexicon
from embedded_programs.superclevr.data.inputs import SuperClevrInputs


def validate_supervision(cfg):
    """A separate supervised arm requires the predeclared, hash-pinned flatness gate."""
    supervision = cfg['supervision']
    if cfg['backbone'] not in MODEL_PATHS:
        raise ValueError(f"unknown Super-CLEVR SPACE backbone {cfg['backbone']}")
    if not supervision['answers']:
        raise ValueError('Super-CLEVR SPACE requires answer supervision')
    if supervision['program'] == 'none':
        if cfg.get('w_program', 0):
            raise ValueError('program loss enabled on an answer-only arm')
        return
    if supervision['program'] != 'direct' or cfg.get('w_program', 0) <= 0:
        raise ValueError('the separate arm needs explicit direct program supervision')
    gate = cfg.get('program_supervision_gate')
    if not gate:
        raise ValueError('program supervision requires a completed flatness receipt')
    if file_digest(gate['path']) != gate['sha256']:
        raise ValueError('flatness receipt changed')
    result = json.loads(Path(gate['path']).read_text())
    gain = result['gain']
    if result['status'] != 'complete' or not (gain['mean'] < .01 and gain['low'] <= 0 <= gain['high']):
        raise ValueError('the answer-only flatness criterion did not pass')


def training_loss(output, labels, inventory, *, program_weight, coverage_weight=0., answer_loss=None):
    """Labels supervise completed predictions; program CE has no path to the part head.
    The coverage prior reads only the question and the public value lexicon. ``answer_loss``
    replaces the exact answer NLL (adapter GRPO passes its sampled-reward loss)."""
    if answer_loss is None:
        mass = output['mixture'].mass
        gold = torch.tensor([ANSWER_INDEX[label['answer']] for label in labels], device=mass.device)
        answer_loss = exact_nll(mass, gold)
    loss = answer_loss
    if coverage_weight:
        pointer, mentions, slot_group = output['reads']
        loss = loss + coverage_weight * coverage_loss(pointer, mentions, output['program'].skel_logp,
                                                      inventory.used, slot_group)
    if program_weight:
        # This parses training targets only, never an input or inference prediction.
        encoded = [inventory.encode(parse(label['program'])) for label in labels]
        skeletons = torch.tensor([e[0] for e in encoded], device=mass.device)
        slots = torch.tensor([e[1] for e in encoded], device=mass.device)
        program = output['program']
        loss = loss + program_weight * program_supervision_loss(
            program.skel_logp, program.slot_logp, skeletons, slots, inventory.used)
    return loss


class SuperClevrSpaceModel(nn.Module):
    """Cached public scene inputs and question tokens -> joint answer distribution.

    Frozen vision/listing preprocessing is shared input preparation, charged separately.
    All learned heads, the LoRA question encoder and symbolic execution run here.
    No reference program or answer is an argument of this forward pass.
    """
    def __init__(self, trunk, program_head, part_head, inventory, part_space, cfg):
        super().__init__()
        self.trunk, self.program_head, self.part_head = trunk, program_head, part_head
        self.inventory, self.part_space, self.cfg = inventory, part_space, cfg
        for key in inventory.keys:
            plan_of(key)

    def forward(self, input_ids, attention_mask, scene, crops, positions, crop_mask,
                shapes, image_rows, object_slots, *, read_only=False):
        hidden = text_decoder(self.trunk)(input_ids=input_ids, attention_mask=attention_mask,
                                           use_cache=False).last_hidden_state
        skeleton, slots = self.program_head(hidden, attention_mask, input_ids)
        program = ProgramBelief(skeleton.log_softmax(-1), slots.log_softmax(-1))
        parts = scene.attrs.new_zeros(*scene.presence.shape, len(self.part_space.names), self.part_space.n_states)
        parts[..., 0] = 1.
        if len(crops):
            laws = self.part_head(crops, positions, crop_mask, shapes)
            parts = parts.index_put((image_rows, object_slots), laws)
        scene = SceneBelief(scene.presence, scene.attrs, scene.rel, parts)
        output = {'scene': scene, 'program': program}
        if hasattr(self.program_head, 'reads'):
            output['reads'] = (*self.program_head.reads, self.program_head.slot_group)
        if not read_only:
            output['mixture'] = self.soft(output)
        return output

    def soft(self, output):
        """Execute candidate programs from the learned scene and program distributions."""
        explore = torch.randperm(len(self.inventory.keys))[:self.cfg['explore']] if self.training and self.cfg['explore'] else None
        return mixture_law(self.inventory, output['scene'], output['program'], part_space=self.part_space,
            k=self.cfg['top_k'], cover=self.cfg['cover'], cover_min=self.cfg['cover_min'], explore=explore,
            sample=self.cfg['sample_args'] if self.training else 0)

    def commit(self, output):
        """Independently commit every scene and program input of the same learned read."""
        scene, program = argmax_scene(output['scene']), output['program']
        skeleton = program.skel_logp.argmax(-1)
        slots = candidate_laws(program.slot_logp, skeleton[:, None])[:, 0].argmax(-1)
        return execute_programs(self.inventory.skeletons, skeleton, slots,
                                scene.state(), scene.rel, parts=scene.parts, part_space=self.part_space)


def build_read_heads(cfg, trunk, tokenizer, *, input_hidden, device):
    """Construct the canonical public-grammar heads for training and spoken readback."""
    inventory = load_public_inventory(cfg['public_grammar'])
    hidden = trunk.get_input_embeddings().weight.shape[-1]
    ps = default_part_space(DEFAULT_SPACE)
    if cfg.get('program_adapter', 'classifier') == 'lexical':
        program_head = LexicalProgramHead(n_skeletons=len(inventory.keys), hidden=hidden, dim=cfg['program_dim'],
            n_layers=cfg['program_layers'], embedding=trunk.get_input_embeddings(), tokenizer=tokenizer,
            skeleton_keys=inventory.keys, lexicon=load_public_lexicon(cfg['public_lexicon'])).to(device)
    else:
        program_head = ProgramHead(n_skeletons=len(inventory.keys), hidden=hidden,
                                  dim=cfg['program_dim'], n_layers=cfg['program_layers']).to(device)
    part_head = PartReadHead(ps, hidden=input_hidden, dim=cfg['part_dim'], n_layers=cfg['part_layers'],
                            factorized=True, inherited_bias=2.).to(device)
    return program_head, part_head, inventory, ps


class SuperClevrSpace(Backend):
    def __init__(self, cfg):
        validate_supervision(cfg)
        self.cfg, self.device = cfg, cfg['device']
        self.inputs = SuperClevrInputs(cfg['input_audit'])
        backbone = cfg['backbone']
        trunk, processor = load_vlm(MODEL_PATHS[backbone], read_layer=cfg['read_layer'], device=self.device)
        self.tokenizer = processor.tokenizer
        trunk = attach_lora(trunk, rank=cfg['lora_rank'], alpha=cfg['lora_alpha'], dropout=0.,
                            read_layer=cfg['read_layer'], **lora_kwargs(backbone))
        program_head, part_head, inventory, ps = build_read_heads(
            cfg, trunk, self.tokenizer, input_hidden=self.inputs.hidden, device=self.device)
        self.model = SuperClevrSpaceModel(trunk, program_head, part_head, inventory, ps, cfg)
        constants(DEFAULT_SPACE, ps, torch.device(self.device))
        constants(DEFAULT_SPACE, None, torch.device(self.device))
        parts = [p for p in part_head.parameters() if p.requires_grad]
        groups = [{'params': [p for p in trunk.parameters() if p.requires_grad], 'lr': cfg['learning_rate']}]
        if 'part_learning_rate' in cfg:
            groups += [{'params': list(program_head.parameters()), 'lr': cfg['head_learning_rate']},
                       {'params': parts, 'lr': cfg['part_learning_rate']}]
        else:
            groups += [{'params': list(program_head.parameters()) + parts, 'lr': cfg['head_learning_rate']}]
        self.optimizer = torch.optim.AdamW(groups, weight_decay=.01)

    def runtime_metadata(self):
        objective = ('joint answer NLL plus program CE; part head answer-only; no scene, attribute or part labels'
                     if self.cfg['supervision']['program'] == 'direct' else
                     'adapter GRPO: binary answer reward on sampled complete argument sets; no program, scene or part labels'
                     if self.cfg.get('objective') == 'grpo' else
                     'joint answer NLL; no program, scene or part labels')
        return super().runtime_metadata() | {'objective': objective,
            'initialization': f"base {self.cfg['backbone']} and fresh program/part heads",
            'read_layer': self.cfg['read_layer'], 'public_grammar': self.cfg['public_grammar'],
            'input_audit': self.cfg['input_audit'], 'vision_features': 'frozen zero-shot crop cache, max160 tokens/object',
            'confidence_kind': 'unconditional predicted-answer mass; invalid and pruned mass are not renormalized away',
            'approximation': 'subset of program assignments; exact scene-law execution conditional on each candidate',
            'readiness': 'pilot only; standalone preprocessing costs and fresh GPU validity checks still required'}

    def step(self, rows, labels):
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        grpo = self.cfg.get('objective', 'exact') == 'grpo'
        total, captured, coverage, tokens, executions = 0., 0., 0., 0, 0
        rewards, uniform, entropy = 0., 0., 0.
        for start in range(0, len(rows), self.cfg['micro_batch']):
            chunk = rows[start:start + self.cfg['micro_batch']]
            inputs = self.inputs.batch(chunk, self.tokenizer, self.device)
            output = self.model(**inputs, read_only=grpo)
            weight = len(chunk) / len(rows)
            answer_loss = None
            if grpo:
                # Same beliefs and priors as SPACE; G complete draws run through the discrete executor.
                inventory = self.model.inventory
                draw = sample_arguments(output['scene'], output['program'], inventory.used, self.cfg['G'])
                answers = sampled_answers(inventory, draw, self.model.part_space)
                # Label boundary: every draw is already executed.
                gold = torch.tensor([ANSWER_INDEX[labels[r['id']]['answer']] for r in chunk], device=self.device)
                reward = (answers == gold[:, None]).float()
                h = belief_entropy(output['program'], inventory.used, output['scene'].parts)
                answer_loss = (grpo_loss(draw.logp, reward, self.cfg.get('baseline', 'mean_center'))
                               - self.cfg.get('entropy_bonus', 0.) * h)
                executions += answers.numel()
                rewards += float(reward.mean()) * weight
                uniform += float((reward == reward[:, :1]).all(-1).float().mean()) * weight
                entropy += float(h.detach()) * weight
            else:
                result = output['mixture']
                # Label boundary: the model has already produced its complete candidate law.
                gold = torch.tensor([ANSWER_INDEX[labels[r['id']]['answer']] for r in chunk], device=self.device)
                captured += float(result.captured.detach().mean()) * weight
                coverage += float((result.mass.detach().gather(1, gold[:, None]) > 0).float().mean()) * weight
                executions += result.executed
            loss = training_loss(output, [labels[r['id']] for r in chunk], self.model.inventory,
                                 program_weight=self.cfg.get('w_program', 0.),
                                 coverage_weight=self.cfg.get('w_coverage', 0.), answer_loss=answer_loss)
            (loss * weight).backward()
            total += float(loss.detach()) * weight
            tokens += int(inputs['attention_mask'].sum())
        gradients = {}
        for name, module in (('trunk', self.model.trunk), ('program', self.model.program_head),
                             ('parts', self.model.part_head)):
            # Small candidate masses can yield real gradients whose squares
            # underflow in float32; do not report those paths as disconnected.
            values = [p.grad.detach().double().square().sum() for p in module.parameters() if p.grad is not None]
            gradients[name] = float(torch.stack(values).sum().sqrt()) if values else 0.
        norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.)
        self.optimizer.step()
        stats = {'loss': total, 'program_executions': executions,
                 'gradient_norms': gradients, 'grad_norm': float(norm), 'tokens': tokens,
                 'prompt_tokens': tokens, 'generated_tokens': 0, 'backward_tokens': tokens}
        if grpo:
            return stats | {'reward': rewards, 'uniform_groups': uniform, 'belief_entropy': entropy}
        return stats | {'captured': captured, 'training_answer_mass_coverage': coverage}

    @torch.no_grad()
    def predict(self, rows, *, readout=None, profile=False):
        if readout not in (None, 'soft', 'commit'):
            raise ValueError(f'unknown Super-CLEVR readout: {readout}')
        self.model.eval()
        timer = InferenceTimer(self.device, profile)
        with timer.phase('cached_input_preparation'):
            inputs = self.inputs.batch(rows, self.tokenizer, self.device)
        with timer.phase('reader'):
            output = self.model(**inputs, read_only=True)
        counts = {'prompt_tokens': int(inputs['attention_mask'].sum()), 'generated_tokens': 0,
                  'object_crops': len(inputs['crops']), 'crop_tokens': int(inputs['crop_mask'].sum())}
        predictions = []
        for mode in ('soft', 'commit') if readout is None else (readout,):
            with timer.phase('execution'):
                mass = (self.model.soft(output) if mode == 'soft' else self.model.commit(output)).mass
            with timer.phase('serialization'):
                confidence, answer = mass.max(-1)
                for i, row in enumerate(rows):
                    predictions.append({'id': row['id'], 'readout': mode,
                        'pred': ANSWER_VOCAB[int(answer[i])] if mass[i].sum() > 0 else None,
                        'conf': float(confidence[i]), 'probs': mass[i].tolist(),
                        'confidence_kind': 'answer_mass_including_failure', 'missing_conf': False,
                        'truncated': False, **row['metadata']})
        return timer.finish(predictions, counts)

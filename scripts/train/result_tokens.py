"""Fit result-token readback and restore language retention with conditional mixed replay."""
import argparse
from collections import defaultdict
from contextlib import contextmanager, nullcontext
from decimal import Decimal
import json
from pathlib import Path
import random
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch.nn import functional as F

from embedded_programs.result_tokens.checkpoints import add_speaker_lora, load_readback, load_trained_readback, restore_speaker
from embedded_programs.result_tokens.data import ReadbackCorpus, number_text, result_vocabulary
from embedded_programs.result_tokens.bridge import left_pad_readback_inputs
from embedded_programs.core.lm_family import eos_ids
from embedded_programs.evaluation.language_retention import batches, corpus_texts, encode_corpus, evaluate
from embedded_programs.evaluation.paper_study.data import file_digest


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2)+'\n')


class TaskSampler:
    """Optionally balance training supervision so rare answer names get practice."""

    def __init__(self, rows, *, balanced=False):
        self.rows, self.balanced = rows, balanced
        groups = defaultdict(list)
        for row in rows:
            groups[row['answer']].append(row)
        self.groups = list(groups.values())

    def sample(self, rng, count):
        if self.balanced:
            return [rng.choice(rng.choice(self.groups)) for _ in range(count)]
        return rng.sample(self.rows, count)


def initialize_readback(cfg):
    """Continue saved trainable weights without reinitializing the speaker LoRA."""
    if cfg.get('resume_from'):
        directory = Path(cfg['resume_from'])
        model, tokenizer, task_cfg, previous_cfg = load_trained_readback(directory, device=cfg['device'])
        for key in ('entry', 'speaker_rank', 'speaker_alpha'):
            if cfg[key] != previous_cfg[key]:
                raise ValueError(f'resume configuration changes {key}')
        previous = json.loads((directory / 'summary.json').read_text())
        evidence = {'resume_from': str(directory), 'source_checkpoint': previous.get('source_checkpoint')}
        return model, tokenizer, task_cfg, evidence, previous['history']
    model, tokenizer, task_cfg, evidence = load_readback(cfg['entry'], device=cfg['device'])
    add_speaker_lora(model, rank=cfg['speaker_rank'], alpha=cfg['speaker_alpha'])
    if cfg.get('initialize_speaker'):
        restore_speaker(model, cfg['initialize_speaker'])
        evidence['speaker_initialization'] = cfg['initialize_speaker']
    return model, tokenizer, task_cfg, evidence, []


@contextmanager
def result_replay(model, results, groups=None):
    """Training-only counterfactuals teach the speaker to follow a result token.

    Synthetic answer laws and matching text supervision are chosen together,
    independently of the public prompt and its reference answer. The intervention
    is removed before any ordinary inference or evaluation.
    """
    def replace(hidden, *_args, **_kwargs):
        value = results if groups is None else results[groups]
        return value.to(hidden.device)
    # The chosen training result does not depend on the frozen solver. Avoid
    # running its potentially expensive search before discarding its output.
    original = model.program.__dict__.get('forward')
    model.program.forward = replace
    try:
        yield
    finally:
        if original is None:
            del model.program.forward
        else:
            model.program.forward = original


def replay_alternatives(vocabulary, groups):
    """Restrict training competitors to declared public answer types, never labels."""
    mask = torch.ones(len(vocabulary), len(vocabulary), dtype=torch.bool)
    for group in groups:
        indices = [vocabulary.index(name) for name in group]
        mask[indices] = False
        for index in indices:
            mask[index, indices] = True
    mask.fill_diagonal_(False)
    return mask


def synthetic_results(classes, width, rng, *, smoothing=.3, ambiguous=False, alternative_mask=None):
    """Sample training answer laws whose unique winner is the supervised class.

    Sparse ambiguous mixtures expose the speaker to close alternatives instead
    of only near-one-hot codes; this matters for uncertain live program results.
    """
    value = F.one_hot(classes, width).float()
    if not ambiguous:
        noise = rng.random() * smoothing
        return (1-noise) * value + noise / width
    count = rng.randint(1, min(6, width-1))
    alternatives = (torch.randint(width, (len(classes), count), device=classes.device)
                    if alternative_mask is None else
                    torch.multinomial(alternative_mask.to(classes.device)[classes].float(), count, replacement=True))
    value = torch.zeros_like(value).scatter(1, alternatives, torch.rand(len(classes), count, device=classes.device))
    winner = value.amax(-1, keepdim=True) + .02 + .4 * torch.rand(len(classes), 1, device=classes.device)
    value = value.scatter(1, classes[:, None], winner)
    return value / value.sum(-1, keepdim=True)


def synthetic_numbers(features, count, rng, *, device,
                      exponent_values=(-2, -1, 0, 1, 2, 3), exponent_weights=(4, 4, 60, 20, 10, 2)):
    """Pair varied exact numeric tokens with text supervision during training only.

    Values are sampled independently of prompts and labels. Short numbers get
    frequent practice, with longer values, signs and decimal places mixed in.
    The same tensor feature module used by the live arithmetic program encodes
    these values; number formatting creates targets, never inference inputs.
    """
    mantissas, exponents = [], []
    for _ in range(count):
        digits = rng.choices(range(1, 7), weights=(25, 30, 25, 12, 6, 2))[0]
        mantissa = rng.randrange(10**(digits-1), 10**digits)
        exponent = rng.choices(exponent_values, weights=exponent_weights)[0]
        if rng.random() < .1:
            mantissa = -mantissa
        if rng.random() < .05:
            mantissa, exponent = 0, 0
        while mantissa and mantissa % 10 == 0:
            mantissa //= 10
            exponent += 1
        mantissas.append(mantissa)
        exponents.append(exponent)
    encoded = features(torch.tensor(mantissas, device=device), torch.tensor(exponents, device=device))
    results = torch.cat([encoded, encoded.new_ones(count, 1)], -1)
    answers = [number_text(Decimal(m).scaleb(e)) for m, e in zip(mantissas, exponents)]
    return results, answers


def supervised(attention, score=None):
    """Next-token positions that carry loss: both tokens present and, if given, scored."""
    active = attention[:, 1:].bool() & attention[:, :-1].bool()
    return active & score[:, 1:] if score is not None else active


def causal_loss(logits, ids, attention, score=None):
    active = supervised(attention, score)
    return F.cross_entropy(logits[:, :-1][active].float(), ids[:, 1:][active])


def gradient_norm(parameters):
    """Reduce on device before synchronizing the scalar training diagnostic."""
    terms = [p.grad.detach().float().square().sum() for p in parameters if p.grad is not None]
    return float(torch.stack(terms).sum().sqrt()) if terms else 0.


def task_logits(model, inputs, score):
    """Skip vocabulary projections preceding the first scored next-token prediction.

    Every transformer layer still sees the full causal sequence. This changes only
    which native LM-head outputs are materialized, preserving the response loss.
    """
    columns = torch.arange(score.shape[1], device=score.device)[None]
    start = int(torch.where(score, columns, score.shape[1]).min()) - 1
    output = model(**inputs, use_cache=False, logits_to_keep=score.shape[1]-start)
    return output.logits, start


def task_backward(model, pieces):
    """Backpropagate one task batch given as (inputs, score, replay) pieces; return its loss.

    Splitting a batch bounds peak activation memory. Each piece's token-mean loss is
    weighted by its share of the batch's supervised tokens, so the summed gradient and
    the returned loss equal those of one whole-batch step.
    """
    total = sum(int(supervised(inputs['attention_mask'], score).sum()) for inputs, score, _ in pieces)
    value = 0.
    for inputs, score, replay in pieces:
        with replay:
            logits, offset = task_logits(model, inputs, score)
        loss = causal_loss(logits, inputs['input_ids'][:, offset:], inputs['attention_mask'][:, offset:], score[:, offset:])
        weight = int(supervised(inputs['attention_mask'], score).sum()) / total
        (loss * weight).backward()
        value += float(loss.detach()) * weight
        del logits, loss
    return value


def run(cfg):
    torch.set_num_threads(cfg['cpu_threads'])
    torch.manual_seed(cfg['seed'])
    rng = random.Random(cfg['seed'])
    output = Path(cfg['output_dir'])
    output.mkdir(parents=True, exist_ok=True)
    data = json.loads(Path(cfg['data_config']).read_text())
    started = time.monotonic()
    state = {'config':cfg,'data_config':data,'status':'loading','history':[],
             'reader_updates':0,'pretrained_weight_updates':0}
    state['readback_source_sha256']={str(path):file_digest(path) for path in [
        Path(__file__),Path('embedded_programs/result_tokens/bridge.py'),
        Path('embedded_programs/result_tokens/shared_kv.py'),Path('embedded_programs/result_tokens/tasks.py'),
        Path('embedded_programs/result_tokens/data.py'),Path('embedded_programs/result_tokens/checkpoints.py')]}
    dump(output/'run.json',state)
    model, tokenizer, task_cfg, evidence, history = initialize_readback(cfg)
    state['history'] = list(history)
    state['resumed_updates'] = len(history)
    model.bridge.normalize_result = cfg.get('normalize_result', False)
    state['source_checkpoint'] = evidence
    corpus = ReadbackCorpus(cfg['entry'], task_cfg, model, tokenizer,
                            limit=cfg['task_train_examples'], dev_limit=cfg['task_eval_examples'])
    validation = encode_corpus(tokenizer, corpus_texts(data,'validation'),data['max_length'])
    test = encode_corpus(tokenizer,corpus_texts(data,'test'),data['max_length'])
    training = encode_corpus(tokenizer,corpus_texts(data,'train'),data['max_length'])
    # Do not replay an exact held-out paragraph, even if the upstream corpus repeats it.
    held = {tuple(x) for x in validation+test}
    training = [x for x in training if tuple(x) not in held]
    model.eval()
    state['before_general'] = evaluate(model,tokenizer,validation,batch_size=cfg['language_batch'],device=cfg['device'])
    parameters = [p for p in model.parameters() if p.requires_grad]
    groups = [{'params':model.bridge.parameters(),'lr':cfg['bridge_lr']},
              {'params':[p for n,p in model.backbone.named_parameters() if p.requires_grad],'lr':cfg['speaker_lr']}]
    optimizer = torch.optim.AdamW(groups,weight_decay=.01)
    # Reader/program remain in eval mode, including dropout, throughout readback fitting.
    rows = corpus.splits['train']
    sampler = TaskSampler(rows, balanced=cfg.get('balance_answers', False))
    state['training_answer_classes'] = len(sampler.groups)
    replay_fraction = cfg.get('result_replay_fraction', 0.)
    numeric = cfg['entry']['task'] == 'gsm8k'
    vocabulary = result_vocabulary(cfg['entry']['task'], task_cfg) if replay_fraction and not numeric else []
    alternative_mask = (replay_alternatives(vocabulary, cfg['result_replay_groups']).to(cfg['device'])
                        if cfg.get('result_replay_groups') else None)

    def train_steps(count, *, mixed, stage):
        state['status'] = stage
        dump(output/'run.json',state)
        for step in range(count):
            optimizer.zero_grad(set_to_none=True)
            # Full backbone eval disables frozen reader dropout while LoRA gradients
            # remain enabled. The new speaker uses dropout=0.
            model.eval()
            use_language = mixed and step % 2 == 0
            if use_language:
                examples = rng.sample(training,cfg['language_batch'])
                ids, mask = next(batches(examples,tokenizer.pad_token_id,len(examples),cfg['device']))
                logits = model(input_ids=ids,attention_mask=mask,use_cache=False).logits
                loss = causal_loss(logits,ids,mask)
                loss.backward()
                loss = float(loss.detach())
                del logits
                kind='pretraining'
            else:
                selected = sampler.sample(rng,cfg['task_batch'])
                synthetic = None
                if replay_fraction and rng.random() < replay_fraction:
                    if numeric:
                        synthetic, answers = synthetic_numbers(model.program.features, len(selected), rng,
                                                                device=cfg['device'], **cfg.get('numeric_replay', {}))
                    else:
                        classes = torch.tensor([rng.randrange(len(vocabulary)) for _ in selected], device=cfg['device'])
                        answers = [vocabulary[int(index)].replace('_', ' ') for index in classes]
                        ambiguous = cfg.get('ambiguous_replay', False) and rng.random() < cfg.get('ambiguous_replay_fraction', .5)
                        synthetic = synthetic_results(classes, len(vocabulary), rng,
                            smoothing=cfg.get('result_replay_smoothing', .3), ambiguous=ambiguous,
                            alternative_mask=alternative_mask)
                    selected = [dict(row, answer=answer) for row, answer in zip(selected, answers)]
                # The batch is drawn whole, then optionally run in pieces to bound memory.
                micro = cfg.get('task_micro_batch', len(selected))
                pieces = []
                for start in range(0, len(selected), micro):
                    inputs,score=corpus.batch(selected[start:start+micro],device=cfg['device'])
                    replay = (result_replay(model, synthetic[start:start+micro], inputs['public_inputs'].get('edge_groups'))
                              if synthetic is not None else nullcontext())
                    pieces.append((inputs, score, replay))
                loss = task_backward(model, pieces)
                del pieces
                kind='result_replay' if synthetic is not None else 'task_response'
            bridge_grad = gradient_norm(model.bridge.parameters())
            speaker_grad = gradient_norm(model.backbone.parameters())
            if stage == 'readback_training' and step == 0 and not bridge_grad > 0:
                raise RuntimeError('response loss has no gradient path to the result bridge; diagnose before training')
            norm = float(torch.nn.utils.clip_grad_norm_(parameters,1.))
            optimizer.step()
            record={'stage':stage,'step':step+1,'kind':kind,'loss':loss,
                    'bridge_gradient_norm':bridge_grad,'speaker_gradient_norm':speaker_grad,'gradient_norm':norm}
            state['history'].append(record)
            if step==0 or (step+1)%cfg['log_every']==0:
                print(json.dumps(record),flush=True)
                dump(output/'run.json',state)

    train_steps(cfg['bridge_steps'],mixed=False,stage='readback_training')
    model.eval()
    state['after_readback_general']=evaluate(model,tokenizer,validation,batch_size=cfg['language_batch'],device=cfg['device'])
    state['recovery_rounds']=[]
    current=state['after_readback_general']['perplexity']
    # A threshold crossing at either measurement triggers the requested mixed replay.
    required=max(current,state['before_general']['perplexity'])>cfg['threshold']
    minimum_rounds = cfg.get('minimum_recovery_rounds', 0)
    for round_index in range(cfg['max_recovery_rounds']):
        if not required and round_index >= minimum_rounds:
            break
        train_steps(cfg['recovery_steps'],mixed=True,stage=f'mixed_recovery_{round_index+1}')
        metric=evaluate(model,tokenizer,validation,batch_size=cfg['language_batch'],device=cfg['device'])
        state['recovery_rounds'].append(metric)
        print(json.dumps({'recovery_round':round_index+1,**metric}),flush=True)
        required=metric['perplexity']>cfg['threshold']
    model.eval()
    # The threshold evaluation already scores the exact final weights. Reuse it
    # instead of spending another full pass over the same validation sample.
    state['final_general_validation']=(state['recovery_rounds'][-1] if state['recovery_rounds']
                                       else state['after_readback_general'])
    state['final_general_test']=evaluate(model,tokenizer,test,batch_size=cfg['language_batch'],device=cfg['device'])
    public,_=corpus.batch(corpus.splits['train'][:1],device=cfg['device'],answers=False)
    public=left_pad_readback_inputs(public)
    generation=model.generate(**public,max_new_tokens=32,do_sample=False,
        eos_token_id=sorted(eos_ids(tokenizer,model.backbone)),pad_token_id=tokenizer.pad_token_id)
    state['generation_example']={'input_id':corpus.splits['train'][0]['id'],
        'text':tokenizer.decode(generation[-1,public['input_ids'].shape[1]:],skip_special_tokens=True)}
    weights={n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad}
    torch.save(weights,output/'readback.pt')
    state.update(status='complete',seconds=time.monotonic()-started,
        threshold_met=state['final_general_validation']['perplexity']<=cfg['threshold'],
        trainable_parameters=sum(p.numel() for p in parameters),
        task_train_examples=len(rows),task_validation_examples=len(corpus.splits['validation']))
    dump(output/'summary.json',state)
    dump(output/'run.json',state)
    print(json.dumps({k:v for k,v in state.items() if k not in ('history','config','data_config')}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())|{'config_path':str(args.config.resolve())}
    try:
        run(cfg)
    except BaseException as error:
        dump(Path(cfg['output_dir'])/'failure.json',{'config':cfg,'error':str(error),'type':type(error).__name__})
        raise

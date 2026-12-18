"""Legal MAP for the Super-CLEVR SPACE beliefs through the exact executor (readout control).

Stages (one config, run in order):

* ``export``   GPU. Replays the Table 1 checkpoint on one split and saves its beliefs: the
               candidate programs Soft executes (top-k plus one per skeleton) with their log
               probabilities, and each image's scene belief (presence, attribute combos,
               relations, part states). Reference answers are not read.
* ``temper``   GPU. Runs the unchanged scene executor on tempered beliefs. Every categorical
               argument ``p`` becomes ``(p / max p)^beta``. The executor is multilinear and never
               divides, so for one candidate program it returns, per answer y,
               ``W_y(beta) = sum over legal assignments a with answer y of r(a)^beta``, where
               ``r(a)`` is the assignment's probability relative to the per-argument argmax.
               ``beta = 1`` is Soft. As beta grows, ``W_y^(1/beta)`` falls to ``max_a r(a)``: the
               max-product (legal MAP) value. Two bounds make the limit checkable:
               upper ``W_y(beta)^(1/beta)`` (any beta) and lower ``(W_y(beta)/W_y(gamma))^(1/(beta-gamma))``
               (beta > gamma; every summed r(a) is at most the max). A question's MAP answer is
               certified exact when its lower bound beats every other answer's upper bound
               and the bound of each candidate program left out (log prior, since r <= 1).
* ``analyze``  CPU. Scores readouts against reference answers (scoring only).

The MAP is over the full joint of the arguments (program, every object combo, every part state):
arguments a program never reads sit at their argmax, a factor shared by all programs.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from embedded_programs.evaluation.paper_study.data import file_digest, read_jsonl

EPS_LOG = np.log(1e-280)       # tempered masses below this are treated as underflow


def load_model(source, cfg):
    from scripts.eval.readout_diagnostics.export import evaluation_entry
    from embedded_programs.evaluation.paper_study.backends import build_backend

    summary = json.loads(Path(source['summary']).read_text())
    entry = evaluation_entry(summary, source['view'])
    checkpoint = entry['checkpoint']['path']
    if file_digest(Path(checkpoint) / 'trainable.pt') != entry['weights_sha256']:
        raise ValueError('checkpoint weights changed')
    training = summary['training_config'] | {'device': cfg['device']}
    torch.backends.cuda.matmul.allow_tf32 = False          # TF32 corrupts the executor
    torch.manual_seed(training['seed'])
    backend = build_backend(training)
    backend.restore(checkpoint)
    return backend, training, summary, entry


@torch.no_grad()
def export(source, cfg, out):
    from embedded_programs.evaluation.paper_study.data import load_inputs
    from embedded_programs.superclevr.reader.reader import program_candidates

    backend, training, summary, entry = load_model(source, cfg)
    model = backend.model.eval()
    manifest = json.loads(Path(training['manifest']).read_text())
    rows = load_inputs(manifest, cfg['split'])[:cfg.get('limit')]
    batch_size = summary['config'].get('eval_batch', training['eval_batch'])
    q = {k: [] for k in ('ids', 'groups', 'templates', 'image', 'skel', 'slots', 'logp', 'valid', 'soft', 'commit')}
    images, scenes, drift, began = {}, {k: [] for k in ('presence', 'attrs', 'rel', 'parts')}, 0., time.monotonic()
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        output = model(**backend.inputs.batch(batch, backend.tokenizer, cfg['device']), read_only=True)
        soft, commit = model.soft(output).mass, model.commit(output).mass
        skel, slots, logp, valid = program_candidates(output['program'], model.inventory.used, training['top_k'],
                                                      training['cover'], training['cover_min'])
        scene = output['scene']
        for i, row in enumerate(batch):
            group = row['metadata']['group']
            if group not in images:
                images[group] = len(images)
                for k in scenes:
                    scenes[k].append(getattr(scene, k)[i].cpu())
            else:   # the scene belief is question independent; record batch numerics only
                drift = max(drift, float((scenes['parts'][images[group]] - scene.parts[i].cpu()).abs().max()))
            for k, v in (('ids', row['id']), ('groups', group), ('templates', row['metadata']['template']),
                         ('image', torch.tensor(images[group])), ('skel', skel[i].cpu()), ('slots', slots[i].cpu()),
                         ('logp', logp[i].cpu()), ('valid', valid[i].cpu()), ('soft', soft[i].cpu()),
                         ('commit', commit[i].cpu())):
                q[k].append(v)
        if offset % (250 * batch_size) == 0:
            print(f"{source['name']}: {offset + len(batch)}/{len(rows)} in {time.monotonic() - began:.0f}s", flush=True)
    stack = lambda v: torch.stack(v) if isinstance(v[0], torch.Tensor) else v   # noqa: E731
    torch.save({'questions': {k: stack(v) for k, v in q.items()}, 'scenes': {k: torch.stack(v) for k, v in scenes.items()},
                'checkpoint': entry['checkpoint']['path'], 'weights_sha256': entry['weights_sha256'],
                'public_grammar': training['public_grammar'], 'part_drift': drift},
               out / 'beliefs.pt')
    return {'rows': len(rows), 'images': len(images), 'part_drift_across_batches': drift,
            'export_seconds': time.monotonic() - began}


def tempered(scene, beta, read_parts=None):
    """``(p / max p)^beta`` per categorical. With ``read_parts [rows, NPART]`` (the read-share run)
    every object law and the read part laws get one ``max p`` multiplied back."""
    def law(p, scale):
        logp = p.double().log()
        top = logp.amax(-1, keepdim=True)
        return ((logp - top) * beta + top * scale).exp()
    scaled = read_parts is not None
    attrs = law(scene['attrs'], float(scaled))
    parts = law(scene['parts'], read_parts[:, None, :, None].double() if scaled else 0.)
    e = scene['presence'].double()[..., None]
    return torch.cat([e * attrs, 1 - e], -1), scene['rel'].double(), parts


def read_part_mask(inventory, part_space, skel, slots, named_only=False):
    """``[rows, NPART]`` parts whose state can change the answer of each program: for part
    predicates (``owners``) the parts of the predicate's role, for ``part_of`` the named part,
    all parts otherwise (only the parts a program reads are touched then). Predicates sum the
    other parts of each object out; they must not count as read in the share. ``named_only``
    keeps only the named parts for programs without predicates (a count of parts read)."""
    from embedded_programs.superclevr.program.belief_executor import plan_of
    from embedded_programs.superclevr.program.belief_tables import constants
    from embedded_programs.superclevr.program.part_belief import part_constants
    from embedded_programs.superclevr.program.program_inventory import key_slot, role_slot
    from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE

    role_map = constants(DEFAULT_SPACE, part_space, torch.device('cpu'))[2]
    tables = part_constants(part_space, torch.device('cpu'))
    part_roles, part_keys = tables['part_roles'], tables['part_keys']           # [NPART], [n_keys, n_shapes]
    mask = torch.ones(len(skel), len(part_space.names), dtype=torch.bool)
    for r, s in enumerate(skel.tolist()):
        skeleton = inventory.skeletons[s]
        plan = plan_of(skeleton.key)
        if not plan.predicates and not named_only:
            continue
        mask[r] = False
        for owners in plan.predicates:
            role = role_map[slots[r, role_slot(skeleton.nodes[skeleton.nodes[owners].inputs[0]].part_block)]]
            mask[r] |= (part_roles == role) | (role < 0)
        for part in plan.part_query.values():
            named = part_keys[slots[r, key_slot(skeleton.nodes[part].part_of)]]
            mask[r, named[named >= 0]] = True
    return mask


@torch.no_grad()
def temper(source, cfg, out):
    """Per question and answer: the MAP value per beta (relative log units) and the read value."""
    from embedded_programs.superclevr.data.grammar import load_public_inventory
    from embedded_programs.superclevr.program.belief_executor import execute_programs
    from embedded_programs.superclevr.program.part_belief import default_part_space
    from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE

    data = torch.load(out / 'beliefs.pt')
    qs, sc, device = data['questions'], data['scenes'], cfg['device']
    inventory, part_space = load_public_inventory(data['public_grammar']), default_part_space(DEFAULT_SPACE)
    betas, share_betas = cfg['betas'], cfg['share_betas']
    n = len(qs['ids'])
    value_out = np.full((n, len(betas), 46), -np.inf)
    read_out = np.full((n, len(share_betas), 46), -np.inf)
    dropped = np.full(n, -np.inf)
    kept_count, began = [], time.monotonic()
    run = lambda state, rel, parts: execute_programs(inventory.skeletons, skel, slots, state, rel, parts=parts,  # noqa: E731
                                                     part_space=part_space).mass.clamp_min(0).log()
    for start in range(0, n, cfg['questions_per_call']):
        rows = torch.arange(start, min(n, start + cfg['questions_per_call']))
        logp, valid = qs['logp'][rows].double(), qs['valid'][rows]
        top = torch.where(valid, logp, -torch.inf).amax(1, keepdim=True)
        keep = valid & (logp >= top - cfg['prune_nats'])
        # a left-out program's legal mass is at most its prior: every r(a) <= 1
        dropped[rows.numpy()] = torch.where(valid & ~keep, logp, -torch.inf).amax(1).numpy()
        b, m = keep.nonzero(as_tuple=True)
        kept_count.append(keep.sum(1))
        image = qs['image'][rows][b]
        scene = {k: v[image].to(device) for k, v in sc.items()}
        skel, slots = qs['skel'][rows][b, m], qs['slots'][rows][b, m]
        read_parts = read_part_mask(inventory, part_space, skel, slots).to(device)
        prior = logp[b, m].to(device)
        scatter = lambda v: torch.full((len(rows), keep.shape[1], 46), -torch.inf, dtype=torch.float64,  # noqa: E731
                                       device=device).index_put((b.to(device), m.to(device)), v)
        for j, beta in enumerate(betas):
            log_w = run(*tempered(scene, beta))
            log_w = torch.where(log_w > EPS_LOG, log_w, -torch.inf)
            value = prior[:, None] + log_w / beta                      # log W^(1/beta): MAP value, relative units
            best = scatter(value).max(1)                               # per answer, the best candidate program
            value_out[rows.numpy(), j] = best.values.cpu().numpy()
            if beta not in share_betas:
                continue
            # The scaled run multiplies back each read argument's max, so the gap is the tempered
            # average of their log max: it tends to the MAP assignment's (absolute log units).
            log_read = run(*tempered(scene, beta, read_parts))
            read = torch.where(torch.isfinite(log_w) & (log_read > EPS_LOG), value + log_read - log_w, -torch.inf)
            read = scatter(read).gather(1, best.indices[:, None]).squeeze(1)
            read_out[rows.numpy(), share_betas.index(beta)] = read.cpu().numpy()
        if start % (20 * cfg['questions_per_call']) == 0:
            print(f"{source['name']} temper: {start + len(rows)}/{n} in {time.monotonic() - began:.0f}s", flush=True)
    kept = torch.cat(kept_count).float()
    np.savez_compressed(out / 'tempered.npz', betas=np.array(betas, float), share_betas=np.array(share_betas, float),
                        dropped=dropped, value=value_out, read=read_out)
    return {'temper_seconds': time.monotonic() - began, 'kept_programs_mean': float(kept.mean()),
            'kept_programs_max': int(kept.max())}


def map_bounds(value, betas):
    """``value [n, B, 46]`` log W^(1/beta) per beta (relative units) -> upper, lower ``[n, 46]``.

    Per answer the max over candidate programs is taken before the bounds; both bounds hold for
    the program attaining the max, so the lower bound is valid and the upper bound is the
    max over programs at the smallest value (Lp norms fall with beta)."""
    upper = np.where(np.isfinite(value), value, np.inf).min(1)
    upper = np.where(np.isinf(upper), -np.inf, upper)
    log_w = value * betas[None, :, None]
    lower = np.full(upper.shape, -np.inf)
    np.seterr(invalid='ignore')                                       # -inf - -inf where both underflow
    for i in range(len(betas)):
        for j in range(i):
            diff = (log_w[:, i] - log_w[:, j]) / (betas[i] - betas[j])
            lower = np.maximum(lower, np.where(np.isfinite(log_w[:, i]) & np.isfinite(log_w[:, j]), diff, -np.inf))
    return upper, np.minimum(lower, upper)


SHARE_BINS = (0., .1, .3, .6, .9, 1.0001)


def analyze(source, cfg, out):
    """Readouts scored against reference answers (scoring only): accuracy, gaps, shares, Brier."""
    from embedded_programs.evaluation.readout_diagnostics import difference, multiclass_brier
    from embedded_programs.superclevr.data.dataset import ANSWER_INDEX, ANSWER_VOCAB
    from scripts.eval.readout_diagnostics.diagnostics import sampled_map, verified_rows

    data = torch.load(out / 'beliefs.pt')['questions']
    t = np.load(out / 'tempered.npz')
    betas = t['betas']
    manifest = json.loads(Path(source['manifest']).read_text())
    gold_of = {r['id']: ANSWER_INDEX[r['answer']] for r in verified_rows(manifest['splits'][cfg['split']]['answers'])}
    ids, groups, templates = data['ids'], np.array(data['groups']), np.array(data['templates'])
    gold = np.array([gold_of[i] for i in ids])
    soft, commit = data['soft'].double().numpy(), data['commit'].double().numpy()
    hard = lambda law: np.where(law.sum(-1) > 0, law.argmax(-1), -1)                       # noqa: E731
    upper, lower = map_bounds(t['value'], betas)
    legal = np.isfinite(upper).any(-1)
    map_answer = np.where(legal, upper.argmax(-1), -1)
    rival = np.where(np.arange(46)[None] == map_answer[:, None], -np.inf, upper).max(-1)
    certified = legal & (np.take_along_axis(lower, np.maximum(map_answer, 0)[:, None], 1)[:, 0]
                         > np.maximum(rival, t['dropped']))
    # max law: each answer scored by its best legal assignment (tightest upper bound), normalized
    finite = np.where(np.isfinite(upper), upper, -np.inf)
    max_law = np.exp(finite - finite.max(-1, keepdims=True))
    max_law = np.where(legal[:, None], max_law / max_law.sum(-1, keepdims=True), 0)
    preds = {'soft': hard(soft), 'commit': hard(commit), 'legal_map': map_answer}
    samples = torch.load(Path(source['samples']))
    order = np.array([{i: n for n, i in enumerate(samples['ids'])}[i] for i in ids])   # replayed pool order
    remap = np.array([ANSWER_INDEX[a] for a in samples['answer_vocab']])
    for n in cfg['sampled_map']:
        chosen = sampled_map(samples, n)[order]
        preds[f'sampled_map{n}'] = np.where(chosen >= 0, remap[np.maximum(chosen, 0)], -1)
    correct = {k: v == gold for k, v in preds.items()}
    # share of the Soft answer's mass carried by its best legal assignment (arguments the program reads)
    ys = np.maximum(preds['soft'], 0)
    read = t['read'][np.arange(len(ys)), :, ys]                                              # [n, share betas]
    last = np.where(np.isfinite(read), np.arange(read.shape[1])[None], -1).max(1)
    share = np.where(last >= 0, np.exp(np.minimum(0, read[np.arange(len(ys)), np.maximum(last, 0)]
                                                  - np.log(soft[np.arange(len(ys)), ys]))), 0.)
    boot = dict(n_boot=cfg['n_boot'], seed=cfg['bootstrap_seed'])

    def block(mask):
        rows = {k: {'acc': float(v[mask].mean())} for k, v in correct.items()}
        for k in ('legal_map', 'commit', f"sampled_map{cfg['sampled_map'][-1]}"):
            rows[k]['soft_minus'] = difference(correct['soft'][mask], correct[k][mask], groups[mask], **boot)
        rows['n'] = int(mask.sum())
        rows['map_certified'] = float(certified[mask].mean())
        rows['map_differs_from_soft'] = float((preds['legal_map'] != preds['soft'])[mask].mean())
        rows['share_median'] = float(np.median(share[mask]))
        return rows

    briers = {'soft': np.array([multiclass_brier(p, g) for p, g in zip(soft, gold)]),
              'soft_renormalized': np.array([multiclass_brier(p / max(p.sum(), 1e-300), g) for p, g in zip(soft, gold)]),
              'max_law': np.array([multiclass_brier(p, g) for p, g in zip(max_law, gold)]),
              'legal_map_one_hot': np.array([multiclass_brier(np.eye(46)[a] if a >= 0 else np.zeros(46), g)
                                             for a, g in zip(map_answer, gold)])}
    everything = np.ones(len(ids), bool)
    result = {'n': len(ids), 'all': block(everything),
              'by_template': {name: block(templates == name) for name in sorted(set(templates))},
              'by_share': {f'[{lo:g},{hi:.1f})': block((share >= lo) & (share < hi))
                           for lo, hi in zip(SHARE_BINS[:-1], SHARE_BINS[1:]) if ((share >= lo) & (share < hi)).any()},
              'brier': {k: float(v.mean()) for k, v in briers.items()}
              | {'soft_minus_max_law': difference(briers['soft'], briers['max_law'], groups, **boot),
                 'soft_renormalized_minus_max_law': difference(briers['soft_renormalized'], briers['max_law'], groups, **boot)},
              'map_legal': float(legal.mean()), 'map_certified': float(certified.mean()),
              'share_by_template': {name: {'median': float(np.median(share[templates == name])),
                                           'mean': float(share[templates == name].mean())}
                                    for name in sorted(set(templates))}}
    archived = {r['id']: r['pred'] for r in verified_rows(source['archived']) if r['readout'] == 'soft'}
    result['soft_agrees_with_archive'] = float(np.mean([archived[i] == (None if a < 0 else ANSWER_VOCAB[a])
                                                        for i, a in zip(ids, preds['soft'])]))
    np.savez_compressed(out / 'rows.npz', ids=np.array(ids), gold=gold, share=share, certified=certified,
                        max_law=max_law, **{f'pred_{k}': v for k, v in preds.items()})
    return result


STAGES = {'export': export, 'temper': temper, 'analyze': analyze}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('stage', choices=list(STAGES))
    parser.add_argument('--only', nargs='*')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    for source in cfg['sources']:
        if args.only and source['name'] not in args.only:
            continue
        out = Path(cfg['output_dir']) / source['name']
        out.mkdir(parents=True, exist_ok=True)
        record_path = out / f'{args.stage}.json'
        result = STAGES[args.stage](source, cfg | {'device': source.get('device', cfg['device'])}, out)
        record_path.write_text(json.dumps({'config': cfg | {'path': str(args.config), 'sha256': file_digest(args.config)},
                                           'source': source, 'result': result}, indent=1) + '\n')
        print(f"{source['name']} {args.stage} done", flush=True)


if __name__ == '__main__':
    main()

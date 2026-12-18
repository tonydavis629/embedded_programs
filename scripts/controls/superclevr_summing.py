"""Where summing over readings helps or hurts on Super-CLEVR part questions (readout diagnostic).

Reuses the beliefs and Legal MAP outputs of ``superclevr_legal_map.py`` (same config). Soft is
the Bayes decision under the adapter's beliefs, so it can lose to Legal MAP only where those
beliefs are miscalibrated. This script finds which beliefs carry the difference by rerunning the
unchanged executor on modified beliefs. No training; reference answers only score outputs.

* ``run``     GPU. Soft on the part templates under belief variants (parts committed, objects
              committed, small part states clipped), and, where Soft and Legal MAP disagree,
              one object committed at a time. Also answer-free counts of uncertain read parts.
* ``report``  CPU. Scores, error directions, the diagnostics' power and worked examples.

    uv run python scripts/controls/superclevr_summing.py CONFIG {run,report} [--only NAME]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.controls.superclevr_legal_map import read_part_mask

TEMPLATES = ('part_count', 'part_exist', 'part_compare')


def setup():
    from embedded_programs.superclevr.data.grammar import load_public_inventory
    from embedded_programs.superclevr.program.part_belief import default_part_space
    from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE
    return load_public_inventory, default_part_space(DEFAULT_SPACE)


def soft_mass(qs, scene, rows, inventory, part_space, device, prune):
    """``[len(rows), 46]`` Soft law (program mixture, as ``mixture_law``) for per-row scene tensors."""
    from embedded_programs.superclevr.program.belief_executor import execute_programs
    from embedded_programs.superclevr.program.scene_belief import SceneBelief

    logp, valid = qs['logp'][rows].double(), qs['valid'][rows]
    top = torch.where(valid, logp, -torch.inf).amax(1, keepdim=True)
    b, m = (valid & (logp >= top - prune)).nonzero(as_tuple=True)       # pruned programs carry < e^-prune
    s = SceneBelief(*(scene[k][b].to(device).double() for k in ('presence', 'attrs', 'rel', 'parts')))
    law = execute_programs(inventory.skeletons, qs['skel'][rows][b, m], qs['slots'][rows][b, m], s.state(), s.rel,
                           parts=s.parts, part_space=part_space)
    w = logp[b, m].exp().to(device)
    return torch.zeros(len(rows), 46, dtype=torch.float64, device=device).index_add(0, b.to(device), w[:, None] * law.mass).cpu()


def one_hot(p):
    return torch.nn.functional.one_hot(p.argmax(-1), p.shape[-1]).to(p.dtype)


def clip(p, tau):
    """Drop states below ``tau`` (the argmax always stays) and renormalize."""
    keep = (p >= tau) | (one_hot(p) > 0)
    q = p * keep
    return q / q.sum(-1, keepdim=True)


def variants(sc):
    commit_objects = {'presence': (sc['presence'] > .5).to(sc['presence'].dtype), 'attrs': one_hot(sc['attrs']),
                      'rel': (sc['rel'] > .5).to(sc['rel'].dtype)}
    return {'raw': sc,
            'parts_committed': sc | {'parts': one_hot(sc['parts'])},
            'objects_committed': sc | commit_objects,
            'presence_committed': sc | {'presence': commit_objects['presence']},
            'parts_clip_0.05': sc | {'parts': clip(sc['parts'], .05)},
            'parts_clip_0.2': sc | {'parts': clip(sc['parts'], .2)}}


def object_shapes(attrs):
    from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE
    return torch.as_tensor(DEFAULT_SPACE.combo_attribute('shape'))[attrs.argmax(-1)]          # [images, K]


def read_part_stats(qs, sc, rows, inventory, part_space):
    """Answer-free, per question: the read part laws of present objects under the top program."""
    best = torch.where(qs['valid'][rows], qs['logp'][rows], -torch.inf).argmax(1)
    skel = qs['skel'][rows].gather(1, best[:, None])[:, 0]
    slots = qs['slots'][rows][torch.arange(len(rows)), best]
    read = read_part_mask(inventory, part_space, skel, slots, named_only=True)                  # [n, NPART]
    shapes = object_shapes(sc['attrs'])
    in_shape = torch.zeros(shapes.shape[0], shapes.shape[1], len(part_space.names), dtype=torch.bool)
    for s, (_, members) in enumerate(part_space.universe):
        in_shape[..., list(members)] |= (shapes == s)[..., None]
    image = qs['image'][rows]
    present = sc['presence'][image] > .5                                                        # [n, K]
    mask = present[..., None] & in_shape[image] & read[:, None]                                 # [n, K, NPART]
    off = 1 - sc['parts'][image].double().amax(-1)                                              # non-argmax mass
    phantom = ((sc['presence'][image] >= .01) & (sc['presence'][image] < .5)).sum(1)
    return {'n_read_parts': mask.sum((1, 2)).numpy(),
            'n_small_off': (mask & (off >= .01) & (off < .3)).sum((1, 2)).numpy(),
            'n_mid_off': (mask & (off >= .3)).sum((1, 2)).numpy(),
            'off_mass': (off * mask).sum((1, 2)).numpy(),
            'n_phantom': phantom.numpy(), 'top_skel': skel.numpy(), 'top_slots': slots.numpy()}


def run(source, cfg, out):
    load_public_inventory, part_space = setup()
    data, saved = torch.load(out / 'beliefs.pt'), np.load(out / 'rows.npz')
    qs, sc, device = data['questions'], data['scenes'], cfg['device']
    inventory = load_public_inventory(data['public_grammar'])
    templates = np.array(qs['templates'])
    rows = torch.as_tensor(np.flatnonzero(np.isin(templates, TEMPLATES)))
    chunk, prune = cfg['questions_per_call'], cfg['prune_nats']
    laws = {}
    torch.backends.cuda.matmul.allow_tf32 = False          # TF32 corrupts the executor
    with torch.no_grad():
        for name, scene in variants(sc).items():
            per_image = {k: v for k, v in scene.items()}
            laws[name] = torch.cat([soft_mass(qs, {k: v[qs['image'][r]] for k, v in per_image.items()}, r,
                                              inventory, part_space, device, prune)
                                    for r in rows.split(chunk)]).numpy()
            print(source['name'], name, 'done', flush=True)
        # one object committed at a time, where Soft and Legal MAP disagree
        soft_pred, map_pred = saved['pred_soft'][rows], saved['pred_legal_map'][rows]
        dis = rows[torch.as_tensor(soft_pred != map_pred)]
        K = sc['presence'].shape[1]
        loo = np.zeros((len(dis), K, 46))
        for k in range(K):
            scene = {key: v.clone() for key, v in sc.items()}
            scene['presence'][:, k] = (scene['presence'][:, k] > .5).to(scene['presence'].dtype)
            scene['attrs'][:, k] = one_hot(scene['attrs'][:, k])
            scene['parts'][:, k] = one_hot(scene['parts'][:, k])
            loo[:, k] = torch.cat([soft_mass(qs, {key: v[qs['image'][r]] for key, v in scene.items()}, r,
                                             inventory, part_space, device, prune) for r in dis.split(chunk)]).numpy()
        print(source['name'], 'leave-one-object-committed done', flush=True)
    stats = read_part_stats(qs, sc, rows, inventory, part_space)
    np.savez_compressed(out / 'summing.npz', rows=rows.numpy(), disagree_rows=dis.numpy(), loo=loo,
                        **{f'law_{k}': v for k, v in laws.items()}, **{f'stat_{k}': v for k, v in stats.items()})
    stored = qs['soft'][rows].double().numpy()
    return {'rows': len(rows), 'disagree': len(dis),
            'raw_vs_stored_max_abs': float(np.abs(laws['raw'] - stored).max())}


def report(source, cfg, out):
    from embedded_programs.evaluation.paper_study.data import read_jsonl
    from embedded_programs.superclevr.data.dataset import ANSWER_VOCAB
    load_public_inventory, part_space = setup()
    data, saved, z = torch.load(out / 'beliefs.pt'), np.load(out / 'rows.npz'), np.load(out / 'summing.npz')
    qs, sc = data['questions'], data['scenes']
    inventory = load_public_inventory(data['public_grammar'])
    rows, dis = z['rows'], z['disagree_rows']
    templates = np.array(qs['templates'])[rows]
    gold, soft_pred, map_pred = saved['gold'][rows], saved['pred_soft'][rows], saved['pred_legal_map'][rows]
    share = saved['share'][rows]
    pred = lambda law: np.where(law.sum(-1) > 0, law.argmax(-1), -1)                          # noqa: E731
    result = {}
    for t in TEMPLATES:
        sel = templates == t
        d = sel & (soft_pred != map_pred)
        r = {'n': int(sel.sum()), 'disagree': int(d.sum()),
             'acc': {name.removeprefix('law_'): float((pred(z[name][sel]) == gold[sel]).mean())
                     for name in z.files if name.startswith('law_')} | {'legal_map': float((map_pred[sel] == gold[sel]).mean())},
             'on_disagree': {'soft_right': int((soft_pred == gold)[d].sum()), 'map_right': int((map_pred == gold)[d].sum())}}
        # direction of Soft's errors on disagreements
        wrong = d & (soft_pred != gold) & (map_pred == gold)
        pairs = {}
        for s, g in zip(soft_pred[wrong], gold[wrong]):
            key = f'soft={ANSWER_VOCAB[s]} gold={ANSWER_VOCAB[g]}'
            pairs[key] = pairs.get(key, 0) + 1
        r['soft_wrong_map_right'] = dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:6])
        right = d & (soft_pred == gold) & (map_pred != gold)
        pairs = {}
        for s, g in zip(map_pred[right], gold[right]):
            key = f'map={ANSWER_VOCAB[s] if s >= 0 else None} gold={ANSWER_VOCAB[g]}'
            pairs[key] = pairs.get(key, 0) + 1
        r['soft_right_map_wrong'] = dict(sorted(pairs.items(), key=lambda kv: -kv[1])[:6])
        # answer-free diagnostics on disagreements: Soft wrong vs Legal MAP wrong
        stats = {}
        for name in ('n_read_parts', 'n_small_off', 'n_mid_off', 'off_mass', 'n_phantom'):
            v = z[f'stat_{name}']
            stats[name] = {'soft_wrong': float(np.median(v[wrong])) if wrong.any() else None,
                           'map_wrong': float(np.median(v[right])) if right.any() else None}
        stats['share'] = {'soft_wrong': float(np.median(share[wrong])) if wrong.any() else None,
                          'map_wrong': float(np.median(share[right])) if right.any() else None}
        r['median_diagnostics_on_disagree'] = stats
        # leave-one-object-committed: how many objects carry the Soft answer's mass
        pos = {row: i for i, row in enumerate(dis)}
        idx = np.array([pos[x] for x in rows[d]])
        base = z['law_raw'][d][np.arange(d.sum()), soft_pred[d]]
        drop = base[:, None] - z['loo'][idx, :, soft_pred[d]] if len(idx) else np.zeros((0, 10))
        rel = np.clip(drop, 0, None) / base[:, None]
        carriers = (rel > .1).sum(1)
        flips = (pred(z['loo'][idx]) != soft_pred[d][:, None]).sum(1) if len(idx) else np.zeros(0)
        sw = wrong[d]
        r['objects_carrying_soft_answer'] = {
            'soft_wrong': {'median_objects_over_10pct': float(np.median(carriers[sw])) if sw.any() else None,
                           'median_max_single_object_share': float(np.median(rel[sw].max(1))) if sw.any() else None,
                           'share_flipped_by_one_object': float((flips[sw] > 0).mean()) if sw.any() else None},
            'soft_right': {'median_objects_over_10pct': float(np.median(carriers[~sw])) if (~sw).any() else None,
                           'median_max_single_object_share': float(np.median(rel[~sw].max(1))) if (~sw).any() else None,
                           'share_flipped_by_one_object': float((flips[~sw] > 0).mean()) if (~sw).any() else None}}
        result[t] = r
    # any-part predicates (role "part": every part of the object is read) vs a named part role
    any_role = np.array([any(n.function == 'parts_role' and n.value == 'part' for n in inventory.materialize(int(k), v))
                         for k, v in zip(z['stat_top_skel'], z['stat_top_slots'])])
    result['by_role'] = {f'{t} {kind}': {'n': int(sel.sum()), 'soft': float((soft_pred == gold)[sel].mean()),
                                         'legal_map': float((map_pred == gold)[sel].mean()),
                                         'median_read_parts': float(np.median(z['stat_n_read_parts'][sel]))}
                         for t in TEMPLATES for kind, mask in (('any part', any_role), ('named part', ~any_role))
                         for sel in [(templates == t) & mask] if sel.any()}
    # answer-free predictor: does the number of read parts tell when Soft beats Legal MAP?
    d = (soft_pred != map_pred) & ((soft_pred == gold) | (map_pred == gold))
    n_read = z['stat_n_read_parts'].astype(float)
    pos, neg = n_read[d & (soft_pred == gold)], n_read[d & (map_pred == gold)]
    result['read_parts_auc_soft_right'] = float((pos[:, None] > neg[None]).mean() + .5 * (pos[:, None] == neg[None]).mean())
    result['hybrid_soft_if_40_read_parts'] = {'hybrid': float((np.where(n_read >= 40, soft_pred, map_pred) == gold).mean()),
                                              'soft': float((soft_pred == gold).mean()),
                                              'legal_map': float((map_pred == gold).mean())}
    # is the part belief image dependent? every part law of every present object
    shapes = object_shapes(sc['attrs'])
    laws = torch.cat([sc['parts'][(sc['presence'] > .5) & (shapes == i)][:, list(members)].reshape(-1, sc['parts'].shape[-1])
                      for i, (_, members) in enumerate(part_space.universe)]).double()
    tv = .5 * (laws - laws.mean(0)).abs().sum(-1)
    result['part_laws'] = {'n': len(laws), 'p_inherited_mean': float(laws[:, 0].mean()), 'p_inherited_sd': float(laws[:, 0].std()),
                           'argmax_inherited_share': float((laws.argmax(-1) == 0).double().mean()),
                           'tv_to_mean_law_median': float(tv.median()), 'tv_to_mean_law_p95': float(tv.quantile(.95))}
    # worked examples: Soft wrong and Legal MAP right (exist/compare), Soft right and Legal MAP wrong (count)
    inputs = {r['id']: r for r in read_jsonl(json.loads(Path(source['manifest']).read_text())['splits'][cfg['split']]['inputs']['path'])}
    ids = np.array(qs['ids'])[rows]
    names, attrs = part_space.names, part_space.attributes
    table = part_space.value_table
    state_name = lambda s: 'body' if s == 0 else '/'.join(v[table[a, s]] for a, (_, v) in enumerate(attrs))  # noqa: E731
    examples = {}
    for t in TEMPLATES:
        # the dominant direction of each template: count Soft right on an any-part predicate,
        # exist Soft "yes" for gold "no", compare Soft "no" for gold "yes" (Legal MAP right)
        yes, no = ANSWER_VOCAB.index('yes'), ANSWER_VOCAB.index('no')
        want = {'part_count': (soft_pred == gold) & (map_pred != gold) & any_role,
                'part_exist': (soft_pred == yes) & (gold == no) & (map_pred == gold),
                'part_compare': (soft_pred == no) & (gold == yes) & (map_pred == gold)}[t]
        cand = np.flatnonzero((templates == t) & want)
        if t == 'part_count':
            cand = cand[np.argsort(gold[cand], kind='stable')][:3]      # few objects to list
        else:
            cand = cand[z['stat_n_read_parts'][cand] >= 2]
            cand = cand[np.argsort(z['stat_n_read_parts'][cand], kind='stable')][:3]   # few read parts: quotable
        out_rows = []
        for c in cand:
            image = int(qs['image'][rows[c]])
            law = z['law_raw'][c] / z['law_raw'][c].sum()
            top = np.argsort(-law)[:3]
            prog = inventory.materialize(int(z['stat_top_skel'][c]), z['stat_top_slots'][c])
            read = read_part_mask(inventory, part_space, torch.tensor([z['stat_top_skel'][c]]),
                                  torch.tensor(z['stat_top_slots'][c])[None], named_only=True)[0]
            shapes = object_shapes(sc['attrs'][image:image + 1])[0]
            beliefs = []
            for k in range(sc['presence'].shape[1]):
                if sc['presence'][image, k] < .01:
                    continue
                members = set(dict(part_space.universe)[DEFAULT_SHAPES[int(shapes[k])]])
                for p in sorted(members):
                    if not read[p]:
                        continue
                    pk = sc['parts'][image, k, p].double()
                    st = torch.argsort(-pk)[:3]
                    beliefs.append(f"obj{k} (presence {float(sc['presence'][image, k]):.2f}, {DEFAULT_SHAPES[int(shapes[k])]}) "
                                   f"{names[p]}: " + ', '.join(f'{state_name(int(s))} {float(pk[s]):.2f}' for s in st))
            out_rows.append({'id': ids[c], 'question': inputs[ids[c]]['input']['question'],
                             'gold': ANSWER_VOCAB[gold[c]], 'legal_map': ANSWER_VOCAB[map_pred[c]] if map_pred[c] >= 0 else None,
                             'soft_law_top3': {ANSWER_VOCAB[a]: round(float(law[a]), 3) for a in top},
                             'top_program': ' '.join(f'{n.function}{"=" + str(n.value) if n.value else ""}' for n in prog),
                             'share_of_best_reading': float(share[c]), 'read_part_beliefs': beliefs[:24]})
        examples[t] = out_rows
    return {'by_template': result, 'examples': examples}


DEFAULT_SHAPES = None


def main():
    global DEFAULT_SHAPES
    from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE
    DEFAULT_SHAPES = DEFAULT_SPACE.values('shape')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('stage', choices=('run', 'report'))
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--device')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    for source in cfg['sources']:
        if args.only and source['name'] not in args.only:
            continue
        out = Path(cfg['output_dir']) / source['name']
        device = args.device or source.get('device', cfg['device'])
        result = (run if args.stage == 'run' else report)(source, cfg | {'device': device}, out)
        (out / f'summing_{args.stage}.json').write_text(json.dumps({'script': __file__, 'config': str(args.config),
                                                                     'source': source['name'], 'result': result},
                                                                    indent=1, default=str) + '\n')
        print(source['name'], args.stage, 'done', flush=True)


if __name__ == '__main__':
    main()

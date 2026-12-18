"""Export the argument beliefs behind Table 1 SPACE cells for the readout diagnostics.

Evaluation only: each source restores the frozen checkpoint that produced a Table 1 cell,
recomputes its per-argument beliefs on the same test pool, and proves the replay by comparing
the Soft and Commit answers it implies with the archived predictions. Reference answers are
never read here; the analysis (scripts/eval/readout_diagnostics/diagnostics.py) scores the exports.

    uv run python scripts/eval/readout_diagnostics/export.py configs/<dataset>/<stamp>_readout_diagnostics_export.json [--only clutrr_qwen]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from embedded_programs.evaluation.checkpoints import compare_replay
from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs, read_jsonl, write_jsonl


def evaluation_entry(summary, view):
    """The one evaluation of a multi-checkpoint summary that carries the Table 1 view."""
    entries = [e for e in summary['evaluations'] if view in e['views']]
    if len(entries) != 1:
        raise ValueError(f'expected one evaluation with view {view}, found {len(entries)}')
    return entries[0]


def checked_replay(archived, replayed, tolerance, out, record_drift=False):
    """Compare the replay with the archived Table 1 predictions.

    A source may declare `record_drift` when the reader's GPU numerics no longer reproduce the
    archive bit for bit; its readouts are then all computed from this one replay (so every
    comparison stays paired) and the changed rows are listed with the export.
    """
    write_jsonl(out / 'replay.predictions.jsonl', replayed)
    if file_digest(archived['path']) != archived['sha256']:
        raise ValueError('archived predictions changed')
    old = read_jsonl(archived['path'])
    replay = compare_replay(old, replayed)
    if replay['changed_answers'] or replay['max_absolute_confidence_change'] > tolerance:
        if not record_drift:
            raise ValueError(f'replay does not reproduce the archived Table 1 predictions: {replay}')
        new = {(r['id'], r['readout']): r for r in replayed}
        replay['changed'] = [{'id': r['id'], 'readout': r['readout'], 'archived': r['pred'],
                              'replayed': new[r['id'], r['readout']]['pred']}
                             for r in old if r['pred'] != new[r['id'], r['readout']]['pred']]
        replay['confidence_changes_above_tolerance'] = sum(
            abs(r['conf'] - new[r['id'], r['readout']]['conf']) > tolerance for r in old)
    return replay


@torch.no_grad()
def export_clutrr(source, cfg, out):
    """Edge beliefs [L,14] per test story from the step-2048 SPACE checkpoint."""
    from embedded_programs.evaluation.paper_study.backends import build_backend, kinship_row
    from embedded_programs.clutrr.reader import edge_readings

    summary = json.loads(Path(source['summary']).read_text())
    entry = evaluation_entry(summary, source['view'])
    checkpoint = entry['checkpoint']['path']
    if file_digest(Path(checkpoint) / 'trainable.pt') != entry['weights_sha256']:
        raise ValueError('checkpoint weights changed')
    training = summary['training_config'] | {'device': cfg['device']}
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(training['seed'])
    backend = build_backend(training)
    backend.restore(checkpoint)
    backend.model.eval()
    rows = load_inputs(json.loads(Path(training['manifest']).read_text()), 'test')
    ids, beliefs, predictions = [], [], []
    for offset in range(0, len(rows), training['eval_batch']):
        batch = rows[offset:offset + training['eval_batch']]
        # The archived predictions came from backend.predict on the same batches; replay it
        # and read the same edge beliefs it executes on.
        predictions.extend(backend.predict(batch))
        edges, lengths, _ = edge_readings(backend.model, [kinship_row(r) for r in batch], training, cfg['device'])
        for row, edge, length in zip(batch, edges.float().cpu(), lengths.tolist()):
            ids.append(row['id'])
            beliefs.append(edge[:length].clone())
    replay = checked_replay(entry['splits']['test']['predictions'], predictions, cfg['confidence_tolerance'], out,
                            cfg.get('record_drift', False))
    # The analysis recomputes Soft and Commit from these beliefs; they must match the backend too.
    law = {(p['id'], p['readout']): p['probs'] for p in predictions}
    for i, b in zip(ids, beliefs):
        soft = backend.executor(b[None].to(cfg['device']))[0].cpu()
        commit = backend.executor(F.one_hot(b.argmax(-1), 14).float()[None].to(cfg['device']))[0].cpu()
        for mode, value in (('soft', soft), ('commit', commit)):
            if (value - torch.tensor(law[i, mode])).abs().max() > cfg['confidence_tolerance']:
                raise ValueError(f'exported beliefs do not reproduce the {mode} law of {i}')
    torch.save({'ids': ids, 'edge_beliefs': beliefs}, out / 'beliefs.pt')
    return {'checkpoint': checkpoint, 'weights_sha256': entry['weights_sha256'], 'replay': replay,
            'rows': len(ids), 'archived_predictions': entry['splits']['test']['predictions']}


@torch.no_grad()
def export_cub(source, cfg, out):
    """Attribute beliefs [28,15] per test image from the epoch-40 head over cached public features."""
    from embedded_programs.cub.readout import load_reader
    from scripts.eval.cub_cached import verified
    from scripts.controls.cub_frozen_reader import predict

    summary = json.loads(Path(source['summary']).read_text())
    training = json.loads(verified(summary['training_summary']).read_text())
    train_cfg = training['config']
    checkpoint = verified(summary['checkpoint'])
    manifest = json.loads(verified({'path': train_cfg['manifest'], 'sha256': training['manifest_sha256']}).read_text())
    features = json.loads(verified({'path': train_cfg['feature_summary'],
                                    'sha256': training['feature_summary_sha256']}).read_text())
    rows = load_inputs(manifest, 'test')
    cache = torch.load(verified(features['features']['test']), map_location='cpu', mmap=True, weights_only=True)
    if cache['image_ids'].tolist() != [r['input']['image_id'] for r in rows]:
        raise ValueError('feature order differs from input pool')
    reader = load_reader(checkpoint, database_root=train_cfg['database_root'],
                         hidden_size=cache['hidden'].shape[-1], device='cpu')
    evaluation = train_cfg | {'device': 'cpu', 'eval_batch': summary['config']['eval_batch']}
    replay = checked_replay(summary['test']['predictions'], predict(reader, cache, rows, cfg=evaluation),
                            cfg['confidence_tolerance'], out)
    beliefs = []
    for offset in range(0, len(rows), evaluation['eval_batch']):
        h = cache['hidden'][offset:offset + evaluation['eval_batch']]
        m = cache['mask'][offset:offset + evaluation['eval_batch']]
        beliefs.append(reader.head.posterior(h.float(), m.float(), reader.temperature))
    tool = reader.tool
    torch.save({'ids': [r['id'] for r in rows], 'groups': [r['metadata']['group'] for r in rows],
                'image_ids': [int(r['input']['image_id']) for r in rows], 'beliefs': torch.cat(beliefs),
                'weights': tool.weights.clone(), 'value_mask': tool.value_mask.clone(),
                'scale': reader.scale.clone(), 'categories': tool.categories, 'values': tool.values},
               out / 'beliefs.pt')
    return {'checkpoint': str(checkpoint), 'replay': replay, 'rows': len(rows),
            'archived_predictions': summary['test']['predictions'], 'database_root': train_cfg['database_root']}


def commit_failure(model, output, row, skeleton, slots):
    """Why the committed program returned no answer, from the discrete executor on the committed scene."""
    from embedded_programs.superclevr.program.executor import execute
    from embedded_programs.superclevr.program.scene_belief import scene_dict

    program = model.inventory.materialize(int(skeleton), slots.tolist())
    try:
        execute(program, scene_dict(output['scene'], row, part_space=model.part_space))
    except ValueError as error:
        return 'unique' if str(error).startswith('unique') else 'part_of' if str(error).startswith('part_of') else str(error)
    return 'answered_by_discrete_executor'


@torch.no_grad()
def superclevr_samples(model, output, samples, generator):
    """Independent joint draws of every argument the committed program reads.

    Program: skeleton, then each slot it uses. Scene: each present object's attribute combo
    and each part state (presence and relations are already point masses). Returns the answer
    index of each executed draw (-1: no legal execution), its log-probability per argument
    family (program, objects, parts), whether the drawn skeleton reads parts at all, and the
    per-question argument entropies (sums and counts per family; parts are counted only when
    the most probable skeleton reads parts).
    """
    from embedded_programs.superclevr.program.belief_executor import execute_programs
    from embedded_programs.superclevr.program.program_inventory import assignment_logp, candidate_laws
    from embedded_programs.superclevr.program.scene_belief import SceneBelief

    scene, program, inventory = output['scene'], output['program'], model.inventory
    used = inventory.used.to(program.skel_logp.device)
    B, N = program.skel_logp.shape[0], samples
    skel = torch.multinomial(program.skel_logp.exp().float(), N, replacement=True, generator=generator)   # [B,N]
    laws = candidate_laws(program.slot_logp, skel)                                                        # [B,N,S,V]
    delta = torch.full_like(laws[0, 0, 0], float('-inf'))
    delta[0] = 0
    laws = torch.where(used[skel][..., None], laws, delta)
    slots = torch.multinomial(laws.exp().float().reshape(-1, laws.shape[-1]), 1, generator=generator).view(*laws.shape[:3])
    logp = {'program': assignment_logp(program.skel_logp, program.slot_logp, used, skel, slots).float()}
    present = scene.presence > 0.5                                                                        # [B,K]
    attrs = scene.attrs.float()
    combo = torch.multinomial(attrs.reshape(-1, attrs.shape[-1]), N, replacement=True,
                              generator=generator).view(*attrs.shape[:2], N)                               # [B,K,N]
    logp['objects'] = (attrs.clamp_min(1e-30).log().gather(-1, combo) * present[..., None]).sum(1)
    parts = scene.parts.float()
    state = torch.multinomial(parts.reshape(-1, parts.shape[-1]), N, replacement=True,
                              generator=generator).view(*parts.shape[:3], N)                               # [B,K,P,N]
    logp['parts'] = (parts.clamp_min(1e-30).log().gather(-1, state) * present[..., None, None]).sum((1, 2))
    reads_parts = parts_reader(inventory).to(skel.device)
    one_hot = lambda index, size: torch.nn.functional.one_hot(index, size).to(attrs.dtype)
    flat = SceneBelief(scene.presence.repeat_interleave(N, 0),
                       one_hot(combo.permute(0, 2, 1).reshape(B * N, -1), attrs.shape[-1]),
                       scene.rel.repeat_interleave(N, 0),
                       one_hot(state.permute(0, 3, 1, 2).reshape(B * N, *parts.shape[1:3]), parts.shape[-1]))
    law = execute_programs(inventory.skeletons, skel.flatten(), slots.flatten(0, 1), flat.state(), flat.rel,
                           parts=flat.parts, part_space=model.part_space)
    answer = torch.where(law.mass.sum(-1) > 0, law.mass.argmax(-1), -1).view(B, N)

    def entropy(p):
        return -(p * p.clamp_min(1e-30).log()).sum(-1)
    best = program.skel_logp.argmax(-1)
    slot_laws = torch.where(used[best][..., None], candidate_laws(program.slot_logp, best[:, None])[:, 0], delta)
    universe = torch.zeros(parts.shape[:3], dtype=torch.bool, device=parts.device)
    shapes = object_shapes(attrs.argmax(-1))
    for b in range(B):
        if not reads_parts[best[b]]:
            continue
        for k in present[b].nonzero().flatten().tolist():
            universe[b, k, list(model.part_space.universe_of(shapes[b][k]))] = True
    entropies = {
        'skeleton': (entropy(program.skel_logp.exp().float()), torch.ones(B, device=attrs.device)),
        'slots': ((entropy(slot_laws.exp().float()) * used[best]).sum(-1), used[best].sum(-1).float()),
        'objects': ((entropy(attrs) * present).sum(-1), present.sum(-1).float()),
        'parts': ((entropy(parts) * universe).sum((1, 2)), universe.sum((1, 2)).float())}
    return (answer, {k: v.cpu() for k, v in logp.items()} | {'reads_parts': reads_parts[skel].cpu()},
            {k: (s.cpu(), c.cpu()) for k, (s, c) in entropies.items()})


def parts_reader(inventory):
    """[n_skeletons] bool: whether a skeleton has any node that reads object parts."""
    return torch.tensor([any(n.part_block is not None or n.part_of is not None or n.function in ('parts', 'owners')
                             or n.function.startswith(('query_p', 'filter_p')) for n in skeleton.nodes)
                         for skeleton in inventory.skeletons])


def object_shapes(combos):
    """Shape name of each object's argmax combo (shape is a point mass in the listing belief)."""
    from embedded_programs.superclevr.program.scene_belief import DEFAULT_SPACE

    shape = DEFAULT_SPACE.combo_attribute('shape')
    names = DEFAULT_SPACE.values('shape')
    return [[names[shape[int(c)]] for c in row] for row in combos.cpu()]


@torch.no_grad()
def export_superclevr(source, cfg, out):
    """Soft/Commit replay plus sampled joint argument assignments per question, both test splits."""
    from embedded_programs.evaluation.paper_study.backends import build_backend
    from embedded_programs.superclevr.data.dataset import ANSWER_VOCAB
    from embedded_programs.superclevr.program.program_inventory import candidate_laws

    summary = json.loads(Path(source['summary']).read_text())
    entry = evaluation_entry(summary, source['view'])
    checkpoint = source.get('checkpoint', entry['checkpoint']['path'])
    if file_digest(Path(checkpoint) / 'trainable.pt') != entry['weights_sha256']:
        raise ValueError('checkpoint weights changed')
    training = summary['training_config'] | {'device': cfg['device']}
    batch_size = summary['config'].get('eval_batch', training['eval_batch'])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(training['seed'])
    backend = build_backend(training)
    backend.restore(checkpoint)
    model = backend.model.eval()
    generator = torch.Generator(device=cfg['device']).manual_seed(cfg['seed'])
    manifest = json.loads(Path(training['manifest']).read_text())
    record = {'checkpoint': checkpoint, 'weights_sha256': entry['weights_sha256'], 'eval_batch': batch_size,
              'replay': {}, 'rows': 0}
    for split in source['splits']:
        rows = load_inputs(manifest, split)[:cfg.get('limit')]
        predictions, saved = [], {'ids': [], 'answers': [], 'logp': [], 'entropy': {}, 'commit_failure': {}}
        began = time.monotonic()
        for offset in range(0, len(rows), batch_size):
            batch = rows[offset:offset + batch_size]
            inputs = backend.inputs.batch(batch, backend.tokenizer, cfg['device'])
            output = model(**inputs, read_only=True)
            commit = model.commit(output)
            for mode, mass in (('soft', model.soft(output).mass), ('commit', commit.mass)):
                confidence, answer = mass.max(-1)
                for i, row in enumerate(batch):
                    predictions.append({'id': row['id'], 'readout': mode,
                        'pred': ANSWER_VOCAB[int(answer[i])] if mass[i].sum() > 0 else None,
                        'conf': float(confidence[i]), 'probs': mass[i].tolist(),
                        'confidence_kind': 'answer_mass_including_failure', 'missing_conf': False,
                        'truncated': False, **row['metadata']})
            skeleton = output['program'].skel_logp.argmax(-1)
            slots = candidate_laws(output['program'].slot_logp, skeleton[:, None])[:, 0].argmax(-1)
            for i, row in enumerate(batch):
                if commit.mass[i].sum() == 0:
                    saved['commit_failure'][row['id']] = commit_failure(model, output, i, skeleton[i], slots[i])
            answers, logp, entropies = superclevr_samples(model, output, cfg['samples'], generator)
            saved['ids'] += [r['id'] for r in batch]
            saved['answers'].append(answers.short().cpu())
            saved['logp'].append(logp)
            for name, (total, count) in entropies.items():
                saved['entropy'].setdefault(name, []).append(torch.stack([total, count], -1))
            if offset % (100 * batch_size) == 0:
                print(f"{source['name']} {split}: {offset + len(batch)}/{len(rows)} in {time.monotonic() - began:.0f}s", flush=True)
        (out / split).mkdir(exist_ok=True)
        archived = entry['splits'][split]['predictions']
        if cfg.get('limit'):  # smoke test on the first rows of the pool
            write_jsonl(out / split / 'replay.predictions.jsonl', predictions)
            archived_rows = {(r['id'], r['readout']): r for r in read_jsonl(archived['path'])}
            replay = compare_replay([archived_rows[r['id'], r['readout']] for r in predictions], predictions)
        else:
            replay = checked_replay(archived, predictions, cfg['confidence_tolerance'], out / split,
                                    cfg.get('record_drift', False))
        record['replay'][split] = replay
        torch.save({'ids': saved['ids'], 'answers': torch.cat(saved['answers']),
                    'logp': {k: torch.cat([x[k] for x in saved['logp']]) for k in saved['logp'][0]},
                    'entropy': {k: torch.cat(v) for k, v in saved['entropy'].items()},
                    'commit_failure': saved['commit_failure'], 'answer_vocab': list(ANSWER_VOCAB)},
                   out / split / 'samples.pt')
        record['rows'] += len(rows)
        record[f'{split}_seconds'] = time.monotonic() - began
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--splits', nargs='*', help='run only these Super-CLEVR splits (to spread one source over GPUs)')
    parser.add_argument('--device', help='overrides the config device for this invocation')
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()) | ({'device': args.device} if args.device else {})
    torch.set_num_threads(cfg['cpu_threads'])
    for source in cfg['sources']:
        if args.only and source['name'] not in args.only:
            continue
        out = Path(cfg['output_dir']) / source['name']
        out.mkdir(parents=True, exist_ok=True)
        began = time.monotonic()
        print(f"exporting {source['name']}", flush=True)
        if args.splits:
            source = source | {'splits': args.splits}
        record = EXPORTERS[source['task']](source, cfg | source.get('overrides', {}), out)
        record |= {'source': source, 'config': str(args.config), 'config_sha256': file_digest(args.config),
                   'seconds': time.monotonic() - began}
        name = 'export.json' if not args.splits else f"export.{'.'.join(args.splits)}.json"
        (out / name).write_text(json.dumps(record | {'device': cfg['device']}, indent=1) + '\n')
        print(f"{source['name']}: {record['rows']} rows in {record['seconds']:.0f}s, replay {record['replay']}", flush=True)


EXPORTERS = {'clutrr': export_clutrr, 'cub': export_cub, 'superclevr': export_superclevr}

if __name__ == '__main__':
    main()

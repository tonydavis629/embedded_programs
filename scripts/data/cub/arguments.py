"""Freeze CUB human argument targets and replay the original SPACE image order."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

import torch

from embedded_programs.cub.arguments import training_targets
from embedded_programs.evaluation.paper_study.data import digest, file_digest, load_inputs, write_jsonl
from embedded_programs.cub.program import BirdIdentifier, load_bird_db
from embedded_programs.cub.reader import AttributeReadHead


def reconstruct_orders(source, db, rows):
    """Replay CPU initialization and epoch permutations; verify every archived hash.

    The original reader has no dropout, and all training tensor work is on GPU.
    Only head initialization and torch.randperm consume the CPU RNG between epochs.
    """
    cfg = source['config']
    tool = BirdIdentifier(db, rule=cfg['rule'])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg['seed'])
        AttributeReadHead(n_cats=tool.n_cats, n_values=tool.n_values, value_mask=tool.value_mask,
            hidden=2560, dim=cfg['dim'], n_layers=cfg['layers'])
        orders = [torch.randperm(len(rows)).tolist() for _ in source['history']]
    for order, epoch in zip(orders, source['history'], strict=True):
        if digest([rows[i]['id'] for i in order]) != epoch['ordered_image_ids_sha256']:
            raise ValueError(f"SPACE epoch {epoch['epoch']} order could not be reconstructed")
    return orders


def run(cfg):
    original = json.loads(Path(cfg['manifest']).read_text())
    source = json.loads(Path(cfg['space_summary']).read_text())
    if source['manifest_sha256'] != file_digest(cfg['manifest']):
        raise ValueError('SPACE used a different image manifest')
    rows = load_inputs(original, 'train')
    if len(rows) != 5395:
        raise ValueError('the original full CUB training pool must be preserved')
    db = load_bird_db(Path(cfg['database_root']))
    targets = training_targets(rows, db, cfg['annotations'], min_certainty=cfg['min_certainty'])
    orders = reconstruct_orders(source, db, rows)
    out = Path(cfg['output_dir'])
    if (out / 'cub/manifest.json').exists():
        raise ValueError('argument pool already frozen')
    out.mkdir(parents=True, exist_ok=True)
    args = write_jsonl(out / 'cub/train.arguments.jsonl', targets)
    order_path = out / 'example_order.json'
    order_path.write_text(json.dumps(orders) + '\n')
    database = [{'path': str(Path(cfg['database_root']) / name),
                 'sha256': file_digest(Path(cfg['database_root']) / name)} for name in
                ('attributes/attributes.txt', 'attributes/class_attribute_labels_continuous.txt', 'classes.txt')]
    manifest = original | {'provenance': original['provenance'] | {
        'argument_config': cfg, 'original_manifest_sha256': file_digest(cfg['manifest']),
        'annotation_source_sha256': file_digest(cfg['annotations']),
        'argument_supervision': 'image-level human positives with certainty >= 3; zero means unknown',
        'unknown_policy': 'keep every image; never impute attributes from species labels',
        'database_identity': database}}
    manifest['splits']['train'].update(arguments=args, argument_targets_available=len(targets))
    (out / 'cub/manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    result = {'config': cfg, 'status': 'complete', 'source_sha256': file_digest(__file__),
        'space_summary_sha256': file_digest(cfg['space_summary']),
        'manifest': str(out / 'cub/manifest.json'), 'database_identity': database,
        'example_order': {'path': str(order_path), 'sha256': file_digest(order_path)},
        'n_images': len(rows), 'complete_arguments': sum(r['known_categories'] == 28 for r in targets),
        'all_unknown': sum(r['known_categories'] == 0 for r in targets),
        'matched_epoch_order': len(orders),
        'selected_presentations': source['best_checkpoint']['presentations'],
        'full_presentations': source['presentations'],
        'selection_caveat': 'SPACE selected epoch 28 by development accuracy after 40 epochs; baseline prefixes 28/40 are prescribed, not score-selected. Equal data/order does not imply equal selection or compute.',
        'tool_caveat': 'Same loglik species database, with explicit category masks for text unknowns; SPACE uses all 28 categories.',
        'supervision': 'SFT direct human attribute arguments; GRPO answer rewards only; SPACE no program supervision'}
    (out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('n_images', 'complete_arguments', 'all_unknown',
        'matched_epoch_order', 'selected_presentations', 'full_presentations')}))


if __name__ == '__main__':
    path = Path(sys.argv[1]).resolve()
    run(json.loads(path.read_text()) | {'config_path': str(path)})

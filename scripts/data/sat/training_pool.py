"""Freeze SAT baselines on SPACE's audited eligible pool and three-epoch order."""
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from embedded_programs.evaluation.paper_study.data import digest, file_digest, read_jsonl, write_task
from embedded_programs.sat.reader.scratchpad import (
    parse_readable_atoms, render_sat_coord_program,
)
from scripts.data.sat.readout_pool import public


def training_rows(source, eligible):
    """Render coordinate supervision only for the original reader's training IDs."""
    by_id = {r['id']: r for r in source}
    rows = []
    for item in eligible:
        row = by_id[item['id']]
        inputs = public(row)
        if len(parse_readable_atoms(row['raw']['readable'])) != len(inputs['conditions']) or not inputs['conditions']:
            raise ValueError('training argument count differs from public conditions')
        count = len(inputs['conditions'])
        rows.append({'id': row['id'], 'input': inputs, 'answer': row['satisfiable'],
            'arguments': {'tool_target': render_sat_coord_program(row)},
            'metadata': {'group': 'sat:' + digest(inputs), 'condition_count': count,
                'length_bucket': 'short' if count <= 12 else 'medium' if count <= 35 else 'long'}})
    return rows


def epoch_orders(metadata, *, seed, epochs, batch_size):
    """Reconstruct the original trainer's length-sorted, bucket-shuffled order."""
    ordered = sorted(range(len(metadata)), key=lambda i: metadata[i]['tokens'])
    bucket_size = max(batch_size, batch_size * 32)
    rng = random.Random(seed)
    result = []
    for _ in range(epochs):
        buckets = [ordered[i:i + bucket_size] for i in range(0, len(ordered), bucket_size)]
        rng.shuffle(buckets)
        result.append([i for bucket in buckets for i in bucket])
    return result


def verified(source):
    assert file_digest(source['path']) == source['sha256'], source['path']
    return Path(source['path'])


def prepare(cfg):
    from transformers import AutoTokenizer
    from embedded_programs.evaluation.paper_study.backends import text_body, text_instruction
    from embedded_programs.core.lm_family import chat_prompt

    out = Path(cfg['output_dir'])
    assert not (out / 'summary.json').exists(), 'training pool already frozen'
    audit = json.loads(verified(cfg['eligibility']).read_text())
    readout = json.loads(verified(cfg['readout_manifest']).read_text())
    heldout = {}
    for split in ('validation', 'test'):
        info = readout['splits'][split]
        inputs = read_jsonl(verified(info['inputs']))
        # This data boundary copies existing keys to sidecars; it never evaluates.
        answers = {r['id']: r['answer'] for r in read_jsonl(verified(info['answers']))}
        heldout[split] = [r | {'answer': answers[r['id']], 'arguments': {}} for r in inputs]
    summary = {'config': cfg, 'source_sha256': file_digest(__file__), 'families': {}}
    for family, evidence in audit['families'].items():
        original = evidence['training_config']
        assert file_digest(original['train_data']) == evidence['training_data_sha256']
        eligible = read_jsonl(verified(evidence['eligible']))
        train = training_rows(read_jsonl(original['train_data']), eligible)
        assert digest([r['id'] for r in train]) == evidence['ordered_training_ids_sha256']
        orders = epoch_orders(eligible, seed=original['seed'], epochs=original['epochs'], batch_size=original['batch_size'])
        directory = out / family
        directory.mkdir(parents=True, exist_ok=True)
        order_path = directory / 'example_order.json'
        order_path.write_text(json.dumps({'training_ids_sha256': digest([r['id'] for r in train]), 'epochs': orders}) + '\n')
        order_source = {'path': str(order_path), 'sha256': file_digest(order_path)}
        provenance = {'config': cfg, 'space_training_config': original,
            'eligibility': cfg['eligibility'], 'example_order': order_source,
            'training_allocation_presentations': len(train) * original['epochs'],
            'space_selected_checkpoint_presentations': evidence['selected_checkpoint_presentations'],
            'checkpoint_comparison': 'Equal complete training allocation, with original SPACE development selection retained. Selected weight exposure may differ; Qwen SPACE selected step is unrecorded.',
            'argument_supervision': 'Coordinate clauses from training raw.readable, the same source as SPACE extraction targets.',
            'evaluation_programs_exported': False, 'readout_manifest': cfg['readout_manifest']}
        manifest = write_task(directory, 'sat', {'train': train, **heldout}, provenance)
        # Verify that held-out public rows and keys are byte-identical to the live SPACE pool.
        for split in heldout:
            for key in ('inputs', 'answers'):
                assert manifest['splits'][split][key]['sha256'] == readout['splits'][split][key]['sha256']
        tokenizer = AutoTokenizer.from_pretrained(original['base_model_name_or_path'], local_files_only=True)
        targets = [r['arguments']['tool_target'] for r in train]
        lengths = [len(ids) for ids in tokenizer(targets, add_special_tokens=False)['input_ids']]
        prompt_max = {}
        for split, rows in {'train': train, **heldout}.items():
            prompts = [chat_prompt(tokenizer, text_instruction('sat'), text_body('sat', r), thinking=False)
                       + cfg['response_prefix'] for r in rows]
            prompt_max[split] = max(map(len, tokenizer(prompts, add_special_tokens=False)['input_ids']))
        result = {'manifest': {'path': str(directory / 'sat/manifest.json'),
                              'sha256': file_digest(directory / 'sat/manifest.json')},
            'example_order': order_source, 'counts': {s: v['n'] for s, v in manifest['splits'].items()},
            'training_allocation_presentations': len(train) * original['epochs'],
            'max_training_target_tokens': max(lengths), 'mean_training_target_tokens': sum(lengths) / len(lengths),
            'max_prompt_tokens': prompt_max, 'max_training_conditions': max(r['metadata']['condition_count'] for r in train),
            'space_selected_checkpoint_presentations': evidence['selected_checkpoint_presentations']}
        summary['families'][family] = result
        print(json.dumps({family: result}), flush=True)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    path = Path(sys.argv[1]).resolve()
    prepare(json.loads(path.read_text()) | {'config_path': str(path)})

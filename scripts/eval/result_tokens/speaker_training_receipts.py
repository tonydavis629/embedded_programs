"""Derive selected-speaker lineages from actual optimizer histories, without retraining."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from embedded_programs.evaluation.paper_study.data import file_digest
from scripts.eval.result_tokens.adherence import adherence_metrics


def new_history(summary, parent=None):
    """Exclude copied ancestor history and reject an inconsistent continuation."""
    previous = parent['history'] if parent else []
    if summary.get('resumed_updates', len(previous)) != len(previous) or summary['history'][:len(previous)] != previous:
        raise ValueError('inherited history does not match the parent checkpoint')
    return summary['history'][len(previous):]


def artifact(path):
    p = Path(path)
    return {'path': str(p), 'sha256': file_digest(p)}


def lineage(directory, reader_sha, cfg):
    directory = Path(directory); summary = json.loads((directory/'summary.json').read_text()); c = summary['config']
    parent_dir = c.get('resume_from'); parent = json.loads((Path(parent_dir)/'summary.json').read_text()) if parent_dir else None
    ancestors = lineage(parent_dir, reader_sha, cfg) if parent_dir else []
    records = new_history(summary, parent)
    entry = c['entry']; reader = artifact(entry.get('checkpoint') or entry['feature_checkpoint'])
    if reader['sha256'] != reader_sha:
        raise ValueError(f'lineage changes the Table 1 reader: {directory}')
    launcher = directory/'launcher.json'; launch = json.loads(launcher.read_text()) if launcher.exists() else {}
    log = launch.get('log', '')
    if '_b200_r' in directory.name:
        host, evidence = 'B200', str(Path(cfg['output_dir'])/'returned'/f"{entry['task']}_gemma/return.json")
    elif 'queue_' in log:
        host, evidence = 'H100', str(launcher)
    else:
        host = cfg.get('historical_hardware', {}).get(directory.name, 'historical host unrecorded (device only)')
        evidence = cfg.get('historical_hardware_evidence', 'saved receipt has no host identity')
    stages = []
    for stage in dict.fromkeys(r['stage'] for r in records):
        rows = [r for r in records if r['stage'] == stage]
        stages.append({'stage': stage, 'updates': len(rows), 'observed_kinds': dict(Counter(r['kind'] for r in rows))})
    numeric = entry['task'] == 'gsm8k'; replay = c.get('result_replay_fraction', 0.)
    before, after = (summary[k]['perplexity'] for k in ('before_general', 'after_readback_general'))
    threshold = c['threshold']
    row = {'run': str(directory), 'summary': artifact(directory/'summary.json'), 'speaker': artifact(directory/'readback.pt'),
           'config': c, 'reader': reader, 'starting_point': artifact(Path(parent_dir)/'readback.pt') if parent_dir else 'fresh bridge and speaker LoRA on the fixed reader',
           'parent_run': parent_dir, 'hardware': host, 'hardware_evidence': evidence, 'device': c['device'],
           'new_updates': len(records), 'cumulative_updates': len(summary['history']), 'stages': stages,
           'task_batch': c['task_batch'], 'task_micro_batch': c.get('task_micro_batch', c['task_batch']), 'language_batch': c['language_batch'],
           'sampling': {'answer_balanced_prompt_sampling': c.get('balance_answers', False), 'independent_result_probability': replay,
                        'ambiguous_replay_probability': c.get('ambiguous_replay_fraction', .5) if c.get('ambiguous_replay') and not numeric else 0.,
                        'categorical_smoothing': c.get('result_replay_smoothing', .3) if not numeric and replay else None,
                        'competitor_groups': c.get('result_replay_groups'), 'normalize_result': c.get('normalize_result', False),
                        'numeric_features': 'signed exact mantissa/exponent digit features plus validity bit' if numeric else None,
                        'numeric_replay': c.get('numeric_replay', {'exponent_values': [-2,-1,0,1,2,3], 'exponent_weights': [4,4,60,20,10,2]}) if numeric and replay else None},
           'recovery': {'threshold': threshold, 'before_ppl': before, 'after_readback_ppl': after,
                        'threshold_fired': max(before, after)>threshold, 'minimum_rounds': c.get('minimum_recovery_rounds',0),
                        'mixed_updates': sum(s['updates'] for s in stages if s['stage'].startswith('mixed_recovery')),
                        'pretraining_updates': sum(r['kind']=='pretraining' for r in records),
                        'round_ppl': [r['perplexity'] for r in summary['recovery_rounds']]}}
    return ancestors + [row]


def run(cfg):
    master = json.loads(Path(cfg['master_config']).read_text()); rows=[]
    for cell in master['cells']:
        selection = json.loads(Path(cell['selection_artifact']).read_text())
        chain = lineage(selection['run'], cell['reader_artifact']['sha256'], cfg)
        assert chain[-1]['speaker']['sha256'] == selection['speaker_sha256']
        val = next(r for r in json.loads(Path(selection['validation_artifact']).read_text())['results'] if r['run']==selection['run'])
        totals = {'readback_updates': sum(s['updates'] for r in chain for s in r['stages'] if s['stage']=='readback_training'),
                  'mixed_updates': sum(r['recovery']['mixed_updates'] for r in chain),
                  'pretraining_updates': sum(r['recovery']['pretraining_updates'] for r in chain),
                  'cumulative_updates': sum(r['new_updates'] for r in chain)}
        assert totals['cumulative_updates'] == chain[-1]['cumulative_updates']
        rows.append({'task':cell['task'], 'backbone':cell['backbone'], 'reader':cell['reader_artifact'],
                     'selection_artifact':artifact(cell['selection_artifact']), 'selection':selection,
                     'selection_rule':'maximum emitted-result validation adherence; stable first-candidate tie; no test selection',
                     'validation':adherence_metrics(val['records'],cell['task']), 'totals':totals, 'lineage':chain})
    out=Path(cfg['training_receipts_dir']); report={'config':cfg,'cells':rows,
        'counting':'Each continuation history contains its ancestors; only the new suffix is counted at each node. Mixed counts include both language and task/result updates.'}
    (out/'speaker_training_receipts.json').write_text(json.dumps(report,indent=2)+'\n')
    md=['# Selected-speaker training receipts','',f"Config: `{cfg['config_path']}`.",'',report['counting'],'',
        'All lineage reader files were SHA256-verified against the selected Table 1 reader. Rejected candidate branches are not part of cumulative training. All learning is bridge/new speaker LoRA only; pretrained parameters and task readers remain frozen.','',
        '| Cell | Readback | Mixed (language subset) | Cumulative | Validation matches / emitted; n | Hardware lineage |',
        '|---|---:|---:|---:|---|---|']
    for row in rows:
        t=row['totals'];v=row['validation'];md.append(f"| {row['task']}/{row['backbone']} | {t['readback_updates']} | {t['mixed_updates']} ({t['pretraining_updates']}) | {t['cumulative_updates']} | {round(v['agreement']*v['n_with_token'])}/{v['n_with_token']}; {v['n']} | "+' → '.join(r['hardware'] for r in row['lineage'])+' |')
    md += ['', '## Shared recipes', '',
        'Every selected Gemma lineage has exactly one 200-update mixed-recovery block (100 language + 100 task/result updates), triggered by development PPL >30. No selected Qwen lineage requires recovery. The old 1,600-update CUB/E2B recovery path is not an ancestor of the selected E4B speaker.',
        'New categorical task steps use answer-balanced prompt sampling and an independently uniform chosen answer on every step; ordinary synthetic laws mix one-hot and uniform noise, while ambiguous laws give the chosen answer a unique lead over up to six random competitors. Ambiguous replay is 50% unless a stage below specifies 80%; grouped competitors are absent from all selected lineages. This is configured probability, not an observed count: histories log result replay without logging the ambiguous coin flip.',
        'Numeric replay independently samples exact signed numbers (1–6 mantissa digits; 10% negative, 5% forced zero) and uses the program’s tensor numeric features. Default exponent support is −2…3; the final Gemma continuation uses −4…8 with the weights saved below. During mixed recovery, even zero-based updates are language and odd updates use the same stage-specific task/result recipe.','']
    for row in rows:
        md += [f"## {row['task']}/{row['backbone']}",'',f"Reader SHA256: `{row['reader']['sha256']}`. Selected speaker SHA256: `{row['selection']['speaker_sha256']}`.",f"Selection: {row['selection_rule']}; validation artifact `{row['selection']['validation_artifact']}` (SHA256 `{row['selection']['validation_sha256']}`).",'']
        for i,r in enumerate(row['lineage'],1):
            md += [f"### Stage lineage {i}: `{Path(r['run']).name}`",'',f"Start: {json.dumps(r['starting_point'])}. Hardware: {r['hardware']}, {r['device']}; evidence `{r['hardware_evidence']}`.",
                f"Config: `{r['config'].get('config_path','embedded in summary')}`; summary `{r['summary']['path']}` (SHA256 `{r['summary']['sha256']}`); output speaker SHA256 `{r['speaker']['sha256']}`.",
                f"New updates: {r['new_updates']}; cumulative: {r['cumulative_updates']}. Task batch/microbatch: {r['task_batch']}/{r['task_micro_batch']}; language batch: {r['language_batch']}.",
                '```json',json.dumps({'stages':r['stages'],'sampling':r['sampling'],'recovery':r['recovery']},indent=2),'```','']
    (out/'speaker_training_receipts.md').write_text('\n'.join(md)+'\n')
    print(json.dumps({'cells':len(rows),'output':str(out/'speaker_training_receipts.md')}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('config',type=Path);a=p.parse_args()
    run(json.loads(a.config.read_text())|{'config_path':str(a.config.resolve())})

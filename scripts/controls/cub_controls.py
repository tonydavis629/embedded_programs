"""R1/R2 controls: direct species heads and perturbed CUB class tables.

Reuse the frozen feature caches, SPACE attention pooling, epoch trainer, scoring
boundary, and exact 40-epoch exposure. No original training artifacts are changed.
"""
import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from torch import nn

from embedded_programs.cub.readout import CubReadout
from embedded_programs.evaluation.paper_study.data import (
    digest, file_digest, load_inputs, read_jsonl, training_labels)
from embedded_programs.cub.program import BirdIdentifier, load_bird_db
from embedded_programs.cub.reader import AttributeReadHead
from scripts.controls.common import atomic_json, append_result, paired_accuracy
from scripts.controls.cub_frozen_reader import train_epoch, save_checkpoint, evaluate


def altered_table(table,variant,*,seed):
    """Perturb public class metadata, independently of examples and answer labels."""
    generator=torch.Generator().manual_seed(seed)
    if variant=='row_shuffle':
        order=torch.randperm(len(table),generator=generator)
        return table[order].clone(),{'permutation':order.tolist()}
    if variant=='random_binary':
        count=(table>0).sum(1)
        result=torch.zeros_like(table)
        for i,n in enumerate(count.tolist()):
            result[i,torch.randperm(table.shape[1],generator=generator)[:n]]=100.
        return result,{'row_nonzero_counts':count.tolist(),'binary_values':[0.,100.],
                       'sparsity_definition':'nonzero entries of the original 200 x 312 percentage table'}
    raise ValueError(variant)


class SpeciesReadHead(AttributeReadHead):
    """Same trainable SPACE pooling; replace attribute outputs with a species map.

The linear/MLP designation describes the classifier after the shared 28-query
attention pool. Pooling is trained from scratch, not inherited from a SPACE run.
"""
    def __init__(self,*,classes,classifier,**kwargs):
        super().__init__(**kwargs)
        del self.out,self.out_bias
        width=self.n_cats*self.dim
        self.classifier=(nn.Linear(width,classes) if classifier=='linear' else
                         nn.Sequential(nn.Linear(width,self.dim),nn.GELU(),nn.Linear(self.dim,classes)))

    def posterior(self,hidden,mask,temperature=1.):
        context,_=self._cross_attend(hidden,mask)
        for layer in self.layers:
            context=layer(context)
        logits=self.classifier(self.out_norm(context).flatten(1))/temperature
        return logits.softmax(-1)[:,None]


class SpeciesLogScores(nn.Module):
    """Identity species interface for the canonical expected-score CE trainer."""
    def forward(self,posterior):
        return posterior[:,0].clamp_min(1e-30).log()

    def commit(self,posterior):
        # Direct classification has no latent attribute assignment to commit.
        return posterior


def load_features(cfg):
    manifest=json.loads(Path(cfg['manifest']).read_text())
    features=json.loads(Path(cfg['feature_summary']).read_text())
    assert features['status']=='complete'
    assert features['manifest_sha256']==file_digest(cfg['manifest'])
    assert features['config']['vlm']==cfg['vlm'] and features['config']['read_layer']==cfg['read_layer']
    pools={s:load_inputs(manifest,s) for s in ['train','validation','test']}
    caches={}
    for split,rows in pools.items():
        entry=features['features'][split]
        assert file_digest(entry['path'])==entry['sha256']
        cache=torch.load(entry['path'],map_location='cpu',mmap=True,weights_only=True)
        assert set(cache)=={'hidden','mask','image_ids'}
        assert cache['image_ids'].tolist()==[r['input']['image_id'] for r in rows]
        caches[split]=cache
    return manifest,features,pools,caches


def run(cfg):
    start=time.monotonic()
    out=Path(cfg['output_dir'])
    assert not (out/'run.json').exists(),'Preserve earlier runs; use a new config/output.'
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(cfg['cpu_threads'])
    torch.manual_seed(cfg['seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    manifest,features,pools,caches=load_features(cfg)
    db=load_bird_db(Path(cfg['database_root']))
    evidence={}
    if cfg['kind']=='table':
        attr,evidence=altered_table(db.attr,cfg['variant'],seed=cfg['table_seed'])
        db=replace(db,attr=attr)
    original_tool=BirdIdentifier(db,rule=cfg['rule']).to(cfg['device'])
    kwargs=dict(n_cats=original_tool.n_cats,n_values=original_tool.n_values,
                value_mask=original_tool.value_mask,hidden=caches['train']['hidden'].shape[-1],
                dim=cfg['dim'],n_layers=cfg['layers'])
    if cfg['kind']=='direct':
        head=SpeciesReadHead(classes=db.n_classes,classifier=cfg['variant'],**kwargs).to(cfg['device'])
        tool=SpeciesLogScores().to(cfg['device'])
    else:
        head=AttributeReadHead(**kwargs).to(cfg['device'])
        tool=original_tool
    torch.save({'percentages':db.attr,'tool':original_tool.state_dict(),'evidence':evidence},out/'table.pt')
    labels=training_labels(manifest,programs=False)
    y=torch.tensor([labels[r['id']]['answer'] for r in pools['train']])
    h,m=caches['train']['hidden'],caches['train']['mask']
    with torch.no_grad():
        scores=tool(head.posterior(h[:cfg['batch_size']].to(cfg['device']).float(),
                                  m[:cfg['batch_size']].to(cfg['device']).float(),cfg['temperature']))
        scale=nn.Parameter(1./scores.std().clamp(min=1e-6))
    optimizer=torch.optim.AdamW([{'params':head.parameters()},{'params':[scale],'lr':.01}],
                               lr=cfg['lr'],weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.OneCycleLR(optimizer,max_lr=[cfg['lr'],.01],
        total_steps=cfg['epochs']*math.ceil(len(h)/cfg['batch_size']),pct_start=.1)
    state={'config':cfg,'status':'training','presentations':0,'updates':0,'history':[],
           'table_evidence':evidence,'table_sha256':file_digest(out/'table.pt'),
           'feature_summary_sha256':file_digest(cfg['feature_summary']),
           'manifest_sha256':file_digest(cfg['manifest']),'trainable_parameters':sum(p.numel() for p in head.parameters())+1,
           'selection':'fixed final epoch 40, matching Table 1; development scores are diagnostics only',
           'source_sha256':{str(p):file_digest(p) for p in [Path(__file__),Path('scripts/controls/cub_frozen_reader.py')]}}
    atomic_json(out/'run.json',state)
    for epoch in range(1,cfg['epochs']+1):
        trained=train_epoch(head,tool,scale,optimizer,scheduler,h,m,y,cfg)
        order=trained.pop('order')
        trained['order_sha256']=digest([pools['train'][i]['id'] for i in order])
        state['presentations']+=trained['presentations']
        state['updates']+=trained['updates']
        # Each independent run is only a few minutes; epoch metrics are persisted,
        # and the fixed final weights suffice for replay without 40 large copies.
        checkpoint=(save_checkpoint(out/'checkpoints',head,scale,cfg,epoch=epoch,presentations=state['presentations'])
                    if epoch==cfg['epochs'] else None)
        reader=CubReadout(head,tool,scale,temperature=cfg['temperature'])
        validation=evaluate(reader,caches['validation'],pools['validation'],cfg=cfg,
            manifest=manifest,split='validation',directory=out/f'epoch_{epoch:03d}')
        state['history'].append({'epoch':epoch,**trained,'checkpoint':checkpoint,'validation':validation})
        atomic_json(out/'run.json',state)
        print(json.dumps({'epoch':epoch,'loss':trained['loss'],'gradient_norm':trained['gradient_norm'],
                          'validation_acc':validation['metrics']['soft']['acc']}),flush=True)
    assert state['presentations']==cfg['expected_presentations']
    reader=CubReadout(head,tool,scale,temperature=cfg['temperature'])
    state['test']=evaluate(reader,caches['test'],pools['test'],cfg=cfg,manifest=manifest,split='test',directory=out/'final')
    scored=read_jsonl(state['test']['scored']['path'])
    reference_summary=json.loads(Path(cfg['space_reference']).read_text())
    ref_entry=reference_summary['test']['scored']
    assert file_digest(ref_entry['path'])==ref_entry['sha256']
    reference=[r for r in read_jsonl(ref_entry['path']) if r['readout']=='soft']
    state['comparisons']={mode:paired_accuracy([r for r in scored if r['readout']==mode],reference,cfg)
                          for mode in (['soft'] if cfg['kind']=='direct' else ['soft','commit'])}
    state.update(status='complete',seconds=time.monotonic()-start)
    atomic_json(out/'summary.json',state)
    lines=[]
    for mode,result in state['comparisons'].items():
        ci=result['delta_vs_space_soft']
        lines.append(f"{cfg['backbone']} {cfg['variant']} {mode}: {100*result['accuracy']:.2f}% "
                     f"vs SPACE Soft {100*result['reference_accuracy']:.2f}%; paired delta "
                     f"{100*ci['mean']:+.2f} pp, 95% CI [{100*ci['low']:+.2f}, {100*ci['high']:+.2f}] pp (n={result['n']}).")
    lines.append(f"{state['presentations']} presentations, {state['updates']} updates, {state['seconds']:.1f} seconds; fixed epoch {cfg['epochs']}.")
    if cfg['kind']=='direct':
        lines.append('Linear/MLP refers to the species classifier after SPACE’s identical trainable attention pooling; all pooling/head weights are fresh, and the frozen backbone/features and splits are unchanged.')
    append_result(cfg,' '.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path)
    args=parser.parse_args()
    cfg=json.loads(args.config.read_text())|{'config_path':str(args.config.resolve())}
    try:
        run(cfg)
    except BaseException as exc:
        atomic_json(Path(cfg['output_dir'])/'failure.json',{'config':cfg,'type':type(exc).__name__,'error':str(exc)})
        raise

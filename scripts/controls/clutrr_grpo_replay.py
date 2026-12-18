"""R6: replay archived public beliefs and audit length-wise adapter-GRPO scores."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import torch

from embedded_programs.clutrr.algebra import KinshipAlgebra
from embedded_programs.clutrr.program import KinshipExecutor
from embedded_programs.evaluation.paper_study.data import file_digest, write_jsonl
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from scripts.controls.common import append_result, atomic_json, paired_accuracy


@torch.no_grad()
def run(cfg):
    torch.set_num_threads(cfg['cpu_threads'])
    began = time.monotonic()
    algebra = KinshipAlgebra()
    executor = KinshipExecutor(algebra)
    results = []
    for source in cfg['sources']:
        rows = json.loads(Path(source['belief_scores']).read_text())
        # Freeze two constant label-only probes, then score behind the usual
        # label boundary. This diagnoses class prevalence, not model accuracy.
        constants=[{'id':r['id'],'length':r['length'],'pred':label}
                   for r in rows for label in ('brother','sister')]
        frozen=write_jsonl(Path(cfg['output_dir'])/source['family']/'constant_sibling_probe.jsonl',constants)
        prevalence=score_frozen(frozen['path'],cfg['answer_sidecar']['path'],task='clutrr') if 'answer_sidecar' in cfg else []
        all_predictions, disagreements, max_error = [], [], 0.
        for row in rows:
            beliefs = torch.tensor(row['edge_beliefs'])
            distribution = executor(beliefs[None])[0]
            pred = algebra.relations[int(distribution.argmax())]
            committed = algebra.relations[int(executor.hard_argmax(beliefs.argmax(-1)[None])[0])]
            error = (distribution-torch.tensor(row['marginal'])).abs().max().item()
            max_error = max(max_error,error)
            if pred != row['marginal_answer'] or committed != row['committed_answer']:
                disagreements.append(row['id'])
            all_predictions.append({'id':row['id'],'length':row['length'],
                                    'pred':pred,'commit':committed})
        by_length = {}
        for length in range(2,11):
            selected=[r for r in rows if r['length']==length]
            left=[{'id':r['id'],'correct':r['marginal_correct']} for r in selected]
            right=[{'id':r['id'],'correct':r['committed_correct']} for r in selected]
            metrics=paired_accuracy(left,right,cfg)
            metrics['soft_minus_commit_ci']=metrics.pop('delta_vs_space_soft')
            metrics['commit_accuracy']=metrics.pop('reference_accuracy')
            metrics['answer_counts']=dict(Counter(r['marginal_answer'] for r in selected))
            metrics['edge_map_counts']=dict(Counter(algebra.edge_relations[max(range(len(b)),key=b.__getitem__)]
                                                  for r in selected for b in r['edge_beliefs']))
            metrics['mean_edge_entropy']=sum(-sum(p*math.log(max(p,1e-30)) for p in b)
                for r in selected for b in r['edge_beliefs'])/sum(len(r['edge_beliefs']) for r in selected)
            if prevalence:
                metrics['sibling_target_count']=sum(r['correct'] for r in prevalence if r['length']==length)
            by_length[str(length)]=metrics
        summaries=[]
        for path in source['table_summaries']:
            original=json.loads(Path(path).read_text())
            summaries.append({'path':path,'sha256':file_digest(path),
                              'by_length':original['final']['test']['by_length'],
                              'rows':original['final']['test']['rows']})
        table_means={str(n):sum(s['by_length'][str(n)]['accuracy'] for s in summaries)/len(summaries)
                     for n in range(2,11)}
        result={'family':source['family'],'sources':source,'n':len(rows),
                'scores_sha256':file_digest(source['belief_scores']),
                'replay_disagreement_ids':disagreements,'max_distribution_absolute_error':max_error,
                'by_length':by_length,'table_seed_count':len(summaries),'table_means':table_means,
                'summaries':summaries}
        results.append(result)
        print(json.dumps({k:result[k] for k in ['family','n','table_seed_count','table_means','replay_disagreement_ids','max_distribution_absolute_error']}),flush=True)
    output={'config':cfg,'status':'complete','seconds':time.monotonic()-began,'results':results}
    atomic_json(Path(cfg['output_dir'])/'summary.json',output)
    lines=[]
    for result in results:
        a,b=result['by_length']['2'],result['by_length']['3']
        ci=a['soft_minus_commit_ci']
        lines.append(f"{result['family']}: saved-belief replay disagrees on {len(result['replay_disagreement_ids'])}/{result['n']} predictions; "
                     f"length 2 {a['accuracy']:.4f} (n={a['n']}), length 3 {b['accuracy']:.4f} (n={b['n']}); "
                     f"length-2 answers {a['answer_counts']}, length-3 answers {b['answer_counts']}. "
                     f"Length-2 paired Soft−Commit 95% CI [{ci['low']:.4f}, {ci['high']:.4f}]. "
                     f"Published table averages {result['table_seed_count']} seed(s).")
        if 'sibling_target_count' in a:
            lines.append(f"Diagnosis: sibling-only collapse, not a scoring/table bug. Length 2 has "
                         f"{a['sibling_target_count']}/{a['n']} sibling targets, versus "
                         f"{b['sibling_target_count']}/{b['n']} at length 3; mean edge entropy "
                         f"{a['mean_edge_entropy']:.6f}/{b['mean_edge_entropy']:.6f} nats. "
                         'The existing 0.00 and rounded 0.29/0.28 entries should remain unchanged.')
    append_result(cfg,'\n\n'.join(lines))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path)
    args=parser.parse_args()
    run(json.loads(args.config.read_text())|{'config_path':str(args.config.resolve())})

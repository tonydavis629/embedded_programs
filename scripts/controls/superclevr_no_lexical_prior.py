"""R9: a process-local ablation of fixed lexical pointer priors, with arity masking.

Shared training/evaluation code remains immutable for the seed jobs. The ablated
head retains learned query/key and value corrections, but has no frozen lexical
cosine contribution, type/mention pointer penalty, postfix bias, or synonym file.
Canonical DSL value names still define the existing skeleton-arity mask.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from embedded_programs.superclevr.reader.heads import LexicalProgramHead
from embedded_programs.superclevr import space as superclevr_space
from embedded_programs.evaluation.paper_study.data import file_digest,read_jsonl
from scripts.controls.common import atomic_json,append_result,paired_accuracy


class NoFixedLexicalPrior(LexicalProgramHead):
    """Zero only the fixed scores; the learned pointer/value paths can still train."""
    def __init__(self,**kwargs):
        super().__init__(**(kwargs|{'temperature':0.,'postfix_prior':0.,'lexicon':None}))


def install_ablation():
    superclevr_space.LexicalProgramHead=NoFixedLexicalPrior
    # The factory normally reads a hash-pinned synonym manifest. This ablation
    # supplies no manifest and never opens that file.
    superclevr_space.load_public_lexicon=lambda path: {}


def run(cfg):
    out=Path(cfg['output_dir'])
    if datetime.now(timezone.utc)>=datetime.fromisoformat(cfg['latest_start_utc']):
        atomic_json(out/'summary.json',{'status':'skipped','config':cfg,'reason':'the declared latest start has passed'})
        append_result(cfg,'Skipped: no spare allocation before the predeclared latest start.')
        return
    install_ablation()
    if cfg['control_phase']=='train':
        from embedded_programs.evaluation.paper_study.engine import run as train
        assert cfg['public_lexicon'] is None and cfg['w_coverage']==0
        train(cfg)
        return
    training=json.loads((Path(cfg['run_dir'])/'summary.json').read_text())
    if training.get('status')=='skipped':
        atomic_json(out/'summary.json',{'status':'skipped','config':cfg,'reason':'Training was skipped'})
        return
    from scripts.eval.evaluate import run as evaluate
    summary=evaluate(cfg)
    # evaluate() writes the canonical summary; keep paired results separate.
    if summary is None:
        summary=json.loads((out/'summary.json').read_text())
    selected=summary['evaluations'][0]
    comparisons={}
    for split,entry in selected['splits'].items():
        scored=read_jsonl(entry['raw_scored']['path'])
        reference=cfg['reference_scored'][split]
        assert file_digest(reference['path'])==reference['sha256']
        ref=[r for r in read_jsonl(reference['path']) if r['readout']=='soft']
        comparisons[split]={mode:paired_accuracy([r for r in scored if r['readout']==mode],ref,cfg)
                            for mode in ('soft','commit')}
    atomic_json(out/'paired_results.json',{'config':cfg,'comparisons':comparisons,
                                         'ablation_source_sha256':file_digest(__file__)})
    lines=['Qwen, 2,048 answer-only presentations; fixed lexical value/pointer biases and synonym file removed; canonical-name skeleton mask and learned pointer corrections retained. Coverage loss disabled with the lexical prior.']
    for split,modes in comparisons.items():
        for mode,result in modes.items():
            ci=result['delta_vs_space_soft']
            lines.append(f"{split} {mode}: {100*result['accuracy']:.2f}% vs same-budget SPACE Soft "
                         f"{100*result['reference_accuracy']:.2f}% (n={result['n']}), paired delta "
                         f"{100*ci['mean']:+.2f} pp, 95% CI [{100*ci['low']:+.2f},{100*ci['high']:+.2f}] pp.")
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

"""R3: votes and public-program legality filters over frozen text samples, CPU only."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from transformers import AutoTokenizer

from embedded_programs.evaluation.paper_study.data import read_jsonl, write_jsonl, file_digest, verified
from embedded_programs.evaluation.paper_study.native_tool import NativeFormat, read_call, tool_schema
from embedded_programs.superclevr.data.grammar import load_public_inventory
from embedded_programs.evaluation.paper_study.supervision import score_frozen
from embedded_programs.superclevr.program.programs import parse
from embedded_programs.clutrr.algebra import KinshipAlgebra, INVALID
from embedded_programs.clutrr.program import hard_answer_set
from scripts.controls.common import atomic_json, append_result, paired_accuracy


def vote(values):
    """All draws vote, including failure; ties use the earliest retained draw."""
    return Counter(values).most_common(1)[0][0] if values else None


def legal_relations(relations,length,algebra):
    if not isinstance(relations,list) or len(relations)!=length:
        return False
    if any(not isinstance(r,str) or r not in algebra.edge_relations for r in relations):
        return False
    return bool(hard_answer_set(relations,algebra)-{INVALID})


def admissible(call,row,task,algebra,inventory):
    """Read only predicted arguments and public syntax; no reference programs."""
    if call is None:
        return False
    if task=='clutrr':
        return legal_relations(call['relations'],len(row['input']['edge_pairs']),algebra)
    try:
        program=call['program']
        if not isinstance(program,list) or len(program)>100 or not all(isinstance(t,str) for t in program):
            return False
        inventory.encode(parse(program))
        return True
    except (ValueError,KeyError,TypeError,AssertionError,IndexError):
        return False


def run(cfg):
    began=time.monotonic()
    algebra=KinshipAlgebra()
    tokenizers={}
    records,missing=[],[]
    out=Path(cfg['output_dir'])
    for source in cfg['sources']:
        key=source['key']
        if not Path(source['calls']).is_file():
            missing.append({'key':key,'calls':source['calls'],'reason':'Final matched-budget samples not available'})
            continue
        family,task=source['backbone'],source['task']
        tokenizer=tokenizers.setdefault(family,None)
        if tokenizer is None:
            tokenizer=AutoTokenizer.from_pretrained(source['base'],local_files_only=True)
            tokenizers[family]=tokenizer
        inputs=verified(source['inputs'])
        saved=read_jsonl(source['calls'])
        assert [r['id'] for r in inputs]==[r['id'] for r in saved]
        assert all(len(r['calls'])>=cfg['samples_per_question'] for r in saved)
        inventory=load_public_inventory(source['public_grammar']) if task=='superclevr' else None
        schema=tool_schema(task,rules='')
        native=NativeFormat(family)
        predictions=[]
        legality=[]
        for row,draws in zip(inputs,saved,strict=True):
            calls=draws['calls'][:cfg['samples_per_question']]
            values,accepted=[],[]
            for sample in calls:
                arguments=read_call(native,tokenizer.decode(sample['tokens'],skip_special_tokens=False),schema)
                legal=admissible(arguments,row,task,algebra,inventory)
                values.append(sample['pred'])
                if legal:
                    accepted.append(sample['pred'])
            metadata={'id':row['id'],**row['metadata']}
            predictions += [metadata|{'readout':mode,'pred':vote(candidates)}
                            for mode,candidates in [('vote8',values),('legal_vote8',accepted)]]
            legality.append(metadata|{'legal_count':len(accepted),'sample_count':len(values),
                                      'failure_count':sum(v is None for v in values)})
        directory=out/key
        frozen=write_jsonl(directory/'predictions.jsonl',predictions)
        scored=score_frozen(frozen['path'],source['answers'],task=task)
        scored_entry=write_jsonl(directory/'scored.jsonl',scored)
        write_jsonl(directory/'legality.jsonl',legality)
        reference=[r for r in read_jsonl(source['space_scored']) if r['readout']=='soft']
        result={'key':key,'task':task,'backbone':family,'method':source['method'],
                'source':source,'calls_sha256':file_digest(source['calls']),'predictions':frozen,
                'scored':scored_entry,'legal_draw_fraction':sum(r['legal_count'] for r in legality)/(len(saved)*cfg['samples_per_question']),
                'all_draws_illegal':sum(r['legal_count']==0 for r in legality),'readouts':{}}
        for mode in ['vote8','legal_vote8']:
            rows=[r for r in scored if r['readout']==mode]
            result['readouts'][mode]=paired_accuracy(rows,reference,cfg)
        left=[r for r in scored if r['readout']=='legal_vote8']
        right=[r for r in scored if r['readout']=='vote8']
        result['legal_minus_unfiltered']=paired_accuracy(left,right,cfg)['delta_vs_space_soft']
        records.append(result)
        atomic_json(directory/'summary.json',result|{'status':'complete'})
        atomic_json(out/'partial.json',{'config':cfg,'results':records,'missing':missing})
        lines=[]
        for mode,m in result['readouts'].items():
            ci=m['delta_vs_space_soft']
            lines.append(f"{key} {mode}: {m['accuracy']:.4f} vs SPACE Soft {m['reference_accuracy']:.4f} "
                         f"(n={m['n']}), delta {ci['mean']*100:+.2f} pp, paired 95% CI "
                         f"[{ci['low']*100:+.2f}, {ci['high']*100:+.2f}] pp.")
        append_result(cfg,' '.join(lines)+f" Legal draws {result['legal_draw_fraction']:.4f}; detailed output `{directory}`.")
        print(json.dumps({'key':key,'readouts':result['readouts']}),flush=True)
    final={'config':cfg,'status':'complete','results':records,'missing':missing,'seconds':time.monotonic()-began}
    atomic_json(out/'summary.json',final)
    if missing:
        append_result(cfg,'Unavailable matched-budget inputs (no substitute checkpoints used): '+', '.join(r['key'] for r in missing))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path)
    args=parser.parse_args()
    run(json.loads(args.config.read_text())|{'config_path':str(args.config.resolve())})

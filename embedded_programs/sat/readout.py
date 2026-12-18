"""Input-only fixed-checkpoint SAT readouts; answer keys are absent from this module."""
import math

import torch

from embedded_programs.gsm8k.data.answer_only import pad_ids
from embedded_programs.core.lm_family import ScratchpadGenerationConfig, _apply_chat_template
from embedded_programs.sat.reader.generation import sat_cot_messages
from embedded_programs.sat.reader.scratchpad import sat_problem_text


def prompt_ids(tokenizer, row):
    """Preserve the historical checkpoint's public coordinate-grammar chat format."""
    problem = sat_problem_text({'raw': row['input']})
    text = _apply_chat_template(tokenizer, sat_cot_messages(problem, grammar='coord'),
                               ScratchpadGenerationConfig(enable_thinking=False))
    return tokenizer.encode(text, add_special_tokens=False)


@torch.no_grad()
def predict_batch(reader, tokenizer, rows, cfg):
    readout = cfg.get('readout', 'paired')
    modes = ('soft', 'commit') if readout == 'paired' else (readout,)
    prompts = [prompt_ids(tokenizer, row) for row in rows]
    valid = [i for i, (row, prompt) in enumerate(zip(rows, prompts))
             if len(prompt) <= cfg['max_seq_len'] and len(row['input']['conditions']) <= cfg['m_max']]
    outputs = {}
    timing = {'reader_seconds': 0., 'execution_seconds': {str(k): 0. for k in cfg['ks']}}
    if valid:
        ids, mask = pad_ids([prompts[i] for i in valid], int(tokenizer.pad_token_id))
        sweep = reader(ids.to(cfg['device']), mask.to(cfg['device']), ks=cfg['ks'], profile=True, readout=readout)
        timing = sweep['timing']
        for k, output in sweep['by_k'].items():
            cpu = {key: tensor.cpu().tolist() for key, tensor in output.items()}
            outputs[k] = {i: {key: value[j] for key, value in cpu.items()} for j, i in enumerate(valid)}
    result = {}
    for k in cfg['ks']:
        predicted = []
        for i, row in enumerate(rows):
            value = outputs.get(str(k), {}).get(i)
            failed = value is None or int(value['detected_conditions']) != len(row['input']['conditions'])
            p_sat = value['p_sat'] if value else math.nan
            committed = value['argmax_verdict'] if value else math.nan
            soft = bool(p_sat > .5) if math.isfinite(p_sat) and not failed else None
            commit = bool(committed) if math.isfinite(committed) and not failed else None
            for mode, answer, confidence in (
                ('soft', soft, max(p_sat, 1 - p_sat) if soft is not None else 0.),
                ('commit', commit, value['committed_conf'] if commit is not None else 0.)):
                if mode not in modes:
                    continue
                predicted.append({'id': row['id'], 'readout': mode, 'pred': answer, 'conf': confidence,
                    'confidence_kind': 'conditional_top_k_answer_probability' if mode == 'soft' else 'committed_formula_probability',
                    'p_sat': p_sat if math.isfinite(p_sat) else None, 'k': k,
                    'retained_mass': value['retained_mass'] if value else 0.,
                    'hypotheses': int(value['hypotheses']) if value else 0,
                    'detected_conditions': int(value['detected_conditions']) if value else 0,
                    'preparation_failure': failed, 'solver_unresolved': not failed and answer is None,
                    'prompt_tokens': len(prompts[i]), 'truncated': False, 'missing_conf': False, **row['metadata']})
        result[str(k)] = predicted
    return result, timing

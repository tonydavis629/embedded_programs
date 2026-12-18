"""Restore the paper's existing task readers on complete language/vision backbones."""
import json
from pathlib import Path

import torch
from torch import nn

from embedded_programs.core.lm_family import text_decoder
from embedded_programs.result_tokens.bridge import ResultReadback, ResultTokenBridge
from embedded_programs.result_tokens.tasks import (
    ArithmeticResult, ClutrrResult, CubResult, NumericFeatures, SatResult,
    SuperClevrResult,
)


def restore_parameters(module, weights):
    parameters = dict(module.named_parameters())
    with torch.no_grad():
        for name, value in weights.items():
            parameters[name].copy_(value)


def load_readback(entry, *, device):
    """Return full in-pass model, tokenizer and its task's original configuration."""
    from embedded_programs.evaluation.language_retention import load_checkpoint
    from embedded_programs.evaluation.paper_study.data import file_digest

    artifact = entry.get('reader_artifact')
    if artifact and file_digest(artifact['path']) != artifact['sha256']:
        raise ValueError('reader checkpoint checksum mismatch')
    backbone, tokenizer, evidence = load_checkpoint(entry, device)
    if artifact:
        evidence['reader_artifact'] = artifact
    hidden = backbone.get_input_embeddings().weight.shape[-1]
    decoder = text_decoder(backbone)
    task = entry['task']
    checkpoint = Path(entry.get('checkpoint') or entry.get('feature_checkpoint', '.'))
    if task == 'clutrr':
        from embedded_programs.clutrr.algebra import KinshipAlgebra
        from embedded_programs.clutrr.program import KinshipExecutor
        from embedded_programs.clutrr.reader import LMKinshipModel

        source = (Path(entry['source_run']) / 'run.json' if entry.get('source_run')
                  else checkpoint.parent / 'summary.json')
        cfg = json.loads(source.read_text())['config']
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        reader = LMKinshipModel(backbone, tokenizer, cfg['read_layer'], hidden, cfg['reader']).to(device)
        restore_parameters(reader, {n: v for n, v in weights.items() if not n.startswith('trunk.')})
        algebra = KinshipAlgebra()
        program = ClutrrResult(reader.project, reader.heads['edge'], KinshipExecutor(algebra))
        result_dim, layer = len(algebra.relations), cfg['read_layer']
    elif task == 'sat':
        from embedded_programs.sat.program import DPLL
        from embedded_programs.sat.reader.extractor import SpanPoolHead
        from embedded_programs.sat.reader.condition_spans import SatConditionSpans
        from embedded_programs.sat.reader.verdict_marginal import PairedSatReader

        cfg = json.loads(Path(entry['task_config']).read_text())
        head = SpanPoolHead(hidden, tuple(cfg['head_class_counts']), hidden=cfg['head_hidden'])
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        restore_parameters(head, {n.removeprefix('head.'): v for n, v in weights.items() if n.startswith('head.')})
        solver = DPLL(n_max=cfg['n_max'], m_max=cfg['m_max'], k_max=cfg['k_max'],
                      d_max=cfg['d_max'], max_steps=cfg['solver_max_steps'])
        layer = cfg['read_layer']
        reader = PairedSatReader(backbone, head, SatConditionSpans(tokenizer, m_max=cfg['m_max']), solver,
                                 read_layer=layer, k=32)
        program, result_dim = SatResult(reader), 3
    elif task == 'cub':
        from embedded_programs.cub.readout import load_reader
        from embedded_programs.cub.reader import IMAGE_TOKEN

        cfg = torch.load(checkpoint, map_location='cpu', weights_only=False)['args']
        # Relocate external data paths without rewriting the hash-pinned checkpoint bytes.
        cfg = cfg | entry.get('task_paths', {})
        feature_cfg = json.loads(Path(cfg['feature_summary']).read_text())['config']
        cfg = cfg | {k: feature_cfg[k] for k in ('max_image_pixels',) if k in feature_cfg}
        reader = load_reader(checkpoint, database_root=cfg['database_root'], hidden_size=hidden, device=device)
        program = CubResult(reader, n_img=cfg['n_img'],
            image_token_id=tokenizer.convert_tokens_to_ids(IMAGE_TOKEN[entry['family']]))
        evidence['feature_checkpoint'] = {'path': str(checkpoint), 'sha256': file_digest(checkpoint)}
        result_dim, layer = 200, cfg['read_layer']
    elif task == 'gsm8k':
        from embedded_programs.gsm8k.reader.build import ParallelSftConfig, build_head
        from embedded_programs.gsm8k.program.number_extractor import ArithNumberExtractor

        run = json.loads((checkpoint.parents[2] / 'run.json').read_text())
        cfg = run['config']
        architecture = ParallelSftConfig(**run['backend']['architecture'])
        head = build_head(architecture, hidden, tokenizer).to(device)
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        restore_parameters(head, {n.removeprefix('head.'): v for n, v in weights.items() if n.startswith('head.')})
        extractor = ArithNumberExtractor(tokenizer, max_operands=16, n_slots=head.n_slots)
        program = ArithmeticResult(head, extractor, decoder.norm)
        result_dim, layer = NumericFeatures.width + 1, cfg['read_layer']
    elif task == 'superclevr':
        from embedded_programs.superclevr.data.dataset import ANSWER_VOCAB
        from embedded_programs.superclevr.reader.part_reader import PartReader
        from embedded_programs.superclevr.space import build_read_heads
        from embedded_programs.superclevr.data.inputs import SuperClevrInputs

        cfg = json.loads(Path(entry['task_config']).read_text())
        inputs = SuperClevrInputs(cfg['input_audit'], splits=entry.get('input_splits'))
        head, parts, inventory, part_space = build_read_heads(
            cfg, backbone, tokenizer, input_hidden=inputs.hidden, device=device)
        weights = torch.load(checkpoint, map_location='cpu', weights_only=True)
        for prefix, module in [('program_head.', head), ('part_head.', parts)]:
            restore_parameters(module, {n.removeprefix(prefix): v for n, v in weights.items() if n.startswith(prefix)})
        program = SuperClevrResult(head, PartReader(parts, part_space), inventory,
                                   k=cfg['top_k'], cover=cfg['cover'], cover_min=cfg.get('cover_min', 0.))
        result_dim, layer = len(ANSWER_VOCAB), cfg['read_layer']
    else:
        raise ValueError(f'unknown readback task: {task}')
    backbone.requires_grad_(False)
    program = program.to(device).eval().requires_grad_(False)
    bridge = ResultTokenBridge(result_dim, hidden).to(device)
    model = ResultReadback(backbone, program, bridge, read_layer=layer)
    return model, tokenizer, cfg, evidence


def add_speaker_lora(model, *, rank, alpha):
    """Train only new upper-layer LoRAs; preserve the saved reader's representations."""
    from peft import LoraConfig, PeftModel, get_peft_model
    from embedded_programs.core.lm_family import lora_target_regex

    backbone = model.backbone
    # PEFT expects paths relative to its unwrapped base model.
    base = backbone.get_base_model() if isinstance(backbone, PeftModel) else backbone
    layers = range(model.read_layer, len(text_decoder(base).layers))
    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0., bias='none', task_type='CAUSAL_LM',
                        target_modules=lora_target_regex(base, layers=layers))
    if isinstance(backbone, PeftModel):
        backbone.add_adapter('speaker', config)
        backbone.base_model.set_adapter(['default', 'speaker'])
    else:
        model.backbone = get_peft_model(backbone, config, adapter_name='speaker')
    for name, parameter in model.backbone.named_parameters():
        parameter.requires_grad_('.speaker.' in name)
    return [p for p in model.parameters() if p.requires_grad]


def load_trained_readback(directory, *, device='cuda:0'):
    """Load a recorded readback checkpoint for ordinary text or result-conditioned generation."""
    directory = Path(directory)
    saved = json.loads((directory / 'summary.json').read_text())
    cfg = saved['config']
    model, tokenizer, task_cfg, evidence = load_readback(cfg['entry'], device=device)
    add_speaker_lora(model, rank=cfg['speaker_rank'], alpha=cfg['speaker_alpha'])
    restore_speaker(model, {'path': str(directory / 'readback.pt')})
    model.bridge.normalize_result = cfg.get('normalize_result', False)
    return model.eval(), tokenizer, task_cfg, cfg


def restore_speaker(model, artifact):
    """Restore only the bridge and upper speaker; keep the declared reader intact."""
    from embedded_programs.evaluation.paper_study.data import file_digest
    if artifact.get('sha256') and file_digest(artifact['path']) != artifact['sha256']:
        raise ValueError('speaker initialization checksum mismatch')
    weights = torch.load(artifact['path'], map_location='cpu', weights_only=True)
    expected = {n for n,p in model.named_parameters() if p.requires_grad}
    if set(weights) != expected:
        raise ValueError('saved readback parameters differ from the declared architecture')
    restore_parameters(model, weights)

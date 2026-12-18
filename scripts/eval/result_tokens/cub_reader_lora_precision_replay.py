"""Reference-free numerical diagnostic; never alters the frozen publication selection."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
import torch
from scripts.eval.result_tokens.adherence import main
from scripts.controls.common import atomic_json


def standalone(cfg):
    """Replay the canonical standalone reader on public validation inputs only."""
    from embedded_programs.evaluation.paper_study.data import file_digest, load_inputs, write_jsonl
    from scripts.train.cub_space import build, attach, restore, predict
    reader = cfg['reader_artifact']
    if file_digest(reader['path']) != reader['sha256']:
        raise ValueError('standalone reader checkpoint changed')
    training = json.loads(Path(cfg['reader_config']).read_text())
    evaluation = training | {'device': cfg['device'], 'eval_batch': 1}
    model, processor, head, tool, scale, manifest, cache = build(evaluation)
    if set(cache) != {'hidden', 'mask', 'image_ids'}:
        raise ValueError('standalone initialization cache must contain public features only')
    del cache
    model = attach(model, evaluation)
    restore(reader, model, head, scale)
    predictions = predict(model, processor, head, tool, scale,
                          load_inputs(manifest, 'validation'), evaluation)
    path = Path(cfg['output_dir'])
    artifact = write_jsonl(path / 'validation.predictions.jsonl', predictions)
    atomic_json(path / 'summary.json', {'status': 'complete', 'config': cfg,
        'reader_config': evaluation, 'predictions': artifact,
        'scope': 'Reference-free standalone batch-one replay; no accuracy or checkpoint selection.'})


def run(cfg):
    before = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = cfg['matmul_allow_tf32']
    evidence = {'config': cfg, 'torch': torch.__version__, 'cuda': torch.version.cuda,
                'gpu': torch.cuda.get_device_name(cfg['device']),
                'inherited_matmul_allow_tf32': before,
                'diagnostic_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
                'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
                'float32_matmul_precision': torch.get_float32_matmul_precision()}
    atomic_json(Path(cfg['output_dir']) / 'runtime.json', evidence)
    if cfg.get('mode') == 'standalone':
        standalone(cfg)
    else:
        main(cfg)
    if torch.backends.cuda.matmul.allow_tf32 != cfg['matmul_allow_tf32']:
        raise ValueError('model loading changed the diagnostic precision setting')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    run(json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())})

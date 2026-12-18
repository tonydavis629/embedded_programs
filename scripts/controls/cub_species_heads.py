"""R1 numerical correction: retain species log probabilities throughout training.

The initial control converted softmax probabilities back to logs with a floor,
which clipped rare classes. Reuse that run's pooling, trainer and reporting, but
compute log_softmax directly. The prior run and its source remain archived.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from torch import nn

from scripts.controls import cub_controls as extra_controls
from scripts.controls.common import atomic_json


class StableSpeciesReadHead(extra_controls.SpeciesReadHead):
    """The trainer's posterior interface carries log probabilities in this baseline."""
    def posterior(self, hidden, mask, temperature=1.):
        context, _ = self._cross_attend(hidden, mask)
        for layer in self.layers:
            context = layer(context)
        logits = self.classifier(self.out_norm(context).flatten(1)) / temperature
        return logits.log_softmax(-1)[:, None]


class SpeciesLogScores(nn.Module):
    """Use the stable log probabilities directly as the canonical trainer's scores."""
    def forward(self, log_posterior):
        return log_posterior[:, 0]

    def commit(self, log_posterior):
        return log_posterior


def run(cfg):
    assert cfg['kind'] == 'direct'
    # Only this process changes its factory; running seed and table jobs are untouched.
    extra_controls.SpeciesReadHead = StableSpeciesReadHead
    extra_controls.SpeciesLogScores = SpeciesLogScores
    extra_controls.run(cfg)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text()) | {'config_path': str(args.config.resolve())}
    try:
        run(cfg)
    except BaseException as exc:
        atomic_json(Path(cfg['output_dir'])/'failure.json',
                    {'config': cfg, 'type': type(exc).__name__, 'error': str(exc)})
        raise

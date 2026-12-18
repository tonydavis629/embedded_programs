"""Skip markers for tests that need data/, models/ or a GPU, none of which are in the repository."""
from pathlib import Path

import pytest
import torch

from embedded_programs.superclevr.data.dataset import IMAGE_DIR


def needs(*paths):
    missing = [str(p) for p in paths if not Path(p).exists()]
    return pytest.mark.skipif(bool(missing), reason=f"needs {', '.join(missing)}")


CLUTRR_RULES = ('data/clutrr/relations_store.yaml', 'data/clutrr/rules_store.yaml')
needs_clutrr_rules = needs(*CLUTRR_RULES)
needs_clutrr_234 = needs(*CLUTRR_RULES, 'data/clutrr/gen_train234_test2to10/train.csv')
needs_cub = needs('data/raw/cub_200/CUB_200_2011/attributes/class_attribute_labels_continuous.txt')
needs_satbench = needs('data/satbench/normalized.jsonl')
needs_qwen = needs('models/qwen35_4b/config.json')
needs_gemma = needs('models/gemma4_e4b_it/config.json')
needs_models = needs('models/qwen35_4b/config.json', 'models/gemma4_e4b_it/config.json')
needs_superclevr_images = needs(IMAGE_DIR / 'superCLEVR_new_000000.png')
needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason='needs a GPU')

import pytest
import torch

from embedded_programs.compiled_models.addition.addition_adder import Spirit20Adder
from embedded_programs.compiled_models.reasoning.fol import UniversalFOLTransformer
from embedded_programs.compiled_models.kinematics.kinematics import LoopedKinematicTransformer


@pytest.fixture(scope="session")
def spirit20_model():
    model = Spirit20Adder().eval()
    model.requires_grad_(False)
    return model


@pytest.fixture(scope="session")
def fol_transformer():
    return UniversalFOLTransformer()


@pytest.fixture(scope="session")
def kinematics_transformer():
    return LoopedKinematicTransformer()

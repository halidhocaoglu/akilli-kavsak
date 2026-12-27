from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_engine.training import Trainer, load_training_config
from rl_engine.training.synthetic import synthetic_factory


CONFIG = Path(__file__).resolve().parents[2] / "configs" / "training_synthetic.toml"


@pytest.fixture
def setup(tmp_path):
    value = load_training_config(CONFIG)
    return replace(value, training=replace(value.training, output_directory=tmp_path))


@pytest.fixture
def make_trainer(setup):
    def make(**changes):
        current = replace(setup, training=replace(setup.training, **changes))
        return Trainer(current, synthetic_factory(current))
    return make


def assert_tree(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tree(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert type(left) is type(right) and len(left) == len(right)
        for a, b in zip(left, right):
            assert_tree(a, b)
    else:
        assert left == right

from copy import deepcopy
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_engine.artifacts import MAGIC, VERSION, load_artifact
from rl_engine.environment import EpisodeContext
from rl_engine.inference import EncodedObservation, InferenceService, ValidationContract
from rl_engine.training import Trainer, load_training_config
from rl_engine.training.synthetic import synthetic_factory


@pytest.fixture(scope="module")
def synthetic_run(tmp_path_factory):
    setup = load_training_config(Path(__file__).resolve().parents[2] / "configs/training_synthetic.toml")
    setup = replace(setup, training=replace(setup.training, output_directory=tmp_path_factory.mktemp("inference")))
    trainer = Trainer(setup, synthetic_factory(setup))
    result = trainer.run(episode_budget=2)
    # Actual bounded training-pipeline artifact, not a traffic model.
    return setup, trainer, result, load_artifact(Path(result["best_artifact"]), "inference")


@pytest.fixture
def contract(synthetic_run):
    run = synthetic_run[0].training
    return ValidationContract(
        episodes=run.episodes, max_episode_steps=run.max_episode_steps,
        validation_every_episodes=run.validation_every_episodes,
        validation_pairs=run.validation_pairs, is_synthetic=run.is_synthetic,
        model_selection_metric=run.model_selection_metric,
        model_selection_direction=run.model_selection_direction)


@pytest.fixture
def service(synthetic_run, contract):
    setup = synthetic_run[0]
    return InferenceService(setup.candidate, setup.training.dqn, contract, device="cpu")


@pytest.fixture
def loaded(service, synthetic_run):
    service.load_model(synthetic_run[2]["best_artifact"])
    return service


@pytest.fixture
def observation(synthetic_run):
    setup = synthetic_run[0]
    adapter = synthetic_factory(setup)("medium", 200, EpisodeContext.VALIDATION)
    try:
        vector, _ = adapter.reset(seed=200)
    finally:
        adapter.close()
    return EncodedObservation(vector, setup.candidate.schema.output_version)


@pytest.fixture
def mask(synthetic_run):
    return np.ones(synthetic_run[0].candidate.reward.actions.count, dtype=np.bool_)


@pytest.fixture
def write_payload(tmp_path, synthetic_run):
    def write(payload=None, *, kind="inference", version=VERSION):
        payload = deepcopy(synthetic_run[3]) if payload is None else payload
        stream = io.BytesIO()
        # Deliberately bypass save_artifact's writer-side validation, so malformed
        # tensors/classes reach the restricted reader under a valid checksum.
        torch.save(payload, stream)
        data = stream.getvalue()
        header = {"version": version, "kind": kind, "size": len(data),
                  "sha256": hashlib.sha256(data).hexdigest()}
        path = tmp_path / f"variant-{len(list(tmp_path.iterdir()))}.akmodel"
        path.write_bytes(MAGIC + json.dumps(header).encode() + b"\n" + data)
        return path
    return write


def assert_tree(left, right):
    if isinstance(left, torch.Tensor):
        assert torch.equal(left, right)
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

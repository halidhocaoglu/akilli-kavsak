from copy import deepcopy
import random

import numpy as np
import pytest
import torch

from rl_engine.environment import EnvironmentState, EpisodeContext
from rl_engine.training import Trainer
from rl_engine.training.checkpoint import capture_rng
from rl_engine.training.synthetic import synthetic_factory
from .conftest import assert_tree


def test_validation_isolation_including_factory_rng_modes_and_cleanup(setup):
    base, opened = synthetic_factory(setup), []
    def factory(*args):
        # Even global draws by external environment construction are isolated.
        random.random(); np.random.random(); torch.rand(1)
        env = base(*args)
        opened.append(env)
        return env
    trainer = Trainer(setup, factory)
    trainer.run(episode_budget=2)
    trainer.agent.online.eval()
    trainer.agent.target.train()
    before, rng, progress = trainer.agent.state_dict(compact_replay=True), capture_rng(), deepcopy(trainer.progress)
    first, second = trainer.validate(), trainer.validate()
    assert_tree(first, second)
    assert_tree(before, trainer.agent.state_dict(compact_replay=True))
    assert_tree(capture_rng(), rng)
    assert trainer.progress == progress
    assert not trainer.agent.online.training and trainer.agent.target.training
    assert all(env.state == EnvironmentState.CLOSED for env in opened)
    assert opened[-1] is not opened[-2]
    assert opened[-1].context == EpisodeContext.VALIDATION
    assert first["episodes"][0]["scenario"] == "medium" and first["episodes"][0]["seed"] == 200


@pytest.mark.parametrize("direction,values,expected", [("maximize", [1.0, 0.0, 2.0], [1.0, 2.0]),
                                                       ("minimize", [1.0, 2.0, 0.0], [1.0, 0.0])])
def test_model_selection_direction_uses_validation_only(make_trainer, monkeypatch, direction, values, expected):
    trainer = make_trainer(model_selection_direction=direction)
    saved = []
    monkeypatch.setattr(trainer, "_save_best", lambda: saved.append(trainer.progress["best_metric"]))
    for episode, metric in enumerate(values, 1):
        trainer.progress["completed_episodes"] = episode
        trainer._select_best({"mean_reward": metric, "training_episode": episode, "is_synthetic": True})
    assert saved == expected
    assert trainer.best["validation"]["mean_reward"] == expected[-1]


def test_validation_failure_restores_modes_rng_and_resources(setup):
    base, opened = synthetic_factory(setup), []
    def factory(*args):
        env = base(*args)
        opened.append(env)
        def fail(action):
            random.random(); np.random.random(); torch.rand(2)
            raise RuntimeError("validation failure")
        env.step = fail
        return env
    trainer = Trainer(setup, factory)
    before = capture_rng()
    with pytest.raises(RuntimeError, match="validation failure"):
        trainer.validate()
    assert_tree(capture_rng(), before)
    assert trainer.agent.online.training and not trainer.agent.target.training
    assert opened[0].state == EnvironmentState.CLOSED

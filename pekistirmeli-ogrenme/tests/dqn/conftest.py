import numpy as np
import pytest
import torch

from rl_engine.actions import ActionCodec
from rl_engine.dqn import DQNAgent, DQNConfig, ReplayTransition
from rl_engine.environment import EpisodeContext, FeatureSpec, ObservationSchema


@pytest.fixture
def dqn_schema():
    return ObservationSchema(
        version="synthetic-interface-v1", lane_ordering=("synthetic_A", "synthetic_B"),
        features=(FeatureSpec("vehicle_count", "synthetic_A", 0, 100),
                  FeatureSpec("simulation_time_seconds", None, 0, 100)),
        dtype="float32", queue_unit="vehicles", is_synthetic=True,
    )


@pytest.fixture
def dqn_actions():
    # Three actions verify that the independent agent does not hardcode four.
    return ActionCodec((0, 3, 6), (0, 3, 6), False)


@pytest.fixture
def dqn_config():
    return DQNConfig(epsilon_schedule="linear", epsilon_decay_steps=10, hidden_layers=(8, 8),
                     batch_size=2, minimum_replay_size=2, replay_capacity=4, target_update_interval=2)


@pytest.fixture
def make_agent(dqn_schema, dqn_actions, dqn_config, config):
    def create(**overrides):
        arguments = dict(schema=dqn_schema, actions=dqn_actions, config=dqn_config,
                         protocol=config.experiment_protocol, context=EpisodeContext.MOCK_TEST, seed=101)
        arguments.update(overrides)
        return DQNAgent(**arguments)
    return create


@pytest.fixture
def agent(make_agent):
    return make_agent()


@pytest.fixture
def make_transition(dqn_schema, dqn_actions):
    def create(index=0, **overrides):
        values = dict(observation=np.array([index, 0], dtype=np.float32), action=0, reward=float(index + 1),
                      next_observation=np.array([index + 1, 1], dtype=np.float32), terminated=False, truncated=False,
                      action_mask=np.ones(dqn_actions.count, dtype=np.bool_),
                      next_action_mask=np.ones(dqn_actions.count, dtype=np.bool_), next_observation_source="step")
        values.update(overrides)
        return ReplayTransition(**values)
    return create


def assert_nested_equal(first, second):
    if isinstance(first, torch.Tensor):
        assert torch.equal(first, second)
    elif isinstance(first, np.ndarray):
        np.testing.assert_array_equal(first, second)
    elif isinstance(first, dict):
        assert first.keys() == second.keys()
        for key in first:
            assert_nested_equal(first[key], second[key])
    elif isinstance(first, (tuple, list)):
        assert type(first) is type(second) and len(first) == len(second)
        for left, right in zip(first, second):
            assert_nested_equal(left, right)
    else:
        assert first == second


@pytest.fixture
def nested_equal():
    return assert_nested_equal

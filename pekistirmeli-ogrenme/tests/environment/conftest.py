import pytest

from rl_engine.adapters.mock import MockSimulationAdapter
from rl_engine.environment import EpisodeContext, FeatureSpec, ObservationSchema, TrafficSignalEnv
from rl_engine.rewards import SyntheticConstantReward


@pytest.fixture
def schema():
    # Only a synthetic interface schema; these are not production feature choices.
    return ObservationSchema(
        version="synthetic-interface-v1", lane_ordering=("synthetic_A", "synthetic_B"),
        features=(FeatureSpec("vehicle_count", "synthetic_A", 0, 100),
                  FeatureSpec("vehicle_count", "synthetic_B", 0, 100),
                  FeatureSpec("simulation_time_seconds", None, 0, 100)),
        dtype="float32", queue_unit="vehicles", is_synthetic=True,
    )


@pytest.fixture
def created_adapters():
    return []


@pytest.fixture
def adapter_factory(config, frames, created_adapters):
    def create():
        instance = MockSimulationAdapter(config, frames)
        created_adapters.append(instance)
        return instance
    return create


@pytest.fixture
def make_env(config, schema, adapter_factory):
    environments = []

    def create(**overrides):
        arguments = dict(config=config, adapter_factory=adapter_factory, schema=schema,
                         reward=SyntheticConstantReward(0.25), scenario="low",
                         context=EpisodeContext.MOCK_TEST, default_seed=101,
                         time_limit_seconds=None)
        arguments.update(overrides)
        instance = TrafficSignalEnv(**arguments)
        environments.append(instance)
        return instance

    yield create
    for instance in environments:
        instance.close()


@pytest.fixture
def env(make_env):
    return make_env()

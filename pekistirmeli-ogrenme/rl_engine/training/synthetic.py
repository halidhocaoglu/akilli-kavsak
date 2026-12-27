"""Bounded scripted plumbing checks, with no traffic dynamics or production defaults."""

from ..adapters.contract import LaneMeasurement, MeasurementWindow, Observation, RequestStatus
from ..adapters.mock import MockFrame, MockSimulationAdapter
from ..environment import TrafficSignalEnv
from ..errors import ConfigurationError
from ..rewards import CandidateWeightedReward


def synthetic_factory(setup):
    if not setup.training.is_synthetic:
        raise ConfigurationError("CLI mock factory requires an explicitly synthetic configuration")
    schema = setup.candidate.schema

    def observation(time, queue, waiting, throughput, target, signal, elapsed):
        return Observation(schema.version,
                           tuple(LaneMeasurement(lane, 10 + index + time, queue, waiting)
                                 for index, lane in enumerate(schema.lane_ordering)),
                           "vehicles", signal, elapsed, time, MeasurementWindow(0, time, False), throughput, target)

    frames = (
        MockFrame(observation(0, 2, 10, 100, 0, 0, 0), (0, 1, 2, 3)),
        MockFrame(observation(1, 3, 12, 103, 0, 1, 1), (0, 2), RequestStatus.DEFERRED),
        MockFrame(observation(2, 1, 15, 105, 3, 3, 0), (), RequestStatus.OVERRIDDEN, 3, "synthetic applied override"),
    )

    def factory(scenario, seed, context):
        return TrafficSignalEnv(setup.ai, lambda: MockSimulationAdapter(setup.ai, frames), schema,
                                CandidateWeightedReward(setup.candidate.reward), scenario=scenario,
                                context=context, default_seed=seed, time_limit_seconds=None)
    return factory


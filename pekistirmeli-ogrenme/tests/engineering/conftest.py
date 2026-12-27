from pathlib import Path

import pytest

from rl_engine.adapters.contract import LaneMeasurement, MeasurementWindow, Observation, RequestStatus
from rl_engine.adapters.mock import MockFrame, MockSimulationAdapter
from rl_engine.candidate_config import load_candidate_config


CANDIDATE_PATH = Path(__file__).resolve().parents[2] / "configs" / "synthetic_candidate.toml"


@pytest.fixture
def candidate(config):
    return load_candidate_config(CANDIDATE_PATH, config)


@pytest.fixture
def candidate_frames(candidate):
    # Explicitly synthetic monotonic counters; not observed or simulated traffic.
    def observation(time, queue, waiting, throughput, target, signal, elapsed):
        return Observation(
            schema_version=candidate.schema.version,
            lanes=tuple(LaneMeasurement(lane, 10 + index + time, queue, waiting)
                        for index, lane in enumerate(candidate.schema.lane_ordering)),
            queue_unit="vehicles", current_signal_phase=signal,
            elapsed_phase_seconds=elapsed, simulation_time_seconds=time,
            measurement_window=MeasurementWindow(0, time, False),
            throughput_vehicles=throughput, current_target_green_phase=target,
        )
    return (
        MockFrame(observation(0, 2, 10, 100, 0, 0, 0), (0, 1, 2, 3)),
        MockFrame(observation(1, 3, 12, 103, 0, 1, 1), (0, 2), RequestStatus.DEFERRED),
        MockFrame(observation(2, 1, 15, 105, 3, 3, 0), (), RequestStatus.OVERRIDDEN, 3, "synthetic applied override"),
    )


@pytest.fixture
def candidate_adapter(config, candidate_frames):
    mock = MockSimulationAdapter(config, candidate_frames)
    mock.initialize("low", 101)
    mock.reset()
    yield mock
    mock.close()


@pytest.fixture
def candidate_transition(candidate_adapter):
    previous = candidate_adapter.get_observation()
    candidate_adapter.request_action(1)
    return previous, candidate_adapter.advance()

from pathlib import Path

import pytest

from rl_engine.config import load_config
from rl_engine.adapters.contract import LaneMeasurement, MeasurementWindow, Observation, RequestStatus
from rl_engine.adapters.mock import MockFrame, MockSimulationAdapter


CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "ai_p0.toml"


@pytest.fixture
def config():
    return load_config(CONFIG_PATH)


@pytest.fixture
def frames():
    # Intentionally TWO fictitious lanes, not the reported eight SUMO lanes.
    def observation(time, count):
        return Observation(
            schema_version="synthetic-interface-v1",
            lanes=(LaneMeasurement("synthetic_A", count, 1, 2), LaneMeasurement("synthetic_B", 0, 0, 0)),
            queue_unit="vehicles", current_signal_phase=0,
            elapsed_phase_seconds=time, simulation_time_seconds=time,
            measurement_window=MeasurementWindow(0, time, True),
            throughput_vehicles=None,
        )
    return (
        MockFrame(observation(0, 2), (0, 1, 2, 3)),
        MockFrame(observation(1, 3), (0,), RequestStatus.DEFERRED),
        MockFrame(observation(2, 1), (), RequestStatus.OVERRIDDEN, 3, "synthetic override"),
    )


@pytest.fixture
def adapter(config, frames):
    instance = MockSimulationAdapter(config, frames)
    instance.initialize("low", 101)
    instance.reset()
    return instance

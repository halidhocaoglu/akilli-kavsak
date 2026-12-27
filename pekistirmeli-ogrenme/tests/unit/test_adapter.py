from dataclasses import replace

import pytest

from rl_engine.adapters.contract import LaneMeasurement, RequestStatus
from rl_engine.adapters.mock import MockFrame, MockLifecycle, MockSimulationAdapter
from rl_engine.errors import ActionError, AdapterError, ConfigurationError, LifecycleError, ObservationError


@pytest.mark.parametrize("index", [-1, 4, True, 1.0, "1"])
def test_reject_invalid_action_indices(adapter, index):
    with pytest.raises(ActionError, match="invalid action"):
        adapter.request_action(index)
    assert adapter.get_observation().simulation_time_seconds == 0


@pytest.mark.parametrize("phase", [1, 2, 4, 10, True, 3.0])
def test_reject_unsupported_target_phases(adapter, phase):
    with pytest.raises(ActionError, match="unsupported target"):
        adapter.request_target_phase(phase)


def test_mask_empty_actions_and_pending_request(adapter):
    assert adapter.request_action(2).target_green_phase == 6
    with pytest.raises(LifecycleError, match="pending"):
        adapter.request_action(0)
    assert adapter.advance().feedback.status is RequestStatus.DEFERRED
    with pytest.raises(ActionError, match="valid action set"):
        adapter.request_action(1)
    adapter.request_action(0)
    adapter.advance()
    assert adapter.get_valid_actions() == ()
    with pytest.raises(LifecycleError):
        adapter.request_action(0)


def test_invalid_lifecycle_and_idempotent_shutdown(config, frames):
    mock = MockSimulationAdapter(config, frames)
    for operation in (mock.reset, mock.advance, mock.get_observation, mock.get_valid_actions):
        with pytest.raises(LifecycleError):
            operation()
    with pytest.raises(ConfigurationError):
        mock.initialize("unknown", 101)
    mock.initialize("low", 101)
    with pytest.raises(LifecycleError):
        mock.initialize("low", 101)
    with pytest.raises(LifecycleError):
        mock.advance()
    mock.reset()
    mock.advance()
    assert mock.advance().terminated
    with pytest.raises(LifecycleError):
        mock.advance()
    mock.reset()
    mock.close()
    mock.close()
    assert mock.state is MockLifecycle.CLOSED
    with pytest.raises(LifecycleError):
        mock.reset()


def test_invalid_observation_measurements(frames):
    for value in (-1, float("nan"), float("inf"), True):
        with pytest.raises(ObservationError):
            LaneMeasurement("synthetic_A", waiting_seconds=value)
    obs = frames[0].observation
    with pytest.raises(ObservationError, match="Duplicate"):
        replace(obs, lanes=(obs.lanes[0], obs.lanes[0]))
    with pytest.raises(ObservationError, match="queue_unit"):
        replace(obs, queue_unit=None)
    with pytest.raises(ObservationError, match="future"):
        replace(obs, measurement_window=replace(obs.measurement_window, end_seconds=1))


def test_invalid_mock_scripts(config, frames):
    with pytest.raises(ObservationError, match="at least two"):
        MockSimulationAdapter(config, frames[:1])
    with pytest.raises(ObservationError, match="strictly increase"):
        MockSimulationAdapter(config, (frames[0], frames[0]))
    with pytest.raises(ActionError):
        MockSimulationAdapter(config, (replace(frames[0], valid_actions=(4,)), frames[1]))
    with pytest.raises(ObservationError, match="schema"):
        MockSimulationAdapter(config, (frames[0], replace(frames[1], observation=replace(frames[1].observation, schema_version="different"))))


def test_controlled_failure_preserves_mock_state(config, frames):
    mock = MockSimulationAdapter(config, frames, fail_on=frozenset({"advance"}))
    mock.initialize("low", 101)
    original = mock.reset()
    mock.request_action(0)
    with pytest.raises(AdapterError, match="MOCK injected advance failure"):
        mock.advance()
    assert mock.get_observation() == original
    assert mock.state is MockLifecycle.RUNNING
    mock.close()


def test_applied_feedback_must_match_request(config, frames):
    scripted = (frames[0], MockFrame(frames[1].observation, (), RequestStatus.APPLIED, 3))
    mock = MockSimulationAdapter(config, scripted)
    mock.initialize("low", 101)
    original = mock.reset()
    mock.request_action(0)
    with pytest.raises(AdapterError, match="contradicts"):
        mock.advance()
    assert mock.get_observation() == original


def test_alternative_mapping_used_for_phase_request(config, frames):
    changed = replace(config, provisional_ai=replace(config.provisional_ai, action_mapping=(9, 6, 3, 0)))
    mock = MockSimulationAdapter(changed, frames)
    mock.initialize("high", 101)
    mock.reset()
    assert mock.request_target_phase(9).action_index == 0

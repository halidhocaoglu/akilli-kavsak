from dataclasses import replace
import subprocess
import sys

from gymnasium.utils.env_checker import check_env
import numpy as np
import pytest

from rl_engine.adapters.mock import MockLifecycle
from rl_engine.environment import EpisodeContext, EnvironmentState
from rl_engine.errors import ActionError, AdapterError, ConfigurationError, LifecycleError, ObservationError, RewardError
from rl_engine.rewards import SyntheticConstantReward


def test_initialization_is_lazy_and_reset_contract(env, created_adapters):
    assert env.state is EnvironmentState.NEW
    assert created_adapters == []
    assert env.action_space.n == 4
    observation, info = env.reset(seed=101, options={"scenario": "high"})
    assert env.observation_space.contains(observation)
    assert info["scenario"] == "high" and info["seed"] == 101
    assert info["is_mock"] and info["reward_is_synthetic"]
    assert info["valid_actions"] == (0, 1, 2, 3)
    assert info["action_mask"].dtype == np.bool_
    assert info["measurement_window"]["is_warmup"] is True  # No implicit warm-up skip.
    assert env.simulation_time_seconds == 0
    assert created_adapters[0].scenario == "high" and created_adapters[0].seed == 101
    observation[:] = 99
    assert env.get_observation()[0] == 2


def test_step_mapping_deferred_and_override_feedback(env, created_adapters):
    env.reset()
    observation, reward, terminated, truncated, info = env.step(np.int64(2))
    assert reward == 0.25 and not terminated and not truncated
    assert info["requested_action_index"] == 2
    assert info["requested_target_green_phase"] == 6
    assert info["applied_target_green_phase"] is None and info["action_status"] == "deferred"
    assert info["valid_actions"] == (0,)
    assert env.simulation_time_seconds == 1
    final, _, terminated, truncated, info = env.step(0)
    assert terminated and not truncated
    assert info["requested_target_green_phase"] == 0
    assert info["applied_target_green_phase"] == 3 and info["applied_action_index"] == 1
    assert info["action_status"] == "overridden"
    assert info["termination_reason"] == "mock_script_exhausted"
    assert env.state is EnvironmentState.DONE and env.get_valid_actions() == ()
    assert created_adapters[-1].state is MockLifecycle.CLOSED
    observation[:] = 88
    np.testing.assert_array_equal(env.get_observation(), final)


@pytest.mark.parametrize("action", [-1, 4, True, np.bool_(True), 1.0, "0"])
def test_invalid_action_does_not_advance_or_release_episode(env, created_adapters, action):
    env.reset()
    with pytest.raises(ActionError):
        env.step(action)
    assert env.simulation_time_seconds == 0
    assert created_adapters[-1].state is MockLifecycle.RUNNING


def test_unavailable_action_and_empty_mask_do_not_advance(env, created_adapters):
    env.reset()
    env.step(0)
    with pytest.raises(ActionError, match="unavailable"):
        env.step(3)
    assert env.simulation_time_seconds == 1
    mock = created_adapters[-1]
    mock.frames = (mock.frames[0], replace(mock.frames[1], valid_actions=()), mock.frames[2])
    assert env.get_valid_actions() == ()
    with pytest.raises(ActionError, match="unavailable"):
        env.step(0)
    assert env.simulation_time_seconds == 1


def test_configurable_action_mapping_is_reused(make_env, config, frames, created_adapters):
    changed = replace(config, provisional_ai=replace(config.provisional_ai, action_mapping=(9, 6, 3, 0)))
    # Factory and environment must use the same configuration.
    from rl_engine.adapters.mock import MockSimulationAdapter
    def factory():
        mock = MockSimulationAdapter(changed, frames)
        created_adapters.append(mock)
        return mock
    env = make_env(config=changed, adapter_factory=factory)
    env.reset()
    assert env.step(0)[4]["requested_target_green_phase"] == 9


def test_reproducible_resets_close_old_instances(env, created_adapters):
    first, info = env.reset(seed=101)
    first_step = env.step(2)
    second, second_info = env.reset()
    second_step = env.step(2)
    np.testing.assert_array_equal(first, second)
    np.testing.assert_array_equal(first_step[0], second_step[0])
    assert first_step[1:4] == second_step[1:4]
    assert info["seed"] == second_info["seed"] == 101
    assert first_step[4]["simulation_time_seconds"] == second_step[4]["simulation_time_seconds"]
    assert created_adapters[0].state is MockLifecycle.CLOSED
    env.reset(seed=202, options={"scenario": "medium"})
    assert created_adapters[-1].seed == 202
    assert created_adapters[-1].scenario == "medium"


@pytest.mark.parametrize("context", [EpisodeContext.TRAINING, EpisodeContext.VALIDATION])
def test_reserved_seeds_and_explicit_context_seed_lists(make_env, config, context, created_adapters):
    for seed in (1, 2, 3):
        with pytest.raises(ConfigurationError, match="Reserved"):
            make_env(context=context, default_seed=seed)
    with pytest.raises(ConfigurationError, match="explicitly configured"):
        make_env(context=context, default_seed=101)
    assert created_adapters == []
    protocol = replace(config.experiment_protocol, training_seeds=(101,), validation_seeds=(201,))
    configured = replace(config, experiment_protocol=protocol)
    seed = 101 if context is EpisodeContext.TRAINING else 201
    env = make_env(config=configured, context=context, default_seed=seed)
    env.reset()
    original = created_adapters[-1]
    for forbidden in (1, 2, 3, 201 if seed == 101 else 101):
        with pytest.raises(ConfigurationError):
            env.reset(seed=forbidden)
    assert original.state is MockLifecycle.RUNNING and env.state is EnvironmentState.ACTIVE


def test_evaluation_seed_context_is_separate(make_env):
    with pytest.raises(ConfigurationError, match="reserved"):
        make_env(context=EpisodeContext.EVALUATION, default_seed=101)
    env = make_env(context=EpisodeContext.EVALUATION, default_seed=1)
    assert env.reset()[1]["seed"] == 1  # Only scripted mock; no final traffic experiment.


def test_time_limit_truncates_without_a_terminal_condition(make_env, created_adapters):
    env = make_env(time_limit_seconds=1)
    env.reset()
    _, _, terminated, truncated, info = env.step(0)
    assert not terminated and truncated
    assert info["time_limit_reached"] and not info["adapter_terminated"]
    assert info["termination_reason"] == "simulation_time_limit"
    assert created_adapters[-1].state is MockLifecycle.CLOSED
    with pytest.raises(LifecycleError):
        env.step(0)
    assert env.reset()[0][-1] == 0


def test_simultaneous_terminal_and_time_limit_preserve_both_flags(make_env):
    env = make_env(time_limit_seconds=2)
    env.reset()
    env.step(0)
    result = env.step(0)
    assert result[2:4] == (True, True)
    assert result[4]["adapter_terminated"] and result[4]["time_limit_reached"]


def test_adapter_truncation_is_preserved(env, created_adapters, monkeypatch):
    env.reset()
    mock = created_adapters[-1]
    advance = mock.advance
    monkeypatch.setattr(mock, "advance", lambda: replace(advance(), truncated=True, termination_reason="synthetic_external_stop"))
    _, _, terminated, truncated, info = env.step(0)
    assert not terminated and truncated
    assert info["adapter_truncated"] and not info["time_limit_reached"]
    assert info["termination_reason"] == "synthetic_external_stop"


def test_invalid_lifecycle_and_idempotent_close(env, created_adapters):
    for operation in (lambda: env.step(0), env.get_observation, env.get_valid_actions):
        with pytest.raises(LifecycleError):
            operation()
    env.reset()
    env.step(0)
    env.step(0)
    with pytest.raises(LifecycleError):
        env.step(0)
    env.reset()
    env.close()
    env.close()
    assert created_adapters[-1].state is MockLifecycle.CLOSED
    with pytest.raises(LifecycleError):
        env.reset()
    with pytest.raises(LifecycleError):
        env.step(0)


@pytest.mark.parametrize("operation", ["initialize", "reset", "advance", "request_action", "get_valid_actions"])
def test_adapter_failure_propagates_and_releases_resources(make_env, adapter_factory, created_adapters, operation):
    def factory():
        mock = adapter_factory()
        if operation in ("initialize", "reset"):
            mock.fail_on = frozenset({operation})
        return mock
    env = make_env(adapter_factory=factory)
    if operation in ("initialize", "reset"):
        with pytest.raises(AdapterError, match="MOCK injected"):
            env.reset()
    else:
        env.reset()
        created_adapters[-1].fail_on = frozenset({operation})
        with pytest.raises(AdapterError, match="MOCK injected"):
            env.step(0)
    assert env.state is EnvironmentState.FAILED
    assert created_adapters[-1].state is MockLifecycle.CLOSED
    if operation not in ("initialize", "reset"):
        env.reset(seed=202)


def test_bad_observation_after_advance_closes_adapter(env, created_adapters):
    env.reset()
    mock = created_adapters[-1]
    changed = replace(mock.frames[1].observation, schema_version="incompatible")
    mock.frames = (mock.frames[0], replace(mock.frames[1], observation=changed), mock.frames[2])
    with pytest.raises(ObservationError, match="version mismatch"):
        env.step(0)
    assert mock.state is MockLifecycle.CLOSED and env.state is EnvironmentState.FAILED


def test_reset_observation_failure_closes_partially_initialized_adapter(make_env, adapter_factory, created_adapters):
    def factory():
        mock = adapter_factory()
        changed = replace(mock.frames[0].observation, schema_version="incompatible")
        mock.frames = (replace(mock.frames[0], observation=changed), *mock.frames[1:])
        return mock
    env = make_env(adapter_factory=factory)
    with pytest.raises(ObservationError, match="version mismatch"):
        env.reset()
    assert env.state is EnvironmentState.FAILED
    assert created_adapters[-1].state is MockLifecycle.CLOSED


def test_time_must_advance_and_action_feedback_must_match(env, created_adapters, monkeypatch):
    env.reset()
    mock = created_adapters[-1]
    advance = mock.advance
    monkeypatch.setattr(mock, "advance", lambda: replace(advance(), observation=mock.frames[0].observation))
    with pytest.raises(ObservationError, match="strictly increase"):
        env.step(0)
    assert mock.state is MockLifecycle.CLOSED
    env.reset()
    mock = created_adapters[-1]
    advance = mock.advance
    def mismatch():
        result = advance()
        changed = replace(result.feedback.requested, target_green_phase=9)
        return replace(result, feedback=replace(result.feedback, requested=changed))
    monkeypatch.setattr(mock, "advance", mismatch)
    with pytest.raises(AdapterError, match="does not match"):
        env.step(0)
    assert mock.state is MockLifecycle.CLOSED


def test_invalid_reset_input_preserves_running_episode(env, created_adapters):
    env.reset()
    for arguments in (dict(seed=True), dict(seed=-1), dict(options={"scenario": "unknown"}), dict(options={"warmup": 300})):
        with pytest.raises(ConfigurationError):
            env.reset(**arguments)
    assert len(created_adapters) == 1 and created_adapters[0].state is MockLifecycle.RUNNING
    assert env.state is EnvironmentState.ACTIVE


def test_synthetic_reward_is_explicit_and_replaceable(make_env, created_adapters):
    class RecordingReward:
        is_synthetic = True
        def __init__(self):
            self.inputs = []
        def calculate(self, previous, transition):
            self.inputs.append((previous, transition))
            return -7.5  # Arbitrary interface test value, not traffic performance.
    reward = RecordingReward()
    env = make_env(reward=reward)
    env.reset()
    assert env.step(2)[1] == -7.5
    previous, transition = reward.inputs[0]
    assert previous.simulation_time_seconds == 0
    assert transition.feedback.requested.target_green_phase == 6
    with pytest.raises(ConfigurationError):
        SyntheticConstantReward(float("nan"))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), True, [1]])
def test_invalid_reward_output_fails_and_closes_adapter(make_env, created_adapters, value):
    class InvalidReward:
        is_synthetic = True
        def calculate(self, previous, transition):
            return value
    env = make_env(reward=InvalidReward())
    env.reset()
    with pytest.raises(RewardError, match="finite real scalar"):
        env.step(0)
    assert created_adapters[-1].state is MockLifecycle.CLOSED


def test_primary_and_cleanup_failures_are_both_visible(env, created_adapters):
    env.reset()
    mock = created_adapters[-1]
    mock.fail_on = frozenset({"advance", "close"})
    with pytest.raises(ExceptionGroup) as caught:
        env.step(0)
    assert len(caught.value.exceptions) == 2
    assert "advance" in str(caught.value.exceptions[0]) and "close" in str(caught.value.exceptions[1])
    assert env.state is EnvironmentState.FAILED
    mock.fail_on = frozenset()
    env.close()  # A failed close retains its handle for an explicit retry.
    assert mock.state is MockLifecycle.CLOSED


def test_context_manager_closes_after_user_exception(env, created_adapters):
    with pytest.raises(RuntimeError, match="caller failure"):
        with env:
            env.reset()
            raise RuntimeError("caller failure")
    assert env.state is EnvironmentState.CLOSED
    assert created_adapters[-1].state is MockLifecycle.CLOSED


def test_close_failure_retains_handle_for_retry(env, created_adapters):
    env.reset()
    mock = created_adapters[-1]
    mock.fail_on = frozenset({"close"})
    with pytest.raises(AdapterError, match="close"):
        env.close()
    assert env.state is EnvironmentState.FAILED
    mock.fail_on = frozenset()
    env.close()
    assert env.state is EnvironmentState.CLOSED and mock.state is MockLifecycle.CLOSED


def test_context_body_and_cleanup_errors_are_both_visible(env, created_adapters):
    with pytest.raises(ExceptionGroup) as caught:
        with env:
            env.reset()
            created_adapters[-1].fail_on = frozenset({"close"})
            raise RuntimeError("caller failure")
    assert isinstance(caught.value.exceptions[0], RuntimeError)
    assert isinstance(caught.value.exceptions[1], AdapterError)
    created_adapters[-1].fail_on = frozenset()
    env.close()


def test_synthetic_labels_prevent_accidental_production_use(make_env, schema, adapter_factory, created_adapters):
    env = make_env(schema=replace(schema, is_synthetic=False))
    with pytest.raises(ConfigurationError, match="labels must agree"):
        env.reset()
    assert created_adapters[-1].state is MockLifecycle.CLOSED
    def mislabeled_factory():
        mock = adapter_factory()
        mock.is_mock = False
        return mock
    env = make_env(schema=replace(schema, is_synthetic=False), adapter_factory=mislabeled_factory)
    with pytest.raises(ConfigurationError, match="Synthetic reward"):
        env.reset()
    assert created_adapters[-1].state is MockLifecycle.CLOSED


def test_gymnasium_checker_with_synthetic_adapter(make_env, config, frames, created_adapters):
    from rl_engine.adapters.mock import MockSimulationAdapter
    # Gymnasium's checker samples unmasked actions. Use explicitly unrestricted
    # synthetic frames here; separate tests retain and verify restrictive masks.
    def factory():
        unrestricted = tuple(replace(frame, valid_actions=(0, 1, 2, 3)) for frame in frames)
        mock = MockSimulationAdapter(config, unrestricted)
        created_adapters.append(mock)
        return mock
    check_env(make_env(adapter_factory=factory), skip_render_check=True)


def test_installed_environment_is_importable_without_source_path(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-c", "from rl_engine.environment import TrafficSignalEnv, ObservationSchema; from rl_engine.rewards import RewardCalculator"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=False,
    )
    assert result.returncode == 0, result.stderr

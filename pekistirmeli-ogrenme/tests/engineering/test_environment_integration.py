from dataclasses import replace
import subprocess
import sys

import numpy as np
import pytest

from rl_engine.adapters.mock import MockLifecycle, MockSimulationAdapter
from rl_engine.environment import EpisodeContext, TrafficSignalEnv
from rl_engine.errors import ActionError, ConfigurationError, RewardError
from rl_engine.rewards import CandidateWeightedReward


def test_candidate_pipeline_integrates_with_existing_mock_environment(config, candidate, candidate_frames):
    created = []
    def factory():
        adapter = MockSimulationAdapter(config, candidate_frames)
        created.append(adapter)
        return adapter
    with TrafficSignalEnv(config, factory, candidate.schema, CandidateWeightedReward(candidate.reward),
                          scenario="medium", context=EpisodeContext.MOCK_TEST, default_seed=101,
                          time_limit_seconds=None) as env:
        initial, info = env.reset()
        assert info["observation_dimension"] == env.observation_space.shape[0] == candidate.schema.dimension
        assert info["action_count"] == env.action_space.n == 4
        assert info["observation_schema_version"] == "synthetic-state-v1"
        assert info["measurement_schema_version"] == "synthetic-measurements-v2"
        first = env.step(1)
        assert first[1] == pytest.approx(-1.9)
        assert first[4]["action_status"] == "deferred" and first[4]["applied_target_green_phase"] is None
        assert first[4]["reward_breakdown"]["components"]["switching"]["raw_value"] == 0
        with pytest.raises(ActionError):
            env.step(1)  # Adapter now permits only actions 0 and 2.
        final = env.step(2)
        assert final[1] == pytest.approx(-1.7) and final[2:4] == (True, False)
        assert final[4]["requested_target_green_phase"] == 6
        assert final[4]["applied_target_green_phase"] == 3
        assert final[4]["reward_breakdown"]["components"]["switching"]["raw_value"] == 1
        assert created[-1].state is MockLifecycle.CLOSED
        again, _ = env.reset()
        np.testing.assert_array_equal(initial, again)
        assert env.step(1)[1] == first[1]
        first[4]["reward_breakdown"]["components"]["waiting"]["raw_value"] = 999
        assert env.step(2)[4]["reward_breakdown"]["components"]["waiting"]["raw_value"] == 24


def test_reward_failure_preserves_existing_cleanup(config, candidate, candidate_frames):
    frames = (candidate_frames[0], replace(candidate_frames[1], observation=replace(candidate_frames[1].observation, throughput_vehicles=None)), candidate_frames[2])
    mock = MockSimulationAdapter(config, frames)
    with TrafficSignalEnv(config, lambda: mock, candidate.schema, CandidateWeightedReward(candidate.reward),
                          scenario="low", context=EpisodeContext.MOCK_TEST, default_seed=101,
                          time_limit_seconds=None) as env:
        env.reset()
        with pytest.raises(RewardError, match="throughput"):
            env.step(1)
        assert mock.state is MockLifecycle.CLOSED


@pytest.mark.parametrize("context", [EpisodeContext.TRAINING, EpisodeContext.VALIDATION])
def test_candidate_keeps_reserved_seed_policy(config, candidate, context):
    for seed in (1, 2, 3):
        with pytest.raises(ConfigurationError, match="Reserved"):
            TrafficSignalEnv(config, lambda: None, candidate.schema, CandidateWeightedReward(candidate.reward),
                             scenario="low", context=context, default_seed=seed, time_limit_seconds=None)


def test_installed_candidate_components_are_importable(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-c", "from rl_engine.actions import ActionCodec; from rl_engine.candidate_config import load_candidate_config; from rl_engine.environment import NormalizationSpec; from rl_engine.rewards import CandidateWeightedReward"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=False,
    )
    assert result.returncode == 0, result.stderr

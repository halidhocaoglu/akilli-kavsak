from dataclasses import replace
import subprocess
import sys

import numpy as np
import torch

from rl_engine.adapters.mock import MockLifecycle, MockSimulationAdapter
from rl_engine.dqn import DQNAgent, ReplayTransition
from rl_engine.environment import EpisodeContext, TrafficSignalEnv
from rl_engine.rewards import SyntheticConstantReward


def test_bounded_mock_integration_uses_environment_dimensions(config, frames, dqn_schema, dqn_config):
    created = []
    def factory():
        mock = MockSimulationAdapter(config, frames)
        created.append(mock)
        return mock
    with TrafficSignalEnv(config, factory, dqn_schema, SyntheticConstantReward(0.25),
                          scenario="low", context=EpisodeContext.MOCK_TEST, default_seed=101,
                          time_limit_seconds=None) as env:
        settings = replace(dqn_config, epsilon_start=1, epsilon_minimum=1)
        agent = DQNAgent.from_env(env, settings, seed=101)
        assert agent.online.observation_dimension == env.observation_space.shape[0] == 2
        assert agent.online.action_count == env.action_space.n == 4
        observation, info = env.reset()
        for _ in range(2):  # One scripted episode, not a training orchestrator.
            mask = info["action_mask"]
            selected = agent.select_action(observation, mask)
            next_observation, reward, terminal, truncated, info = env.step(selected)
            agent.remember(ReplayTransition(
                observation, selected, reward, next_observation, terminal, truncated,
                mask, info["action_mask"], "final" if terminal or truncated else "step"),
                requested_action_index=info["requested_action_index"])
            observation = next_observation
        assert terminal and not truncated and created[-1].state is MockLifecycle.CLOSED
        assert agent.replay.transition(1).action == 0
        assert info["applied_action_index"] == 1  # Override is not the replayed action.
        before = [parameter.detach().clone() for parameter in agent.online.parameters()]
        metrics = agent.optimize()
        assert np.isfinite(metrics.loss) and metrics.optimizer_step == 1
        assert any(not torch.equal(old, new) for old, new in zip(before, agent.online.parameters()))


def test_installed_dqn_package_import(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-c", "from rl_engine.dqn import DQNAgent, QNetwork, ReplayBuffer, bellman_targets"],
        cwd=tmp_path, capture_output=True, text=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stderr

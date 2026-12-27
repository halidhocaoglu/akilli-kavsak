from dataclasses import replace

import numpy as np
import pytest
import torch

from rl_engine.dqn import bellman_targets
from rl_engine.errors import DQNError, ReplayError


def test_bellman_targets_match_manual_standard_dqn_math():
    rewards = torch.tensor([1.0, 2.0, 3.0, 4.0], requires_grad=True)
    terminal = torch.tensor([False, True, False, True])
    masks = torch.tensor([[True, False, True], [False, False, False],
                          [False, True, False], [False, False, False]])
    next_q = torch.tensor([[4.0, 100.0, 2.0], [float("nan")] * 3,
                           [9.0, 6.0, 100.0], [float("inf")] * 3], requires_grad=True)
    targets = bellman_targets(rewards, terminal, masks, next_q, 0.5)
    torch.testing.assert_close(targets, torch.tensor([3.0, 2.0, 6.0, 4.0]))
    assert not targets.requires_grad and targets.grad_fn is None
    assert next_q.grad is None and rewards.grad is None


def test_bootstrap_mask_and_nonfinite_validation():
    reward = torch.tensor([1.0])
    mask = torch.tensor([[False, False]])
    with pytest.raises(DQNError, match="non-empty"):
        bellman_targets(reward, torch.tensor([False]), mask, torch.zeros(1, 2), 0.99)
    torch.testing.assert_close(bellman_targets(reward, torch.tensor([True]), mask, torch.full((1, 2), torch.nan), 0.99), reward)
    torch.testing.assert_close(bellman_targets(reward, torch.tensor([False]), mask, torch.full((1, 2), torch.nan), 0), reward)
    with pytest.raises(DQNError, match="finite"):
        bellman_targets(reward, torch.tensor([False]), torch.ones(1, 2, dtype=torch.bool), torch.full((1, 2), torch.inf), 0.5)
    with pytest.raises(DQNError, match="overflow"):
        bellman_targets(torch.tensor([3e38]), torch.tensor([False]), torch.ones(1, 2, dtype=torch.bool), torch.full((1, 2), 3e38), 1)
    with pytest.raises(DQNError, match="boolean"):
        bellman_targets(reward, torch.tensor([0]), mask, torch.zeros(1, 2), 0.99)


def fixed_bias(network, values):
    with torch.no_grad():
        for parameter in network.parameters():
            parameter.zero_()
        network.layers[-1].bias.copy_(torch.tensor(values, device=network.device))


def test_selected_action_gather_huber_standard_target_and_gradient_clip(make_agent, dqn_config, make_transition):
    agent = make_agent(config=replace(dqn_config, gamma=0.5, gradient_clip_norm=0.1))
    fixed_bias(agent.online, [1.0, 10.0, 100.0])
    # Online's valid greedy action is 2, but TARGET's maximum is action 0.
    # This proves standard DQN rather than Double DQN's online argmax target.
    fixed_bias(agent.target, [8.0, 20.0, 4.0])
    agent.remember(make_transition(action=0, reward=1, next_action_mask=np.array([True, False, True])))
    agent.remember(make_transition(1, action=1, reward=2, terminated=True,
                                   next_observation_source="final", next_action_mask=np.zeros(3, dtype=np.bool_)))
    before = [parameter.detach().clone() for parameter in agent.online.parameters()]
    target_before = [parameter.detach().clone() for parameter in agent.target.parameters()]
    metrics = agent.optimize()
    # Selected Q=[1,10], targets=[1+.5*8,2]=[5,2]; mean Huber=(3.5+7.5)/2.
    assert metrics.loss == pytest.approx(5.5)
    assert metrics.selected_q_mean == pytest.approx(5.5)
    assert metrics.target_mean == pytest.approx(3.5)
    assert metrics.gradient_norm > 0.1 and metrics.clipped_gradient_norm <= 0.100001
    assert metrics.optimizer_step == 1 and not metrics.target_synchronized
    assert any(not torch.equal(old, new) for old, new in zip(before, agent.online.parameters()))
    assert all(torch.equal(old, new) for old, new in zip(target_before, agent.target.parameters()))
    assert agent.online.layers[-1].bias[2].item() == 100  # Unselected output is not substituted.
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in agent.target.parameters())
    print(f"SYNTHETIC_DQN_UPDATE loss={metrics.loss:.6f} selected_q_mean={metrics.selected_q_mean:.6f} "
          f"target_mean={metrics.target_mean:.6f} gradient_norm={metrics.gradient_norm:.6f} "
          f"clipped_norm={metrics.clipped_gradient_norm:.6f} optimizer_steps={metrics.optimizer_step} parameters_changed=True")


def test_initial_independence_and_optimizer_step_target_schedule(agent, make_transition):
    assert all(torch.equal(left, right) and left.data_ptr() != right.data_ptr()
               for left, right in zip(agent.online.parameters(), agent.target.parameters()))
    optimized = {id(parameter) for group in agent.optimizer.param_groups for parameter in group["params"]}
    assert optimized == {id(parameter) for parameter in agent.online.parameters()}
    assert not optimized & {id(parameter) for parameter in agent.target.parameters()}
    with pytest.raises(ReplayError, match="Minimum replay"):
        agent.optimize()
    agent.remember(make_transition())
    agent.remember(make_transition(1))
    before = [parameter.detach().clone() for parameter in agent.target.parameters()]
    assert not agent.optimize().target_synchronized
    assert all(torch.equal(old, new) for old, new in zip(before, agent.target.parameters()))
    assert agent.optimize().target_synchronized
    assert agent.optimizer_steps == 2 and agent.decision_steps == 0
    assert all(torch.equal(left, right) for left, right in zip(agent.online.parameters(), agent.target.parameters()))


def test_terminal_rows_never_evaluate_target_network(agent, make_transition, monkeypatch):
    for index in range(2):
        agent.remember(make_transition(index, terminated=True, next_observation_source="final", next_action_mask=np.zeros(3, dtype=np.bool_)))
    def forbidden(*args, **kwargs):
        raise AssertionError("Terminal rows must not run target forward or masked maxima")
    monkeypatch.setattr(agent.target, "forward", forbidden)
    assert np.isfinite(agent.optimize().loss)


def test_time_limit_truncation_bootstraps_when_final_data_is_available(make_agent, dqn_config, make_transition):
    agent = make_agent(config=replace(dqn_config, gamma=0.5))
    fixed_bias(agent.online, [0, 0, 0])
    fixed_bias(agent.target, [2, 50, 4])
    for index in range(2):
        agent.remember(make_transition(index, reward=1, truncated=True, next_observation_source="final",
                                       next_action_mask=np.array([True, False, True])))
    metrics = agent.optimize()
    assert metrics.target_mean == 3  # 1 + .5*4, not 1 and not 1 + .5*50.


def test_nonfinite_gradients_are_rejected_before_optimizer_step(agent, make_transition):
    agent.remember(make_transition())
    agent.remember(make_transition(1))
    before = [parameter.detach().clone() for parameter in agent.online.parameters()]
    handle = agent.online.layers[-1].bias.register_hook(lambda gradient: torch.full_like(gradient, torch.nan))
    try:
        with pytest.raises(DQNError, match="gradients"):
            agent.optimize()
    finally:
        handle.remove()
    assert agent.optimizer_steps == 0 and not agent.optimizer.state
    assert all(torch.equal(old, new) for old, new in zip(before, agent.online.parameters()))
    assert all(parameter.grad is None for parameter in agent.online.parameters())


def test_nonfinite_loss_parameters_and_optimizer_state_are_detected(agent, make_transition, monkeypatch):
    agent.remember(make_transition())
    agent.remember(make_transition(1))
    class InvalidLoss(torch.nn.Module):
        def forward(self, predicted, targets):
            return predicted.sum() * torch.nan
    monkeypatch.setattr(agent, "loss_function", InvalidLoss())
    with pytest.raises(DQNError, match="Huber loss"):
        agent.optimize()
    assert agent.optimizer_steps == 0
    parameter = next(agent.target.parameters())
    saved = parameter.detach().clone()
    with torch.no_grad():
        parameter.fill_(torch.nan)
    with pytest.raises(DQNError, match="target network parameters"):
        agent.optimize()
    with torch.no_grad():
        parameter.copy_(saved)
    agent.optimizer.state[next(agent.online.parameters())]["test_state"] = torch.tensor(torch.inf)
    with pytest.raises(DQNError, match="Adam optimizer state"):
        agent.optimize()


def test_failed_optimizer_step_is_fail_stop(agent, make_transition, monkeypatch):
    agent.remember(make_transition())
    agent.remember(make_transition(1))
    def corrupt():
        with torch.no_grad():
            next(agent.online.parameters()).fill_(torch.inf)
    monkeypatch.setattr(agent.optimizer, "step", corrupt)
    with pytest.raises(DQNError, match="must be rebuilt"):
        agent.optimize()
    assert agent.optimizer_steps == 0 and agent.state_dict()["optimization_failed"]
    with pytest.raises(DQNError, match="prior optimizer"):
        agent.optimize()


def test_manual_mixed_terminal_truncated_huber_delta_two(make_agent, dqn_config, make_transition):
    agent = make_agent(config=replace(dqn_config, batch_size=3, minimum_replay_size=3,
                                      gamma=0.5, huber_delta=2, gradient_clip_norm=10))
    fixed_bias(agent.online, [1, -2, 4])
    fixed_bias(agent.target, [-4, 50, -2])
    agent.remember(make_transition(action=0, reward=2, next_action_mask=np.array([True, False, True])))
    agent.remember(make_transition(1, action=1, reward=-1, terminated=True,
                                   next_observation_source="final", next_action_mask=np.zeros(3, dtype=bool)))
    agent.remember(make_transition(2, action=2, reward=1, truncated=True,
                                   next_observation_source="final", next_action_mask=np.array([True, False, False])))
    metrics = agent.optimize()
    # Hand calculation: targets=[1,-1,-1], residuals=[0,-1,5].
    # Huber(delta=2)=[0, 0.5, 8]; mean=17/6. Bias gradient=[0,-1/3,2/3].
    assert metrics.loss == pytest.approx(17 / 6)
    assert metrics.target_mean == pytest.approx(-1 / 3)
    assert metrics.selected_q_mean == pytest.approx(1)
    assert metrics.gradient_norm == pytest.approx(5**0.5 / 3)
    assert all(parameter.grad is None for parameter in agent.target.parameters())


def test_interrupted_optimizer_is_fail_stop(agent, make_transition, monkeypatch):
    agent.remember(make_transition())
    agent.remember(make_transition(1))
    step = agent.optimizer.step
    def interrupted():
        step()
        raise KeyboardInterrupt()
    monkeypatch.setattr(agent.optimizer, "step", interrupted)
    with pytest.raises(KeyboardInterrupt):
        agent.optimize()
    assert agent.state_dict()["optimization_failed"]
    assert all(parameter.grad is None for parameter in agent.online.parameters())
    with pytest.raises(DQNError, match="prior optimizer"):
        agent.optimize()


def test_partial_target_sync_is_fail_stop(agent, make_transition, monkeypatch):
    agent.remember(make_transition())
    agent.remember(make_transition(1))
    agent.optimize()  # The next optimizer step is scheduled to synchronize.
    def interrupted_copy(state):
        with torch.no_grad():
            next(agent.target.parameters()).add_(1)
        raise RuntimeError("synthetic partial target copy")
    monkeypatch.setattr(agent.target, "load_state_dict", interrupted_copy)
    with pytest.raises(DQNError, match="synchronization"):
        agent.optimize()
    assert agent.state_dict()["optimization_failed"]
    with pytest.raises(DQNError, match="prior optimizer"):
        agent.optimize()

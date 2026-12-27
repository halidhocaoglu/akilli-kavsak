from dataclasses import replace

import numpy as np
import pytest
import torch

from rl_engine.environment import EpisodeContext
from rl_engine.errors import ActionError, ConfigurationError, DQNError, LifecycleError, ObservationError, ReplayError


def test_random_and_greedy_actions_respect_masks_and_schedule(make_agent, dqn_config):
    agent = make_agent(config=replace(dqn_config, epsilon_start=1, epsilon_minimum=1))
    observation = np.array([1, 0], dtype=np.float32)
    mask = np.array([True, False, True])
    choices = [agent.select_action(observation, mask) for _ in range(20)]
    assert set(choices).issubset({0, 2}) and agent.decision_steps == 20
    with torch.no_grad():
        for parameter in agent.online.parameters():
            parameter.zero_()
        agent.online.layers[-1].bias.copy_(torch.tensor([1.0, 100.0, 2.0]))
    assert agent.predict(observation, mask) == 2
    assert agent.decision_steps == 20
    scheduled = make_agent()
    scheduled.select_action(observation, np.array([False, True, False]))
    assert scheduled.decision_steps == 1 and scheduled.epsilon == pytest.approx(0.905)


def test_invalid_observations_and_masks_do_not_advance_epsilon(agent):
    observation = np.array([1, 0], dtype=np.float32)
    before = agent.decision_steps
    for mask in (np.zeros(3, dtype=np.bool_), np.ones(2, dtype=np.bool_), np.ones(3, dtype=np.int64)):
        with pytest.raises(ActionError):
            agent.select_action(observation, mask)
    with pytest.raises(ObservationError):
        agent.predict(np.array([np.nan, 0], dtype=np.float32), np.ones(3, dtype=np.bool_))
    assert agent.decision_steps == before
    with torch.no_grad():
        agent.online.layers[-1].bias.fill_(torch.inf)
    with pytest.raises(DQNError, match="non-finite"):
        agent.predict(observation, np.ones(3, dtype=np.bool_))


def test_reproducible_agent_initialization_exploration_and_replay(make_agent, make_transition, nested_equal):
    one, two = make_agent(), make_agent()
    observation = np.array([1, 0], dtype=np.float32)
    mask = np.array([True, False, True])
    assert [one.select_action(observation, mask) for _ in range(5)] == [two.select_action(observation, mask) for _ in range(5)]
    for index in range(4):
        one.remember(make_transition(index))
        two.remember(make_transition(index))
    nested_equal(one.state_dict(), two.state_dict())
    np.testing.assert_array_equal(one.replay.sample(2).observations, two.replay.sample(2).observations)
    assert one.optimize() == two.optimize()


def test_predict_does_not_mutate_any_training_state(agent, make_transition, nested_equal):
    agent.remember(make_transition())
    agent.remember(make_transition(1))
    agent.optimize()  # Include initialized Adam moments and existing gradients.
    before = agent.state_dict()
    gradients = [parameter.grad.clone() if parameter.grad is not None else None for parameter in agent.online.parameters()]
    mode = agent.online.training
    rng = torch.random.get_rng_state().clone()
    observation = np.array([1, 0], dtype=np.float32)
    mask = np.array([True, True, False])
    assert agent.predict(observation, mask) == agent.predict(observation, mask)
    nested_equal(before, agent.state_dict())
    nested_equal(gradients, [parameter.grad for parameter in agent.online.parameters()])
    assert agent.online.training is mode and torch.equal(rng, torch.random.get_rng_state())
    # Exported state also cannot mutate the agent or replay accidentally.
    before["online"][next(iter(before["online"]))].fill_(123)
    before["replay"]["transitions"][0]["observation"][:] = 99
    assert agent.replay.transition(0).observation[0] == 0
    assert not torch.all(next(agent.online.parameters()) == 123)


@pytest.mark.parametrize("context", [EpisodeContext.TRAINING, EpisodeContext.VALIDATION])
def test_reserved_seeds_and_context_seed_membership(make_agent, config, context):
    for seed in (1, 2, 3):
        with pytest.raises(ConfigurationError, match="Reserved"):
            make_agent(context=context, seed=seed)
    with pytest.raises(ConfigurationError, match="explicitly configured"):
        make_agent(context=context, seed=101)
    protocol = replace(config.experiment_protocol, training_seeds=(101,), validation_seeds=(201,))
    seed = 101 if context is EpisodeContext.TRAINING else 201
    assert make_agent(context=context, seed=seed, protocol=protocol).seed == seed


@pytest.mark.parametrize("context,seed", [(EpisodeContext.VALIDATION, 201), (EpisodeContext.EVALUATION, 1)])
def test_validation_and_evaluation_are_inference_only(make_agent, make_transition, config, context, seed):
    protocol = replace(config.experiment_protocol, training_seeds=(101,), validation_seeds=(201,))
    agent = make_agent(context=context, seed=seed, protocol=protocol)
    with pytest.raises(LifecycleError, match="inference-only"):
        agent.remember(make_transition())
    with pytest.raises(LifecycleError, match="inference-only"):
        agent.optimize()
    with pytest.raises(LifecycleError, match="inference-only"):
        agent.select_action(np.array([1, 0], dtype=np.float32), np.ones(3, dtype=np.bool_))
    assert agent.predict(np.array([1, 0], dtype=np.float32), np.ones(3, dtype=np.bool_)) in range(3)
    assert agent.decision_steps == agent.optimizer_steps == len(agent.replay) == 0


def test_replay_stores_selected_action_instead_of_applied_phase(agent, make_transition):
    transition = make_transition(action=2)
    agent.remember(transition, requested_action_index=2)
    assert agent.replay.transition(0).action == 2
    with pytest.raises(ReplayError, match="requested action"):
        agent.remember(replace(transition, action=1), requested_action_index=2)

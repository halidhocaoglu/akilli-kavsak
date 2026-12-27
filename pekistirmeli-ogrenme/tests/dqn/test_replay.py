from dataclasses import replace

import numpy as np
import pytest

from rl_engine.dqn import ReplayBuffer
from rl_engine.errors import ReplayError


def test_capacity_eviction_and_sampling_readiness(dqn_schema, dqn_actions, make_transition):
    buffer = ReplayBuffer(2, dqn_schema, dqn_actions, seed=101)
    with pytest.raises(ReplayError, match="enough"):
        buffer.sample(1)
    for index in range(3):
        buffer.append(make_transition(index))
    assert len(buffer) == 2 and buffer.insertions == 3
    assert buffer.transition(0).reward == 2 and buffer.transition(1).reward == 3
    with pytest.raises(ReplayError):
        buffer.sample(3)
    batch = buffer.sample(2)
    assert set(batch.rewards) == {2, 3}
    assert batch.observations.shape == (2, dqn_schema.dimension)


def test_replay_input_sample_and_snapshot_mutation_are_isolated(dqn_schema, dqn_actions, make_transition):
    buffer = ReplayBuffer(4, dqn_schema, dqn_actions, seed=101)
    transition = make_transition()
    buffer.append(transition)
    transition.observation[:] = 99
    transition.next_action_mask[:] = False
    assert buffer.transition(0).observation[0] == 0
    assert buffer.transition(0).next_action_mask.all()
    sampled = buffer.sample(1)
    sampled.observations[:] = 88
    buffer.transition(0).observation[:] = 77
    state = buffer.state_dict()
    state["transitions"][0]["observation"][:] = 66
    assert buffer.transition(0).observation[0] == 0


def test_replay_sampling_is_reproducible_and_without_replacement(dqn_schema, dqn_actions, make_transition, nested_equal):
    one = ReplayBuffer(4, dqn_schema, dqn_actions, seed=101)
    two = ReplayBuffer(4, dqn_schema, dqn_actions, seed=101)
    for index in range(4):
        one.append(make_transition(index))
        two.append(make_transition(index))
    first, second = one.sample(3), two.sample(3)
    np.testing.assert_array_equal(first.observations, second.observations)
    assert len(set(first.observations[:, 0])) == 3
    nested_equal(one.state_dict(), two.state_dict())


def test_transition_validation_rejects_invalid_values(dqn_schema, dqn_actions, make_transition):
    buffer = ReplayBuffer(4, dqn_schema, dqn_actions, seed=101)
    valid = make_transition()
    changes = [dict(observation=np.ones(3, dtype=np.float32)), dict(observation=np.ones(2, dtype=np.float64)),
               dict(next_observation=np.array([np.nan, 0], dtype=np.float32)), dict(action=3), dict(action=True),
               dict(reward=float("inf")), dict(reward=True), dict(reward=1e100), dict(terminated=1),
               dict(action_mask=np.array([False, True, True])), dict(next_action_mask=np.ones(3, dtype=np.int64))]
    for change in changes:
        with pytest.raises(ReplayError):
            buffer.append(replace(valid, **change))
    assert len(buffer) == buffer.insertions == 0


def test_terminal_truncated_flags_provenance_and_empty_next_masks(dqn_schema, dqn_actions, make_transition):
    buffer = ReplayBuffer(4, dqn_schema, dqn_actions, seed=101)
    terminal = make_transition(terminated=True, next_observation_source="final", next_action_mask=np.zeros(3, dtype=np.bool_))
    truncated = make_transition(truncated=True, next_observation_source="final")
    buffer.append(terminal)
    buffer.append(truncated)
    batch = buffer.sample(2)
    assert batch.terminated.sum() == 1 and batch.truncated.sum() == 1
    for invalid in (replace(truncated, next_action_mask=np.zeros(3, dtype=np.bool_)),
                    replace(truncated, next_observation_source="reset"),
                    replace(terminal, next_observation_source="step"),
                    make_transition(next_observation_source="final")):
        with pytest.raises(ReplayError):
            buffer.append(invalid)
    buffer.append(replace(terminal, truncated=True))  # Genuine terminal takes precedence over truncation.


def test_sampled_batch_revalidation_catches_mutation(dqn_schema, dqn_actions, make_transition):
    buffer = ReplayBuffer(4, dqn_schema, dqn_actions, seed=101)
    buffer.append(make_transition())
    batch = buffer.sample(1)
    with pytest.raises(ReplayError, match="shape/dtype"):
        buffer.validate_batch(replace(batch, actions=batch.actions.astype(np.float32)))
    batch.rewards[0] = np.nan
    with pytest.raises(ReplayError):
        buffer.validate_batch(batch)

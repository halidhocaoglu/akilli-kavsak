from dataclasses import replace
import json

import numpy as np
import pytest

from rl_engine.environment import EnvironmentState, EpisodeContext
from rl_engine.errors import TrainingError
from rl_engine.training import Trainer
from rl_engine.training.synthetic import synthetic_factory


def events(result):
    from pathlib import Path
    return [json.loads(line) for line in (Path(result["run_directory"]) / "events.jsonl").read_text().splitlines()]


def test_training_schedule_counters_metrics_and_selected_action(make_trainer):
    trainer = make_trainer()
    result = trainer.run()
    assert (result["completed_episodes"], result["environment_steps"], result["optimizer_steps"], result["validation_runs"]) == (4, 8, 7, 2)
    assert result["epsilon"] == 0.1
    records = events(result)
    episodes = [e for e in records if e["event"] == "episode"]
    assert [e["seed"] for e in episodes] == [100, 101, 100, 101]
    steps = [e for e in records if e["event"] == "step"]
    assert all(e["is_synthetic"] for e in records if "is_synthetic" in e)
    assert steps[1]["action_status"] == "overridden" and steps[1]["applied_action"] == 1
    assert trainer.agent.replay.transition(1).action == steps[1]["selected_action"]
    stats = steps[1]["optimization"]
    assert stats["loss"] >= 0 and stats["gradient_norm"] >= 0
    assert "selected_q_mean" in stats and "target_mean" in stats


def test_warmup_update_and_log_frequency(make_trainer):
    result = make_trainer(replay_warmup=4, optimize_every_steps=3, log_every_steps=3).run()
    assert result["optimizer_steps"] == 1  # Only global step 6, after warm-up.
    assert [e["environment_steps"] for e in events(result) if e["event"] == "step"] == [3, 6]


@pytest.mark.parametrize("limits,expected", [
    ({"episodes": 1}, (1, 2)),
    ({"max_environment_steps": 3}, (2, 3)),
    ({"max_episode_steps": 1}, (4, 4)),
])
def test_stopping_limits_and_explicit_trainer_truncation(make_trainer, limits, expected):
    trainer = make_trainer(**limits)
    result = trainer.run()
    assert (result["completed_episodes"], result["environment_steps"]) == expected
    final = trainer.agent.replay.transition(len(trainer.agent.replay) - 1)
    if "episodes" not in limits:
        assert final.truncated and not final.terminated and final.next_action_mask.any()
        assert final.next_observation_source == "final"
    else:
        assert final.terminated and not final.truncated


def test_soft_budget_stops_only_after_complete_episode(make_trainer):
    trainer = make_trainer()
    result = trainer.run(episode_budget=1)
    assert result["environment_steps"] == 2 and result["completed_episodes"] == 1
    assert not result["episode_active"] and result["checkpoint"].endswith("000001.aktrain")
    with pytest.raises(TrainingError, match="new Trainer"):
        trainer.run()


@pytest.mark.parametrize("failure", [RuntimeError("adapter failure"), KeyboardInterrupt()])
def test_cleanup_failure_and_interruption_without_partial_checkpoint(setup, failure):
    base, opened = synthetic_factory(setup), []
    def factory(*args):
        env = base(*args)
        opened.append(env)
        def fail(action):
            raise failure
        env.step = fail
        return env
    trainer = Trainer(setup, factory)
    with pytest.raises(type(failure)):
        trainer.run()
    assert opened[0].state == EnvironmentState.CLOSED
    assert not list(setup.training.run_directory.glob("*.aktrain"))
    logged = [json.loads(line) for line in (setup.training.run_directory / "events.jsonl").read_text().splitlines()]
    assert logged[-1]["event"] in ("failed", "interrupted")


@pytest.mark.parametrize("continuation", [False, True])
def test_environment_truncation_requires_verified_continuation(setup, continuation):
    base, opened = synthetic_factory(setup), []
    def factory(*args):
        env = base(*args)
        if args[2] == EpisodeContext.TRAINING:
            step = env.step
            def truncated(action):
                obs, reward, terminated, _, info = step(action)
                if not terminated:
                    info = dict(info)
                    if continuation:
                        info["continuation_action_mask"] = info["action_mask"].copy()
                    info["action_mask"] = np.zeros(4, dtype=bool)
                    return obs, reward, False, True, info
                return obs, reward, terminated, False, info
            env.step = truncated
        opened.append(env)
        return env
    trainer = Trainer(setup, factory)
    if continuation:
        assert trainer.run()["environment_steps"] == 4
        assert all(trainer.agent.replay.transition(i).truncated for i in range(4))
    else:
        with pytest.raises(TrainingError, match="continuation"):
            trainer.run()
        assert len(trainer.agent.replay) == 0
    assert all(env.state == EnvironmentState.CLOSED for env in opened)


def test_autoreset_uses_explicit_final_observation_and_rejects_missing(make_trainer):
    trainer = make_trainer()
    with synthetic_factory(trainer.setup)("low", 100, EpisodeContext.TRAINING) as env:
        obs, info = env.reset(seed=100)
        final, reward, _, _, next_info = env.step(0)
    next_info = {**next_info, "continuation_action_mask": next_info["action_mask"]}
    auto = {"autoreset": True, "final_observation": final, "final_info": next_info}
    transition = trainer._final_transition(obs, 0, reward, obs, False, True, auto, info["action_mask"], forced=False)
    np.testing.assert_array_equal(transition.next_observation, final)
    assert not np.array_equal(transition.next_observation, obs)
    del auto["final_observation"]
    with pytest.raises(TrainingError, match="Auto-reset"):
        trainer._final_transition(obs, 0, reward, obs, False, True, auto, info["action_mask"], forced=False)


def test_incompatible_factory_rejected_and_closed(setup):
    base, opened = synthetic_factory(setup), []
    def factory(scenario, seed, context):
        env = base(scenario, seed, context)
        env.context = EpisodeContext.MOCK_TEST
        opened.append(env)
        return env
    with pytest.raises(TrainingError, match="Factory"):
        Trainer(setup, factory).run()
    assert opened[0].state == EnvironmentState.CLOSED

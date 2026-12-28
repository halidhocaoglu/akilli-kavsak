"""AI-P4.1: reproduce cross-component contract and failure-path defects."""

from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np
import pytest
import torch

from rl_engine.environment import EnvironmentState
from rl_engine.errors import AdapterError, CheckpointError, TrainingError
from rl_engine.rewards import CandidateWeightedReward, SyntheticConstantReward
from rl_engine.training import Trainer
from rl_engine.training.checkpoint import capture_rng, load_artifact, save_artifact
from rl_engine.training.output import ExperimentWriter
from rl_engine.training.synthetic import synthetic_factory
from .conftest import assert_tree


@pytest.mark.parametrize("replacement", ["constant", "different_weights"])
def test_factory_reward_must_match_checkpoint_candidate(setup, replacement):
    base, opened = synthetic_factory(setup), []
    def factory(*args):
        env = base(*args)
        opened.append(env)
        env.reward = (SyntheticConstantReward(123) if replacement == "constant" else
                      CandidateWeightedReward(replace(setup.candidate.reward,
                          waiting=replace(setup.candidate.reward.waiting, weight=5))))
        return env
    trainer = Trainer(setup, factory)
    with pytest.raises(TrainingError, match="reward configuration"):
        trainer.run(episode_budget=1)
    assert trainer.agent.decision_steps == 0 and len(trainer.agent.replay) == 0
    assert opened[0].state == EnvironmentState.CLOSED
    assert not list(setup.training.run_directory.glob("*.aktrain"))


def autoreset_factory(setup, defect=None):
    base = synthetic_factory(setup)
    def factory(scenario, seed, context):
        env = base(scenario, seed, context)
        step = env.step
        def wrapped(action):
            final, reward, terminated, _, info = step(action)
            assert not terminated  # The mock's first step is an active state.
            final_info = {**info, "continuation_action_mask": info["action_mask"].copy()}
            if defect == "reset_source":
                final_info["next_observation_source"] = "reset"
            elif defect == "evaluation_seed":
                final_info.update(seed=1, context="evaluation")
            reset, reset_info = env.reset(seed=seed)
            return reset, reward, False, True, {**reset_info, "autoreset": True,
                       "final_observation": final, "final_info": final_info}
        env.step = wrapped
        return env
    return factory


@pytest.mark.parametrize("defect", ["reset_source", "evaluation_seed"])
def test_autoreset_final_info_cannot_bypass_provenance_or_seed_policy(setup, defect):
    trainer = Trainer(setup, autoreset_factory(setup, defect))
    with pytest.raises(TrainingError, match="[Rr]eset|context/seed"):
        trainer.run(episode_budget=1)
    assert len(trainer.agent.replay) == 0


def test_autoreset_final_observation_and_feedback_are_used_together(setup):
    trainer = Trainer(setup, autoreset_factory(setup))
    result = trainer.run(episode_budget=1)
    transition = trainer.agent.replay.transition(0)
    assert transition.observation[0] == np.float32(0.5)
    assert transition.next_observation[0] == np.float32(0.55)
    assert transition.truncated and not transition.terminated
    records = [json.loads(line) for line in (Path(result["run_directory"]) / "events.jsonl").read_text().splitlines()]
    logged = next(item for item in records if item["event"] == "step")
    assert logged["action_status"] == "deferred"
    assert logged["requested_target_green_phase"] == setup.candidate.reward.actions.mapping[transition.action]


def test_validation_autoreset_cannot_hide_evaluation_seed_in_final_info(setup):
    trainer = Trainer(setup, autoreset_factory(setup, "evaluation_seed"))
    before, rng = trainer.agent.state_dict(compact_replay=True), capture_rng()
    with pytest.raises(TrainingError, match="context/seed"):
        trainer.validate()
    assert_tree(trainer.agent.state_dict(compact_replay=True), before)
    assert_tree(capture_rng(), rng)


def test_boolean_adam_step_rejected_before_resume_mutates_live_state(make_trainer, tmp_path):
    initial = make_trainer(output_directory=tmp_path / "first").run(episode_budget=1)
    payload = load_artifact(Path(initial["checkpoint"]), "training")
    assert payload["agent"]["optimizer_steps"] == 1
    for values in payload["agent"]["optimizer"]["state"].values():
        values["step"] = torch.tensor(True)
    path = tmp_path / "invalid-step.aktrain"
    save_artifact(path, "training", payload)
    trainer = make_trainer(output_directory=tmp_path / "resume", resume_checkpoint=path)
    before, rng = trainer.agent.state_dict(compact_replay=True), capture_rng()
    with pytest.raises(CheckpointError, match="Adam step"):
        trainer.run()
    assert_tree(trainer.agent.state_dict(compact_replay=True), before)
    assert_tree(capture_rng(), rng)
    assert not trainer.config.run_directory.exists()


def test_reserved_evaluation_seed_cannot_be_restored_as_agent_seed(make_trainer, tmp_path):
    initial = make_trainer(output_directory=tmp_path / "first").run(episode_budget=1)
    payload = load_artifact(Path(initial["checkpoint"]), "training")
    payload["agent"]["seed"] = 1
    path = tmp_path / "evaluation-seed.aktrain"
    save_artifact(path, "training", payload)
    trainer = make_trainer(output_directory=tmp_path / "resume", resume_checkpoint=path)
    with pytest.raises(CheckpointError, match="seed"):
        trainer.run()
    assert trainer.agent.decision_steps == 0 and not trainer.config.run_directory.exists()


@pytest.mark.parametrize("absolute", [False, True])
def test_json_writer_cannot_replace_files_outside_owned_directory(tmp_path, absolute):
    outside = tmp_path / "outside.json"
    outside.write_text("preserve this unrelated file")
    writer = ExperimentWriter(tmp_path / "owned", {})
    name = str(outside) if absolute else "../outside.json"
    with pytest.raises(TrainingError, match="filename"):
        writer.write_json(name, {"overwrite": True})
    assert outside.read_text() == "preserve this unrelated file"
    assert not list(writer.directory.glob(".json-*"))


def test_experiment_output_cannot_be_created_inside_git_metadata(tmp_path):
    repository = tmp_path / "repository"
    subprocess.run(["git", "init", "-q", str(repository)], check=True)
    destination = repository / ".git" / "synthetic-run"
    with pytest.raises(TrainingError, match="Git metadata"):
        ExperimentWriter(destination, {})
    assert not destination.exists()


def test_logging_failure_does_not_hide_primary_adapter_error(setup, monkeypatch):
    base = synthetic_factory(setup)
    def factory(*args):
        env = base(*args)
        adapter_factory = env._factory
        def adapter():
            value = adapter_factory()
            value.fail_on = frozenset({"advance"})
            return value
        env._factory = adapter
        return env
    event = ExperimentWriter.event
    def failing_event(self, kind, **fields):
        if kind == "failed":
            raise OSError("synthetic log disk failure")
        return event(self, kind, **fields)
    monkeypatch.setattr(ExperimentWriter, "event", failing_event)
    with pytest.raises(ExceptionGroup) as caught:
        Trainer(setup, factory).run()
    assert isinstance(caught.value.exceptions[0], AdapterError)
    assert isinstance(caught.value.exceptions[1], OSError)


def test_factory_validation_and_cleanup_errors_are_both_preserved(setup):
    base = synthetic_factory(setup)
    def factory(*args):
        env = base(*args)
        env.scenario = "invalid-scenario"
        def close():
            raise OSError("synthetic close failure")
        env.close = close
        return env
    with pytest.raises(ExceptionGroup) as caught:
        Trainer(setup, factory).run()
    assert isinstance(caught.value.exceptions[0], TrainingError)
    assert isinstance(caught.value.exceptions[1], OSError)

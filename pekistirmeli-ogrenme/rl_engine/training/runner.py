"""Episode-boundary training, deterministic validation, and explicit resume."""

from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import random

import numpy as np
import torch

from ..dqn.agent import DQNAgent
from ..dqn.replay import ReplayTransition
from ..environment import EpisodeContext, TrafficSignalEnv
from ..errors import CheckpointError, ConfigurationError, TrainingError
from ..rewards import CandidateWeightedReward
from .checkpoint import (capture_rng, git_metadata, isolated_rng, load_artifact, restore_agent,
                         restore_rng, save_artifact, software_versions, validate_provenance,
                         validate_rng, validate_validation, validate_weights)
from .config import TrainingSetup
from .output import ExperimentWriter, timestamp


class Trainer:
    def __init__(self, setup: TrainingSetup, environment_factory):
        if not isinstance(setup, TrainingSetup) or not callable(environment_factory):
            raise ConfigurationError("Trainer requires TrainingSetup and an environment factory")
        self.setup, self.config, self.factory = setup, setup.training, environment_factory
        self.agent = DQNAgent(setup.candidate.schema, setup.candidate.reward.actions, self.config.dqn,
                              protocol=setup.ai.experiment_protocol, context=EpisodeContext.TRAINING, seed=self.config.agent_seed)
        self.progress = {"completed_episodes": 0, "environment_steps": 0, "schedule_cursor": 0,
                         "validation_runs": 0, "best_metric": None, "best_episode": None,
                         "episode_active": False}
        self.best = None
        self.writer = None
        self.last_checkpoint = self.best_artifact = None
        self._started = False

    def _compatibility(self):
        return {"training": self.config.compatibility(), "ai": asdict(self.setup.ai),
                "candidate": self.setup.candidate.to_metadata()}

    def _environment(self, scenario, seed, context):
        env = self.factory(scenario, seed, context)
        try:
            if not isinstance(env, TrafficSignalEnv) or env.context != context or env.scenario != scenario or env.schema.to_metadata() != self.agent.schema.to_metadata() or env.actions.to_metadata() != self.agent.actions.to_metadata() or env.config != self.setup.ai or env.reward.is_synthetic != self.config.is_synthetic:
                raise TrainingError("Factory must return a fresh compatible TrafficSignalEnv in the requested context")
            if not isinstance(env.reward, CandidateWeightedReward) or env.reward.config != self.setup.candidate.reward:
                raise TrainingError("Factory reward configuration must match the declared candidate")
        except BaseException as error:
            if callable(getattr(env, "close", None)):
                try:
                    env.close()
                except BaseException as cleanup_error:
                    raise BaseExceptionGroup("Factory validation and environment cleanup both failed", [error, cleanup_error]) from None
            raise
        return env

    def _check_info(self, info, scenario, seed, context):
        if not isinstance(info, dict) or any(info.get(key) != value for key, value in
                (("is_mock", self.config.is_synthetic), ("reward_is_synthetic", self.config.is_synthetic),
                 ("scenario", scenario), ("seed", seed), ("context", context.value))):
            raise TrainingError("Environment information disagrees with run context/seed/synthetic label")

    def _step_payload(self, returned, terminated, truncated, info, *, scenario, seed, context):
        if type(terminated) is not bool or type(truncated) is not bool:
            raise TrainingError("Environment end flags must be booleans")
        done = terminated or truncated
        if not isinstance(info, dict):
            raise TrainingError("Environment step information must be a dictionary")
        if "final_observation" in info or info.get("autoreset", False):
            if not done or "final_observation" not in info or not isinstance(info.get("final_info"), dict):
                raise TrainingError("Auto-reset requires explicit final_observation and final_info")
            returned, info = info["final_observation"], info["final_info"]
        if info.get("next_observation_source") not in (None, "step", "final"):
            raise TrainingError("Reset/unsupported observation source cannot enter replay")
        self._check_info(info, scenario, seed, context)
        return returned, info

    def _final_transition(self, observation, action, reward, returned, terminated, truncated, info, mask, *, forced):
        scenario, seed = self.config.training_pairs[self.progress["schedule_cursor"] % len(self.config.training_pairs)]
        returned, info = self._step_payload(returned, terminated, truncated, info, scenario=scenario,
                                            seed=seed, context=EpisodeContext.TRAINING)
        done = terminated or truncated
        if info.get("requested_action_index") != action:
            raise TrainingError("Step feedback must preserve the selected/requested action index")
        if truncated and not terminated:
            if "continuation_action_mask" not in info:
                raise TrainingError("Truncation requires an explicit verified continuation_action_mask")
            next_mask = info["continuation_action_mask"]
        else:
            next_mask = info["action_mask"]
        if forced and not done:
            # The underlying environment is still active: its returned mask and
            # observation describe the verified continuation at the exact cutoff.
            truncated, next_mask = True, info["action_mask"]
        return ReplayTransition(observation, action, reward, returned, terminated, truncated, mask,
                                next_mask, "final" if terminated or truncated else "step")

    def validate(self) -> dict:
        modes = self.agent.online.training, self.agent.target.training
        episodes = []
        with isolated_rng():
            try:
                self.agent.online.eval(); self.agent.target.eval()
                for scenario, seed in self.config.validation_pairs:
                    with self._environment(scenario, seed, EpisodeContext.VALIDATION) as env:
                        observation, info = env.reset(seed=seed)
                        self._check_info(info, scenario, seed, EpisodeContext.VALIDATION)
                        total = 0.0
                        for length in range(1, self.config.max_episode_steps + 1):
                            action = self.agent.predict(observation, info["action_mask"])
                            observation, reward, terminated, truncated, info = env.step(action)
                            observation, info = self._step_payload(observation, terminated, truncated, info,
                                                scenario=scenario, seed=seed, context=EpisodeContext.VALIDATION)
                            total += reward
                            if terminated or truncated:
                                break
                        episodes.append({"scenario": scenario, "seed": seed, "reward": total, "length": length,
                                         "terminated": terminated, "truncated": truncated or (not terminated and length == self.config.max_episode_steps)})
            finally:
                self.agent.online.train(modes[0]); self.agent.target.train(modes[1])
        return {"mean_reward": float(np.mean([item["reward"] for item in episodes])),
                "mean_length": float(np.mean([item["length"] for item in episodes])),
                "episodes": episodes, "is_synthetic": self.config.is_synthetic,
                "training_episode": self.progress["completed_episodes"]}

    def _select_best(self, validation):
        metric = validation[self.config.model_selection_metric]
        old = self.progress["best_metric"]
        improved = old is None or (metric > old if self.config.model_selection_direction == "maximize" else metric < old)
        if improved:
            self.progress["best_metric"], self.progress["best_episode"] = metric, self.progress["completed_episodes"]
            self.best = {"weights": {key: value.detach().cpu().clone() for key, value in self.agent.online.state_dict().items()},
                         "validation": deepcopy(validation)}
            self._save_best()

    def _save_best(self):
        if self.best is None:
            return
        path = self.writer.directory / f"best-episode-{self.progress['best_episode']:06d}.akmodel"
        save_artifact(path, "inference", {"versions": software_versions(), "candidate": self.setup.candidate.to_metadata(),
                      "dqn": self.config.dqn.to_metadata(), "git": git_metadata(Path(__file__).parent), "created_at": timestamp(),
                      "selection": {"metric": self.config.model_selection_metric, "direction": self.config.model_selection_direction,
                                    "value": self.progress["best_metric"]}, **self.best})
        self.best_artifact = str(path)
        self.writer.write_json("best.json", {"artifact": path.name, "metric": self.config.model_selection_metric,
                               "direction": self.config.model_selection_direction, "value": self.progress["best_metric"],
                               "validation": self.best["validation"]})
        self.writer.event("best_model", artifact=path.name, metric=self.progress["best_metric"])

    def _checkpoint(self):
        if self.progress["episode_active"] or self.agent._optimization_failed:
            raise CheckpointError("Only successful completed episode boundaries are resumable")
        path = self.writer.directory / f"episode-{self.progress['completed_episodes']:06d}.aktrain"
        if self.last_checkpoint == str(path):
            return
        save_artifact(path, "training", {"compatibility": self._compatibility(), "configuration": self.config.to_metadata(),
                      "versions": software_versions(), "git": git_metadata(Path(__file__).parent),
                      "created_at": timestamp(),
                      "agent": self.agent.state_dict(compact_replay=True), "rng": capture_rng(),
                      "progress": deepcopy(self.progress), "best": deepcopy(self.best)})
        self.last_checkpoint = str(path)
        self.writer.event("checkpoint", artifact=path.name, completed_episodes=self.progress["completed_episodes"])

    def _load(self, path):
        payload = load_artifact(path, "training")
        try:
            if set(payload) != {"compatibility", "configuration", "versions", "git", "created_at", "agent", "rng", "progress", "best"}:
                raise CheckpointError("Unsupported training payload fields")
            if payload["versions"] != software_versions() or payload["compatibility"] != self._compatibility():
                raise CheckpointError("Incompatible training configuration, schemas, protocol or software versions")
            validate_provenance(payload)
            configuration = deepcopy(payload["configuration"])
            if set(configuration) != set(self.config.to_metadata()):
                raise CheckpointError("Invalid stored run configuration fields")
            if configuration["device"] not in ("cpu", "mps") or configuration["dqn"]["device"] != configuration["device"]:
                raise CheckpointError("Invalid stored device declaration")
            if not isinstance(configuration["experiment_id"], str) or not Path(configuration["output_directory"]).is_absolute() or (configuration["resume_checkpoint"] is not None and not Path(configuration["resume_checkpoint"]).is_absolute()):
                raise CheckpointError("Invalid stored output/resume configuration")
            for key in ("experiment_id", "output_directory", "resume_checkpoint", "device"):
                configuration.pop(key)
            configuration["dqn"].pop("device")
            if configuration != self.config.compatibility():
                raise CheckpointError("Stored configuration disagrees with compatibility metadata")
            progress = payload["progress"]
            if not isinstance(progress, dict) or set(progress) != set(self.progress) or progress["episode_active"] is not False:
                raise CheckpointError("Checkpoint is not a completed episode boundary")
            for key in ("completed_episodes", "environment_steps", "schedule_cursor", "validation_runs"):
                if type(progress[key]) is not int or progress[key] < 0:
                    raise CheckpointError("Invalid training progress counter")
            completed, steps = progress["completed_episodes"], progress["environment_steps"]
            if completed > self.config.episodes or steps > self.config.max_environment_steps or not completed <= steps <= completed * self.config.max_episode_steps or progress["schedule_cursor"] != completed or progress["validation_runs"] != completed // self.config.validation_every_episodes:
                raise CheckpointError("Inconsistent episode/schedule/validation progress")
            agent = restore_agent(payload["agent"], self.setup)
            updates = max(0, steps // self.config.optimize_every_steps - (self.config.replay_warmup - 1) // self.config.optimize_every_steps)
            if agent.decision_steps != steps or agent.optimizer_steps != updates:
                raise CheckpointError("Training/agent/optimization counter mismatch")
            validate_rng(payload["rng"], device=self.config.device)
            best = payload["best"]
            if best is None:
                if progress["best_metric"] is not None or progress["best_episode"] is not None or progress["validation_runs"]:
                    raise CheckpointError("Missing model selection state")
            else:
                if set(best) != {"weights", "validation"} or type(progress["best_episode"]) is not int or not 1 <= progress["best_episode"] <= completed:
                    raise CheckpointError("Invalid best model state")
                validate_weights(agent.online, best["weights"])
                validation = best["validation"]
                validate_validation(validation, self.config)
                if validation["training_episode"] != progress["best_episode"] or validation[self.config.model_selection_metric] != progress["best_metric"] or validation["is_synthetic"] != self.config.is_synthetic or [(v["scenario"], v["seed"]) for v in validation["episodes"]] != list(self.config.validation_pairs):
                    raise CheckpointError("Inconsistent best validation metadata")
            # All contents checked before replacing the live trainer state/RNG.
            self.agent, self.progress, self.best = agent, deepcopy(progress), deepcopy(best)
            return payload["rng"]
        except CheckpointError:
            raise
        except Exception as exc:
            raise CheckpointError(f"Invalid training checkpoint: {exc}") from exc

    def run(self, *, episode_budget: int | None = None) -> dict:
        if self._started:
            raise TrainingError("Create a new Trainer for each run/resume")
        if episode_budget is not None and (type(episode_budget) is not int or episode_budget < 1):
            raise ConfigurationError("episode_budget must be a positive integer")
        self._started = True
        with isolated_rng():
            resume_rng = self._load(self.config.resume_checkpoint) if self.config.resume_checkpoint else None
            self.writer = ExperimentWriter(self.config.run_directory,
                          {"configuration": self.config.to_metadata(), "compatibility": self._compatibility(),
                           "versions": software_versions(), "git": git_metadata(Path(__file__).parent),
                           "is_synthetic": self.config.is_synthetic})
            if resume_rng is not None:
                restore_rng(resume_rng)
                self.writer.event("resume", source=str(self.config.resume_checkpoint), completed_episodes=self.progress["completed_episodes"])
                self._save_best()
            else:
                random.seed(self.config.agent_seed)
                np.random.seed(self.config.agent_seed % 2**32)
                torch.manual_seed(self.config.agent_seed)
            start = self.progress["completed_episodes"]
            try:
                while self.progress["completed_episodes"] < self.config.episodes and self.progress["environment_steps"] < self.config.max_environment_steps:
                    if episode_budget is not None and self.progress["completed_episodes"] - start >= episode_budget:
                        break
                    self._train_episode()
                    completed = self.progress["completed_episodes"]
                    if completed % self.config.validation_every_episodes == 0:
                        validation = self.validate()
                        self.progress["validation_runs"] += 1
                        self.writer.event("validation", **validation)
                        self._select_best(validation)
                    if completed % self.config.checkpoint_every_episodes == 0:
                        self._checkpoint()
                self._checkpoint()
                result = {**self.progress, "optimizer_steps": self.agent.optimizer_steps, "epsilon": self.agent.epsilon,
                          "replay_size": len(self.agent.replay), "is_synthetic": self.config.is_synthetic,
                          "run_directory": str(self.writer.directory), "checkpoint": self.last_checkpoint,
                          "best_artifact": self.best_artifact}
                self.writer.write_json("summary.json", result)
                self.writer.event("completed", **result)
                return result
            except BaseException as exc:
                # A partial failed/interrupted episode is never advertised as resumable.
                try:
                    self.writer.event("interrupted" if isinstance(exc, KeyboardInterrupt) else "failed",
                                      error=type(exc).__name__, message=str(exc), **self.progress)
                except BaseException as logging_error:
                    raise BaseExceptionGroup("Training and failure logging both failed", [exc, logging_error]) from None
                raise

    def _train_episode(self):
        scenario, seed = self.config.training_pairs[self.progress["schedule_cursor"] % len(self.config.training_pairs)]
        self.progress["episode_active"] = True
        total, last_metrics = 0.0, None
        with self._environment(scenario, seed, EpisodeContext.TRAINING) as env:
            observation, info = env.reset(seed=seed)
            self._check_info(info, scenario, seed, EpisodeContext.TRAINING)
            for length in range(1, self.config.max_episode_steps + 1):
                action = self.agent.select_action(observation, info["action_mask"])
                returned, reward, terminated, truncated, next_info = env.step(action)
                forced = length == self.config.max_episode_steps or self.progress["environment_steps"] + 1 >= self.config.max_environment_steps
                transition = self._final_transition(observation, action, reward, returned, terminated, truncated, next_info,
                                                    info["action_mask"], forced=forced)
                if "final_observation" in next_info or next_info.get("autoreset", False):
                    next_info = next_info["final_info"]
                self.agent.remember(transition, requested_action_index=action)
                self.progress["environment_steps"] += 1
                total += reward
                step = self.progress["environment_steps"]
                if len(self.agent.replay) >= self.config.replay_warmup and step % self.config.optimize_every_steps == 0:
                    last_metrics = asdict(self.agent.optimize())
                if step % self.config.log_every_steps == 0:
                    self.writer.event("step", environment_steps=step, optimizer_steps=self.agent.optimizer_steps,
                                      episode=self.progress["completed_episodes"] + 1, scenario=scenario, seed=seed,
                                      reward=reward, epsilon=self.agent.epsilon, selected_action=action,
                                      applied_action=next_info["applied_action_index"], action_status=next_info["action_status"],
                                      requested_target_green_phase=next_info["requested_target_green_phase"],
                                      applied_target_green_phase=next_info["applied_target_green_phase"],
                                      optimization=last_metrics if last_metrics and last_metrics["optimizer_step"] == self.agent.optimizer_steps and step % self.config.optimize_every_steps == 0 else None,
                                      is_synthetic=self.config.is_synthetic)
                observation, info = transition.next_observation, next_info
                if transition.terminated or transition.truncated:
                    break
        self.progress["completed_episodes"] += 1
        self.progress["schedule_cursor"] += 1
        self.progress["episode_active"] = False
        self.writer.event("episode", episode=self.progress["completed_episodes"], scenario=scenario, seed=seed,
                          reward=total, length=length, environment_steps=self.progress["environment_steps"],
                          optimizer_steps=self.agent.optimizer_steps, epsilon=self.agent.epsilon, optimization=last_metrics,
                          terminated=transition.terminated, truncated=transition.truncated, is_synthetic=self.config.is_synthetic)

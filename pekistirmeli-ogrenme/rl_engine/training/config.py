"""Explicit run settings and existing AI/DQN configuration composition."""

from dataclasses import asdict, dataclass, replace
from pathlib import Path
import re
import tomllib

from ..candidate_config import ResearchCandidate, load_candidate_config
from ..config import AIConfig, load_config, validate_context_seed
from ..dqn.config import DQNConfig
from ..errors import ConfigurationError


@dataclass(frozen=True)
class TrainingConfig:
    experiment_id: str
    output_directory: Path
    training_scenarios: tuple[str, ...]
    training_seeds: tuple[int, ...]
    validation_scenarios: tuple[str, ...]
    validation_seeds: tuple[int, ...]
    episodes: int
    max_environment_steps: int
    max_episode_steps: int
    replay_warmup: int
    optimize_every_steps: int
    validation_every_episodes: int
    checkpoint_every_episodes: int
    log_every_steps: int
    device: str
    model_selection_metric: str
    model_selection_direction: str
    agent_seed: int
    is_synthetic: bool
    dqn: DQNConfig
    resume_checkpoint: Path | None = None

    def __post_init__(self):
        if not isinstance(self.experiment_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", self.experiment_id):
            raise ConfigurationError("experiment_id must be a safe 1-80 character identifier")
        if not isinstance(self.output_directory, Path) or not self.output_directory.is_absolute():
            raise ConfigurationError("output_directory must be an explicit absolute Path")
        if self.resume_checkpoint is not None and (not isinstance(self.resume_checkpoint, Path) or not self.resume_checkpoint.is_absolute()):
            raise ConfigurationError("resume_checkpoint must be an explicit absolute Path or None")
        for name in ("training_scenarios", "validation_scenarios", "training_seeds", "validation_seeds"):
            values = getattr(self, name)
            if not isinstance(values, tuple) or not values:
                raise ConfigurationError(f"{name} must be an explicit non-empty tuple")
            if name.endswith("seeds"):
                if any(type(value) is not int or value < 0 for value in values):
                    raise ConfigurationError("Run seeds must be non-negative integers")
            elif any(not isinstance(value, str) or not value.strip() for value in values):
                raise ConfigurationError("Run scenarios must be non-empty strings")
            if len(set(values)) != len(values):
                raise ConfigurationError(f"{name} must be distinct")
        if set(self.training_seeds) & set(self.validation_seeds) or {1, 2, 3} & (set(self.training_seeds) | set(self.validation_seeds)):
            raise ConfigurationError("Training/validation seeds must be disjoint and exclude reserved evaluation seeds 1,2,3")
        for name in ("episodes", "max_environment_steps", "max_episode_steps", "replay_warmup", "optimize_every_steps",
                     "validation_every_episodes", "checkpoint_every_episodes", "log_every_steps"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ConfigurationError(f"{name} must be a positive integer")
        if not isinstance(self.dqn, DQNConfig) or self.device not in ("cpu", "mps") or self.dqn.device != self.device:
            raise ConfigurationError("Training and DQN devices must agree explicitly")
        if not self.dqn.minimum_replay_size <= self.replay_warmup <= self.dqn.replay_capacity:
            raise ConfigurationError("Replay warm-up must lie between DQN minimum replay size and capacity")
        if self.model_selection_metric not in ("mean_reward", "mean_length") or self.model_selection_direction not in ("maximize", "minimize"):
            raise ConfigurationError("Model selection requires mean_reward/mean_length and maximize/minimize")
        if type(self.agent_seed) is not int or self.agent_seed not in self.training_seeds or self.agent_seed >= 2**63:
            raise ConfigurationError("Agent seed must be a configured training seed below 2**63")
        if type(self.is_synthetic) is not bool:
            raise ConfigurationError("is_synthetic must be explicit boolean")

    @property
    def run_directory(self) -> Path:
        return self.output_directory / self.experiment_id

    @property
    def training_pairs(self) -> tuple[tuple[str, int], ...]:
        return tuple((scenario, seed) for scenario in self.training_scenarios for seed in self.training_seeds)

    @property
    def validation_pairs(self) -> tuple[tuple[str, int], ...]:
        return tuple((scenario, seed) for scenario in self.validation_scenarios for seed in self.validation_seeds)

    def to_metadata(self) -> dict:
        values = asdict(self)
        values["output_directory"] = str(self.output_directory)
        values["resume_checkpoint"] = str(self.resume_checkpoint) if self.resume_checkpoint else None
        values["dqn"] = self.dqn.to_metadata()
        for name in ("training_scenarios", "validation_scenarios", "training_seeds", "validation_seeds"):
            values[name] = list(getattr(self, name))
        return values

    def compatibility(self) -> dict:
        values = self.to_metadata()
        for name in ("experiment_id", "output_directory", "resume_checkpoint", "device"):
            values.pop(name)
        values["dqn"].pop("device")
        return values


@dataclass(frozen=True)
class TrainingSetup:
    training: TrainingConfig
    ai: AIConfig
    candidate: ResearchCandidate

    def __post_init__(self):
        run = self.training
        if run.is_synthetic != self.candidate.schema.is_synthetic or run.is_synthetic != self.candidate.reward.is_synthetic:
            raise ConfigurationError("Run, observation and reward synthetic labels must agree")
        for context, seeds in (("training", run.training_seeds), ("validation", run.validation_seeds)):
            for seed in seeds:
                validate_context_seed(self.ai.experiment_protocol, context, seed)
        if self.ai.experiment_protocol.training_seeds != run.training_seeds or self.ai.experiment_protocol.validation_seeds != run.validation_seeds:
            raise ConfigurationError("Run and AI protocol seed lists must agree")
        if not set(run.training_scenarios + run.validation_scenarios).issubset(self.ai.reported_simulation.scenarios):
            raise ConfigurationError("Unknown training/validation scenario")


def load_training_config(path: str | Path) -> TrainingSetup:
    path = Path(path).resolve()
    try:
        with path.open("rb") as stream:
            data = tomllib.load(stream)
        if set(data) != {"inputs", "training", "dqn"} or set(data["inputs"]) != {"ai_config", "candidate_config"}:
            raise ConfigurationError("Training TOML requires inputs, training and dqn tables")
        inputs = data["inputs"]
        if any(not isinstance(value, str) or not value for value in inputs.values()):
            raise ConfigurationError("Input configuration paths must be non-empty strings")
        values = dict(data["training"])
        for name in ("training_scenarios", "validation_scenarios", "training_seeds", "validation_seeds"):
            if not isinstance(values.get(name), list):
                raise ConfigurationError(f"{name} must be a TOML array")
            values[name] = tuple(values[name])
        for name in ("output_directory", "resume_checkpoint"):
            if name in values:
                if not isinstance(values[name], str) or not values[name]:
                    raise ConfigurationError(f"{name} must be an explicit path string")
                values[name] = (path.parent / values[name]).resolve()
        dqn = dict(data["dqn"])
        if "hidden_layers" in dqn:
            if not isinstance(dqn["hidden_layers"], list):
                raise ConfigurationError("hidden_layers must be a TOML array")
            dqn["hidden_layers"] = tuple(dqn["hidden_layers"])
        run = TrainingConfig(dqn=DQNConfig(**dqn), **values)
        base = load_config(path.parent / inputs["ai_config"])
        protocol = replace(base.experiment_protocol, training_seeds=run.training_seeds, validation_seeds=run.validation_seeds)
        ai = replace(base, experiment_protocol=protocol)
        return TrainingSetup(run, ai, load_candidate_config(path.parent / inputs["candidate_config"], ai))
    except (OSError, tomllib.TOMLDecodeError, TypeError, KeyError, ValueError) as exc:
        if isinstance(exc, ConfigurationError):
            raise
        raise ConfigurationError(f"Cannot load training configuration {path}: {exc}") from exc

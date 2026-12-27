"""Validated standard DQN research candidates, not optimized traffic settings."""

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import tomllib

from ..errors import ConfigurationError


@dataclass(frozen=True)
class DQNConfig:
    epsilon_schedule: str
    epsilon_decay_steps: int
    hidden_layers: tuple[int, ...] = (128, 128)
    activation: str = "relu"
    optimizer: str = "adam"
    learning_rate: float = 0.001
    gamma: float = 0.99
    batch_size: int = 64
    replay_capacity: int = 100000
    minimum_replay_size: int = 1000
    epsilon_start: float = 1.0
    epsilon_minimum: float = 0.05
    target_update_interval: int = 1000
    loss: str = "huber"
    huber_delta: float = 1.0
    gradient_clip_norm: float = 10.0
    device: str = "cpu"

    def __post_init__(self):
        if not isinstance(self.hidden_layers, tuple) or not self.hidden_layers or any(type(size) is not int or size < 1 for size in self.hidden_layers):
            raise ConfigurationError("DQN hidden_layers must be a non-empty tuple of positive integers")
        if self.activation != "relu" or self.optimizer != "adam" or self.loss != "huber":
            raise ConfigurationError("AI-P3 supports standard DQN with ReLU, Adam and Huber loss")
        for name in ("epsilon_decay_steps", "batch_size", "replay_capacity", "minimum_replay_size", "target_update_interval"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ConfigurationError(f"{name} must be a positive integer")
        if not self.batch_size <= self.minimum_replay_size <= self.replay_capacity:
            raise ConfigurationError("DQN requires batch_size <= minimum_replay_size <= replay_capacity")
        for name in ("learning_rate", "gamma", "epsilon_start", "epsilon_minimum", "huber_delta", "gradient_clip_norm"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ConfigurationError(f"{name} must be a finite number")
        if self.learning_rate <= 0 or self.huber_delta <= 0 or self.gradient_clip_norm <= 0:
            raise ConfigurationError("Learning rate, Huber delta and gradient norm must be positive")
        if not 0 <= self.gamma <= 1 or not 0 <= self.epsilon_minimum <= self.epsilon_start <= 1:
            raise ConfigurationError("Gamma/epsilon ranges or epsilon minimum/start ordering are invalid")
        if self.epsilon_schedule not in ("linear", "exponential"):
            raise ConfigurationError("Epsilon schedule must be linear or exponential")
        if self.epsilon_schedule == "exponential" and self.epsilon_start > 0 and self.epsilon_minimum == 0:
            raise ConfigurationError("Exponential epsilon decay requires a positive minimum or a constant zero schedule")
        if self.device not in ("cpu", "mps"):
            raise ConfigurationError("DQN device must be explicitly cpu or mps")

    def epsilon_at(self, decisions: int) -> float:
        if type(decisions) is not int or decisions < 0:
            raise ConfigurationError("Epsilon decision count must be a non-negative integer")
        if decisions >= self.epsilon_decay_steps or self.epsilon_start == self.epsilon_minimum:
            return float(self.epsilon_minimum)
        progress = decisions / self.epsilon_decay_steps
        if self.epsilon_schedule == "exponential":
            return self.epsilon_start * (self.epsilon_minimum / self.epsilon_start) ** progress
        return self.epsilon_start + (self.epsilon_minimum - self.epsilon_start) * progress

    def to_metadata(self) -> dict:
        values = asdict(self)
        values["hidden_layers"] = list(self.hidden_layers)
        return {"algorithm": "standard_dqn", "is_provisional": True, "network_dtype": "float32", **values}


def load_dqn_config(path: str | Path) -> DQNConfig:
    try:
        with Path(path).open("rb") as stream:
            data = tomllib.load(stream)
        if set(data) != {"dqn"}:
            raise ConfigurationError("DQN TOML requires exactly a dqn table")
        values = dict(data["dqn"])
        if "hidden_layers" in values:
            if not isinstance(values["hidden_layers"], list):
                raise ConfigurationError("hidden_layers must be a TOML array")
            values["hidden_layers"] = tuple(values["hidden_layers"])
        return DQNConfig(**values)
    except (OSError, tomllib.TOMLDecodeError, TypeError, ValueError) as exc:
        if isinstance(exc, ConfigurationError):
            raise
        raise ConfigurationError(f"Cannot load DQN configuration {path}: {exc}") from exc

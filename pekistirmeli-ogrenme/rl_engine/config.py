"""Strict TOML loading, explicit unknowns and experiment seed protection."""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any
import math
import tomllib

from .errors import ConfigurationError


def _integer(value: Any, name: str, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ConfigurationError(f"{name} must be an integer >= {minimum}")
    return value


def _sequence(value: Any, name: str, *, integers: bool = False) -> tuple:
    if not isinstance(value, (list, tuple)):
        raise ConfigurationError(f"{name} must be an array")
    result = tuple(value)
    for item in result:
        if integers:
            _integer(item, name)
        elif not isinstance(item, str) or not item.strip():
            raise ConfigurationError(f"{name} must contain non-empty strings")
    if len(set(result)) != len(result):
        raise ConfigurationError(f"{name} must not contain duplicates")
    return result


@dataclass(frozen=True)
class ReportedSimulation:
    sumo_version: str
    traci_version: str
    traffic_light_id: str
    incoming_road_count: int
    incoming_lane_count: int
    permitted_target_green_phases: tuple[int, ...]
    total_duration_seconds: int
    warmup_duration_seconds: int
    measurement_duration_seconds: int
    scenarios: tuple[str, ...]

    def __post_init__(self):
        for name in ("sumo_version", "traci_version", "traffic_light_id"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ConfigurationError(f"{name} must be a non-empty string")
        for name in ("incoming_road_count", "incoming_lane_count", "total_duration_seconds", "measurement_duration_seconds"):
            _integer(getattr(self, name), name, 1)
        _integer(self.warmup_duration_seconds, "warmup_duration_seconds")
        if self.total_duration_seconds != self.warmup_duration_seconds + self.measurement_duration_seconds:
            raise ConfigurationError("Total duration must equal warm-up + measurement duration")
        for name, integers in (("permitted_target_green_phases", True), ("scenarios", False)):
            value = _sequence(getattr(self, name), name, integers=integers)
            if not value:
                raise ConfigurationError(f"{name} must not be empty")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class ProvisionalAI:
    action_mapping: tuple[int, ...]
    action_mapping_confirmed: bool
    device: str

    def __post_init__(self):
        mapping = _sequence(self.action_mapping, "action_mapping", integers=True)
        if len(mapping) != 4:
            raise ConfigurationError("AI-P0 proposes exactly four distinct actions")
        object.__setattr__(self, "action_mapping", mapping)
        if type(self.action_mapping_confirmed) is not bool:
            raise ConfigurationError("action_mapping_confirmed must be boolean")
        if self.device not in ("cpu", "mps"):
            raise ConfigurationError("device must be cpu or mps; CPU is the reliable default")


@dataclass(frozen=True)
class ExperimentProtocol:
    reserved_evaluation_seeds: tuple[int, ...]
    training_seeds: tuple[int, ...]
    validation_seeds: tuple[int, ...]
    controllers: tuple[str, ...]
    demand_source: str

    def __post_init__(self):
        for name in ("reserved_evaluation_seeds", "training_seeds", "validation_seeds"):
            object.__setattr__(self, name, _sequence(getattr(self, name), name, integers=True))
        if not {1, 2, 3}.issubset(self.reserved_evaluation_seeds):
            raise ConfigurationError("Final evaluation seeds 1, 2, 3 must remain reserved")
        groups = [set(self.reserved_evaluation_seeds), set(self.training_seeds), set(self.validation_seeds)]
        if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
            raise ConfigurationError("Training, validation and reserved evaluation seeds must be disjoint")
        object.__setattr__(self, "controllers", _sequence(self.controllers, "controllers"))
        if set(self.controllers) != {"fixed_time", "rule_based", "dqn"}:
            raise ConfigurationError("Protocol requires fixed_time, rule_based and dqn controllers")
        if self.demand_source != "hypothetical":
            raise ConfigurationError("Traffic demand must be identified as hypothetical")


def validate_context_seed(protocol: ExperimentProtocol, context: str, seed: int) -> int:
    """Shared environment/agent policy; no random replacement of protected seeds."""
    if not isinstance(protocol, ExperimentProtocol) or context not in ("mock_test", "training", "validation", "evaluation"):
        raise ConfigurationError("An explicit experiment protocol and valid context are required")
    if type(seed) is not int or seed < 0:
        raise ConfigurationError("Episode seed must be a non-negative integer")
    if context in ("training", "validation"):
        if seed in protocol.reserved_evaluation_seeds:
            raise ConfigurationError("Reserved final evaluation seed cannot be used for training or validation")
        allowed = protocol.training_seeds if context == "training" else protocol.validation_seeds
        if seed not in allowed:
            raise ConfigurationError(f"Seed must be explicitly configured for {context}; an empty seed list does not authorize training")
    elif context == "evaluation" and seed not in protocol.reserved_evaluation_seeds:
        raise ConfigurationError("Final evaluation requires a reserved evaluation seed")
    return seed


@dataclass(frozen=True)
class UnresolvedIntegration:
    lane_ids: tuple[str, ...] | None = None
    lane_ordering: tuple[str, ...] | None = None
    observation_dimension: int | None = None
    observation_features: tuple[str, ...] | None = None
    observation_normalization: str | None = None
    reward_coefficients: dict[str, float] | None = None
    decision_interval_seconds: float | None = None
    simulation_step_seconds: float | None = None
    minimum_green_seconds: float | None = None
    maximum_green_seconds: float | None = None
    yellow_seconds: float | None = None
    all_red_seconds: float | None = None
    action_masking_semantics: str | None = None
    csv_schema: str | None = None

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            if field.name.endswith("_seconds"):
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    raise ConfigurationError(f"{field.name} must be finite and positive when proposed")
            elif field.name == "observation_dimension":
                _integer(value, field.name, 1)
            elif field.name in ("lane_ids", "lane_ordering", "observation_features"):
                sequence = _sequence(value, field.name)
                if not sequence:
                    raise ConfigurationError(f"{field.name} must not be empty when proposed")
                object.__setattr__(self, field.name, sequence)
            elif field.name == "reward_coefficients":
                if not isinstance(value, dict) or not value:
                    raise ConfigurationError("reward_coefficients must be a non-empty table")
                if any(not isinstance(k, str) or type(v) not in (int, float) or not math.isfinite(v) for k, v in value.items()):
                    raise ConfigurationError("reward_coefficients must contain finite numeric values")
            elif not isinstance(value, str) or not value.strip():
                raise ConfigurationError(f"{field.name} must be non-empty text when proposed")
        if self.lane_ids is not None and self.lane_ordering is not None:
            if set(self.lane_ids) != set(self.lane_ordering):
                raise ConfigurationError("lane_ordering must contain exactly lane_ids")
        if self.minimum_green_seconds is not None and self.maximum_green_seconds is not None:
            if self.minimum_green_seconds > self.maximum_green_seconds:
                raise ConfigurationError("minimum_green_seconds cannot exceed maximum_green_seconds")


@dataclass(frozen=True)
class AIConfig:
    reported_simulation: ReportedSimulation
    provisional_ai: ProvisionalAI
    experiment_protocol: ExperimentProtocol
    unresolved_integration: UnresolvedIntegration

    def __post_init__(self):
        if not set(self.provisional_ai.action_mapping).issubset(self.reported_simulation.permitted_target_green_phases):
            raise ConfigurationError("Action mapping must contain only permitted target green phases")
        for name in ("lane_ids", "lane_ordering"):
            value = getattr(self.unresolved_integration, name)
            if value is not None and len(value) != self.reported_simulation.incoming_lane_count:
                raise ConfigurationError(f"{name} length must match reported incoming lane count")

    @property
    def planned_evaluation_runs(self) -> int:
        return len(self.reported_simulation.scenarios) * len(self.experiment_protocol.controllers) * len(self.experiment_protocol.reserved_evaluation_seeds)


def load_config(path: str | Path) -> AIConfig:
    try:
        with Path(path).open("rb") as stream:
            data = tomllib.load(stream)
        classes = {"reported_simulation": ReportedSimulation, "provisional_ai": ProvisionalAI,
                   "experiment_protocol": ExperimentProtocol, "unresolved_integration": UnresolvedIntegration}
        if set(data) != set(classes):
            raise ConfigurationError(f"Required top-level tables: {', '.join(classes)}; received: {', '.join(data)}")
        return AIConfig(**{name: cls(**data[name]) for name, cls in classes.items()})
    except (OSError, tomllib.TOMLDecodeError, TypeError) as exc:
        raise ConfigurationError(f"Cannot load AI configuration {path}: {exc}") from exc

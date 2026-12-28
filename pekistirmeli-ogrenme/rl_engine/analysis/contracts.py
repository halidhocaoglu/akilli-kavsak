"""Provisional internal run results; no shared simulation/CSV contract implied."""

from collections.abc import Mapping
from dataclasses import dataclass, fields, is_dataclass, replace
from enum import Enum
import math
from types import MappingProxyType

from ..config import ExperimentProtocol, validate_context_seed
from ..errors import AIError, ConfigurationError

RESULT_VERSION = "ai-run-results-v1"
ANALYSIS_VERSION = "ai-analysis-v1"


class AnalysisError(AIError, ValueError):
    """Malformed measurements, incompatible analysis inputs or unsafe output."""


class Controller(str, Enum):
    DQN = "dqn"
    FIXED_TIME = "fixed_time"
    RULE_BASED = "rule_based"


class RunStatus(str, Enum):
    COMPLETED = "completed"
    FAILED = "failed"
    INCOMPLETE = "incomplete"
    EXCLUDED = "excluded"


class Direction(str, Enum):
    LOWER = "lower_is_better"
    HIGHER = "higher_is_better"


def text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise AnalysisError(f"{name} must be non-empty text")


def number(value, name, *, minimum=None):
    try:
        valid = type(value) in (int, float) and math.isfinite(value)
    except OverflowError:
        valid = False
    if not valid or (minimum is not None and value < minimum):
        raise AnalysisError(f"{name} must be finite numeric data" + (f" >= {minimum}" if minimum is not None else ""))
    return value


def freeze_json(value):
    """Snapshot JSON-only metadata, including nested containers."""
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) or not key for key in value):
            raise AnalysisError("Metadata keys must be non-empty strings")
        return MappingProxyType({key: freeze_json(value[key]) for key in sorted(value)})
    if isinstance(value, (list, tuple)):
        return tuple(freeze_json(item) for item in value)
    if value is None or type(value) in (str, bool):
        return value
    if type(value) in (int, float):
        return number(value, "metadata number")
    raise AnalysisError("Metadata must contain JSON values only")


def to_data(value):
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        return {field.name: to_data(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {key: to_data(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_data(item) for item in value]
    return value


@dataclass(frozen=True)
class MetricSpec:
    name: str
    unit: str
    direction: Direction
    definition: str
    kind: str = "continuous"
    minimum: float = 0.0
    maximum: float | None = None
    is_run_percentile: bool = False

    def __post_init__(self):
        for name in ("name", "unit", "definition"):
            text(getattr(self, name), name)
        if not isinstance(self.direction, Direction) or self.kind not in ("continuous", "count") or type(self.is_run_percentile) is not bool:
            raise AnalysisError("Invalid metric direction/kind/percentile label")
        number(self.minimum, "metric minimum")
        if self.maximum is not None:
            number(self.maximum, "metric maximum", minimum=self.minimum)

    def validate(self, value):
        if value is None:
            return
        number(value, self.name, minimum=self.minimum)
        if self.maximum is not None and value > self.maximum:
            raise AnalysisError(f"{self.name} exceeds maximum")
        if self.kind == "count" and type(value) is not int:
            raise AnalysisError(f"{self.name} must be an integer count")


def candidate_metrics() -> tuple[MetricSpec, ...]:
    """Names/units are provisional: callers must confirm source definitions."""
    definitions = (
        ("avg_waiting_time_s", "seconds", Direction.LOWER, "Run-level mean waiting; source cohort/window must be specified", "continuous", False),
        ("max_waiting_time_s", "seconds", Direction.LOWER, "Run-level maximum waiting", "continuous", False),
        ("p95_waiting_time_s", "seconds", Direction.LOWER, "Run-level vehicle waiting p95, not a pooled percentile", "continuous", True),
        ("avg_queue_length", "vehicles", Direction.LOWER, "Run-level time-mean queue; lane aggregation must be specified", "continuous", False),
        ("max_queue_length", "vehicles", Direction.LOWER, "Run-level maximum queue", "continuous", False),
        ("throughput", "vehicles", Direction.HIGHER, "Completed vehicles in the agreed measurement window/cross-section", "count", False),
        ("phase_changes", "switches", Direction.LOWER, "Applied target changes in the measurement window", "count", False),
        ("safety_violations", "violations", Direction.LOWER, "Provider-reported safety violations", "count", False),
        ("override_count", "overrides", Direction.LOWER, "Provider-reported safety overrides", "count", False),
        ("remaining_vehicles", "vehicles", Direction.LOWER, "Provider-defined unfinished vehicle count at measurement end", "count", False),
    )
    return tuple(MetricSpec(name, unit, direction, definition, kind, is_run_percentile=percentile)
                 for name, unit, direction, definition, kind, percentile in definitions)


@dataclass(frozen=True)
class MeasurementWindow:
    warmup_duration_s: float
    measurement_duration_s: float

    def __post_init__(self):
        number(self.warmup_duration_s, "warm-up duration", minimum=0)
        number(self.measurement_duration_s, "measurement duration", minimum=0)
        if self.measurement_duration_s == 0:
            raise AnalysisError("Measurement duration must be positive")


@dataclass(frozen=True, order=True)
class RunKey:
    scenario: str
    seed: int
    controller: Controller


@dataclass(frozen=True)
class RunResult:
    experiment_id: str
    run_id: str
    controller: Controller
    scenario: str
    seed: int
    context: str
    window: MeasurementWindow
    status: RunStatus
    metrics: Mapping
    comparison_config: Mapping
    scenario_config: Mapping
    controller_config: Mapping
    provenance: Mapping
    is_synthetic: bool
    model_id: str | None
    reason: str | None
    schema_version: str = RESULT_VERSION

    def __post_init__(self):
        for name in ("experiment_id", "run_id", "scenario"):
            text(getattr(self, name), name)
        if not isinstance(self.controller, Controller) or not isinstance(self.status, RunStatus) or not isinstance(self.window, MeasurementWindow):
            raise AnalysisError("Typed controller, status and measurement window required")
        if self.schema_version != RESULT_VERSION or self.context not in ("training", "validation", "evaluation"):
            raise AnalysisError("Unsupported run schema/context")
        if type(self.seed) is not int or self.seed < 0 or type(self.is_synthetic) is not bool:
            raise AnalysisError("Invalid seed or synthetic label")
        if self.status is RunStatus.COMPLETED and self.reason is not None:
            raise AnalysisError("Completed runs cannot have failure/exclusion reasons")
        if self.status is not RunStatus.COMPLETED:
            text(self.reason, "failure/exclusion reason")
        if self.model_id is not None:
            text(self.model_id, "model identifier")
        if self.controller is Controller.DQN and self.status is RunStatus.COMPLETED and self.model_id is None:
            raise AnalysisError("Completed DQN runs require a model identifier")
        if self.controller is not Controller.DQN and self.model_id is not None:
            raise AnalysisError("Model identifier is only applicable to DQN")
        if not isinstance(self.metrics, Mapping):
            raise AnalysisError("Metrics must be a mapping")
        for name, value in self.metrics.items():
            text(name, "metric name")
            if value is not None:
                number(value, name)
        for name in ("metrics", "comparison_config", "scenario_config", "controller_config", "provenance"):
            value = getattr(self, name)
            if not isinstance(value, Mapping):
                raise AnalysisError(f"{name} must be a mapping")
            object.__setattr__(self, name, freeze_json(value))

    @property
    def key(self):
        return RunKey(self.scenario, self.seed, self.controller)


@dataclass(frozen=True)
class ResultSchema:
    metrics: tuple[MetricSpec, ...]
    version: str = RESULT_VERSION

    def __post_init__(self):
        if self.version != RESULT_VERSION or not isinstance(self.metrics, tuple) or not self.metrics or any(not isinstance(item, MetricSpec) for item in self.metrics):
            raise AnalysisError("A supported schema and explicit metric tuple are required")
        if len({item.name for item in self.metrics}) != len(self.metrics):
            raise AnalysisError("Metric definitions must be distinct")

    def normalize(self, result: RunResult) -> RunResult:
        if not isinstance(result, RunResult):
            raise AnalysisError("Results must be typed RunResult objects")
        names = {item.name for item in self.metrics}
        if set(result.metrics) - names:
            raise AnalysisError("Unknown metrics in result")
        values = {item.name: result.metrics.get(item.name) for item in self.metrics}
        for item in self.metrics:
            item.validate(values[item.name])
        return replace(result, metrics=values)


@dataclass(frozen=True)
class ExperimentPlan:
    experiment_id: str
    schema: ResultSchema
    scenarios: tuple[str, ...]
    controllers: tuple[Controller, ...]
    seeds: tuple[int, ...]
    protocol: ExperimentProtocol
    context: str
    window: MeasurementWindow
    comparison_config: Mapping
    scenario_configurations: Mapping
    controller_configurations: Mapping
    is_synthetic: bool
    dqn_model_id: str | None = None

    def __post_init__(self):
        text(self.experiment_id, "experiment_id")
        if not isinstance(self.schema, ResultSchema) or not isinstance(self.protocol, ExperimentProtocol) or not isinstance(self.window, MeasurementWindow):
            raise AnalysisError("Plan requires existing seed protocol, result schema and window")
        for name in ("scenarios", "controllers", "seeds"):
            values = getattr(self, name)
            if not isinstance(values, tuple) or not values:
                raise AnalysisError(f"{name} must be a distinct non-empty tuple")
        for name in self.scenarios:
            text(name, "scenario")
        if any(not isinstance(item, Controller) for item in self.controllers) or type(self.is_synthetic) is not bool:
            raise AnalysisError("Invalid controllers or synthetic label")
        if any(type(seed) is not int for seed in self.seeds) or any(len(set(values)) != len(values) for values in (self.scenarios, self.controllers, self.seeds)):
            raise AnalysisError("Plan identifiers/seeds must be typed and distinct")
        if self.context not in ("training", "validation", "evaluation"):
            raise AnalysisError("Plan context must be explicit")
        try:
            for seed in self.seeds:
                validate_context_seed(self.protocol, self.context, seed)
        except ConfigurationError as exc:
            raise AnalysisError(str(exc)) from exc
        if self.dqn_model_id is not None:
            text(self.dqn_model_id, "expected DQN model identifier")
            if Controller.DQN not in self.controllers:
                raise AnalysisError("DQN model specified without DQN controller")
        for name in ("comparison_config", "scenario_configurations", "controller_configurations"):
            if not isinstance(getattr(self, name), Mapping):
                raise AnalysisError(f"{name} must be a mapping")
            object.__setattr__(self, name, freeze_json(getattr(self, name)))
        if not self.comparison_config:
            raise AnalysisError("Explicit common comparison configuration required")
        if set(self.scenario_configurations) != set(self.scenarios) or set(self.controller_configurations) != {item.value for item in self.controllers}:
            raise AnalysisError("Scenario/controller configuration keys must exactly match plan")
        if any(not isinstance(item, Mapping) for mapping in (self.scenario_configurations, self.controller_configurations) for item in mapping.values()):
            raise AnalysisError("Scenario/controller configurations must be objects")


def generate_matrix(plan: ExperimentPlan) -> tuple[RunKey, ...]:
    return tuple(sorted(RunKey(scenario, seed, controller) for scenario in plan.scenarios
                        for seed in plan.seeds for controller in plan.controllers))

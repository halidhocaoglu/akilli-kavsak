"""Replaceable rewards and explicitly provisional weighted research candidates."""

from dataclasses import dataclass, asdict
import math
from typing import Protocol

from .adapters.contract import Observation, RequestStatus, StepResult
from .actions import ActionCodec
from .errors import ActionError, AdapterError, ConfigurationError, RewardError


class RewardCalculator(Protocol):
    is_synthetic: bool

    def calculate(self, previous: Observation, transition: StepResult) -> float: ...


@dataclass(frozen=True)
class SyntheticConstantReward:
    """Explicit test fixture value, unrelated to traffic performance."""

    value: float
    is_synthetic = True

    def __post_init__(self):
        if type(self.value) not in (int, float) or not math.isfinite(self.value):
            raise ConfigurationError("Synthetic reward must be an explicitly supplied finite number")

    def calculate(self, previous: Observation, transition: StepResult) -> float:
        return float(self.value)


@dataclass(frozen=True)
class RewardComponentConfig:
    enabled: bool
    weight: float
    unit: str
    aggregation: str
    measurement_mode: str
    definition: str

    def __post_init__(self):
        if type(self.enabled) is not bool or type(self.weight) not in (int, float) or not math.isfinite(self.weight) or self.weight < 0:
            raise ConfigurationError("Reward component requires a boolean enabled flag and a finite non-negative weight")
        for value in (self.unit, self.aggregation, self.measurement_mode, self.definition):
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError("Reward component unit, aggregation, mode and measurement definition are required")


@dataclass(frozen=True)
class CandidateRewardConfig:
    version: str
    measurement_schema_version: str
    lane_ordering: tuple[str, ...]
    is_synthetic: bool
    actions: ActionCodec
    waiting: RewardComponentConfig
    queue: RewardComponentConfig
    throughput: RewardComponentConfig
    switching: RewardComponentConfig

    def __post_init__(self):
        for value in (self.version, self.measurement_schema_version):
            if not isinstance(value, str) or not value.strip():
                raise ConfigurationError("Reward and measurement schema versions are required")
        if not isinstance(self.lane_ordering, tuple) or not self.lane_ordering or any(not isinstance(lane, str) or not lane.strip() for lane in self.lane_ordering):
            raise ConfigurationError("Reward requires explicit lane ordering")
        if len(set(self.lane_ordering)) != len(self.lane_ordering) or type(self.is_synthetic) is not bool or not isinstance(self.actions, ActionCodec):
            raise ConfigurationError("Invalid reward lane ordering, synthetic label or action mapping")
        allowed = {
            "waiting": ({"seconds"}, {"sum", "mean"}, {"cumulative", "interval"}),
            "queue": ({"vehicles", "meters"}, {"sum", "mean"}, {"snapshot"}),
            "throughput": ({"vehicles"}, {"total"}, {"cumulative", "interval"}),
            "switching": ({"switches"}, {"indicator"}, {"applied"}),
        }
        for name, (units, aggregations, modes) in allowed.items():
            component = getattr(self, name)
            if not isinstance(component, RewardComponentConfig) or component.unit not in units or component.aggregation not in aggregations or component.measurement_mode not in modes:
                raise ConfigurationError(f"Unsupported {name} reward unit, aggregation or measurement mode")

    def to_metadata(self) -> dict:
        return {"version": self.version, "measurement_schema_version": self.measurement_schema_version,
                "lane_ordering": list(self.lane_ordering), "is_synthetic": self.is_synthetic,
                "is_provisional": True, "actions": self.actions.to_metadata(),
                **{name: asdict(getattr(self, name)) for name in ("waiting", "queue", "throughput", "switching")}}


@dataclass(frozen=True)
class RewardTerm:
    name: str
    enabled: bool
    raw_value: float | None
    contribution: float
    weight: float
    unit: str
    aggregation: str
    measurement_mode: str

    def __post_init__(self):
        for value in (self.name, self.unit, self.aggregation, self.measurement_mode):
            if not isinstance(value, str) or not value.strip():
                raise RewardError("Reward terms require a name, unit, aggregation and mode")
        if type(self.enabled) is not bool or type(self.contribution) not in (int, float) or not math.isfinite(self.contribution):
            raise RewardError("Reward contributions must be finite with explicit enabled flags")
        if type(self.weight) not in (int, float) or not math.isfinite(self.weight) or self.weight < 0:
            raise RewardError("Reward term weight must be finite and non-negative")
        if self.enabled:
            if type(self.raw_value) not in (int, float) or not math.isfinite(self.raw_value) or self.raw_value < 0:
                raise RewardError("Enabled reward components require finite non-negative measurements")
        elif self.raw_value is not None or self.contribution != 0:
            raise RewardError("Disabled components have no measurement and zero contribution")


@dataclass(frozen=True)
class RewardEvaluation:
    total: float
    components: tuple[RewardTerm, ...]
    version: str

    def __post_init__(self):
        if type(self.total) not in (int, float) or not math.isfinite(self.total):
            raise RewardError("Reward total must be finite")
        if not isinstance(self.components, tuple) or any(not isinstance(term, RewardTerm) for term in self.components):
            raise RewardError("Reward breakdown requires immutable RewardTerm records")
        if not isinstance(self.version, str) or not self.version.strip() or len({term.name for term in self.components}) != len(self.components):
            raise RewardError("Reward breakdown requires a version and distinct component names")
        try:
            computed = math.fsum(term.contribution for term in self.components)
        except OverflowError as exc:
            raise RewardError("Reward component sum overflow") from exc
        if not math.isclose(self.total, computed, rel_tol=1e-12, abs_tol=1e-12):
            raise RewardError("Reward total and breakdown disagree")

    def to_info(self) -> dict:
        return {"version": self.version, "is_provisional": True, "total": self.total,
                "components": {term.name: asdict(term) for term in self.components}}


class CandidateWeightedReward:
    """Fixed candidate weights; no claim of production semantics or optimality."""

    def __init__(self, config: CandidateRewardConfig):
        if not isinstance(config, CandidateRewardConfig):
            raise ConfigurationError("Candidate weighted reward requires CandidateRewardConfig")
        self.config = config
        self.is_synthetic = config.is_synthetic

    @staticmethod
    def _value(value, name: str) -> float:
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise RewardError(f"Missing, invalid or non-finite reward measurement: {name}")
        return float(value)

    @staticmethod
    def _window(previous: Observation, current: Observation, mode: str) -> None:
        old, new = previous.measurement_window, current.measurement_window
        if new.end_seconds != current.simulation_time_seconds:
            raise RewardError("Reward measurement window must end at the current simulation time")
        if mode == "interval" and new.start_seconds != previous.simulation_time_seconds:
            raise RewardError("Interval reward measurements must cover exactly the current decision interval")
        if mode == "cumulative" and (old.start_seconds != new.start_seconds or old.end_seconds != previous.simulation_time_seconds):
            raise RewardError("Cumulative reward counters require a common origin and aligned consecutive window ends")

    def _lanes(self, previous: Observation, current: Observation, name: str, field: str) -> float:
        component = getattr(self.config, name)
        self._window(previous, current, component.measurement_mode)
        values = []
        for old, new in zip(previous.lanes, current.lanes):
            value = self._value(getattr(new, field), f"{new.lane_id}.{field}")
            if component.measurement_mode == "cumulative":
                baseline = self._value(getattr(old, field), f"previous {old.lane_id}.{field}")
                if value < baseline:
                    raise RewardError("Cumulative per-lane counter decreased; reset/rebase semantics must be confirmed")
                value -= baseline
            values.append(value)
        try:
            result = math.fsum(values)
        except OverflowError as exc:
            raise RewardError("Reward lane aggregation overflow") from exc
        return result / len(values) if component.aggregation == "mean" else result

    def _switch(self, previous: Observation, transition: StepResult) -> float:
        current = transition.observation
        old, new = previous.current_target_green_phase, current.current_target_green_phase
        if any(type(phase) is not int or phase not in self.config.actions.permitted_target_phases for phase in (old, new)):
            raise RewardError("Switching cost requires verified previous/current target green phases")
        feedback = transition.feedback
        if feedback is None:
            raise RewardError("Switching cost requires verified applied-action feedback")
        try:
            requested = self.config.actions.request(feedback.requested.action_index)
            self.config.actions.validate_feedback(feedback, requested)
        except (ActionError, AdapterError, AttributeError) as exc:
            raise RewardError("Switching feedback is invalid or disagrees with action mapping") from exc
        if feedback.status in (RequestStatus.APPLIED, RequestStatus.OVERRIDDEN):
            if feedback.applied_target_green_phase != new:
                raise RewardError("Applied feedback and verified current target green phase disagree")
            return float(new != old)
        if new != old or feedback.applied_target_green_phase not in (None, old):
            raise RewardError("Target changed without verified applied/overridden feedback")
        return 0.0

    def calculate_details(self, previous: Observation, transition: StepResult) -> RewardEvaluation:
        if not isinstance(previous, Observation) or not isinstance(transition, StepResult) or not isinstance(transition.observation, Observation):
            raise RewardError("Candidate reward requires structured observations and StepResult")
        current = transition.observation
        for observation in (previous, current):
            if observation.schema_version != self.config.measurement_schema_version or tuple(lane.lane_id for lane in observation.lanes) != self.config.lane_ordering:
                raise RewardError("Reward measurement schema version or lane ordering mismatch")
        if current.simulation_time_seconds <= previous.simulation_time_seconds:
            raise RewardError("Reward decision time must strictly increase")
        if type(transition.is_mock) is not bool or transition.is_mock != self.is_synthetic:
            raise RewardError("Reward synthetic label and transition mock label must agree")
        terms = []
        for name, sign in (("waiting", -1), ("queue", -1), ("throughput", 1), ("switching", -1)):
            component = getattr(self.config, name)
            raw = None
            if component.enabled:
                if name == "waiting":
                    raw = self._lanes(previous, current, name, "waiting_seconds")
                elif name == "queue":
                    if current.queue_unit != component.unit:
                        raise RewardError("Queue reward unit does not match queue measurements")
                    raw = self._lanes(previous, current, name, "queue_length")
                elif name == "throughput":
                    self._window(previous, current, component.measurement_mode)
                    raw = self._value(current.throughput_vehicles, "throughput_vehicles")
                    if component.measurement_mode == "cumulative":
                        baseline = self._value(previous.throughput_vehicles, "previous throughput_vehicles")
                        if raw < baseline:
                            raise RewardError("Cumulative throughput counter decreased")
                        raw -= baseline
                else:
                    raw = self._switch(previous, transition)
            contribution = 0.0 if raw is None else sign * component.weight * raw
            if not math.isfinite(contribution):
                raise RewardError(f"Weighted reward component overflow: {name}")
            terms.append(RewardTerm(name, component.enabled, raw, contribution, component.weight,
                                    component.unit, component.aggregation, component.measurement_mode))
        try:
            total = math.fsum(term.contribution for term in terms)
        except OverflowError as exc:
            raise RewardError("Weighted reward total overflow") from exc
        return RewardEvaluation(total, tuple(terms), self.config.version)

    def calculate(self, previous: Observation, transition: StepResult) -> float:
        return self.calculate_details(previous, transition).total

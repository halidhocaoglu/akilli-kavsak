"""Structured measurements, without a finalized observation vector."""

from dataclasses import dataclass
from enum import Enum
import math
from typing import Protocol, runtime_checkable

from ..errors import ObservationError


def _nonnegative(value: float, name: str) -> None:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ObservationError(f"{name} must be finite and non-negative")


@dataclass(frozen=True)
class LaneMeasurement:
    lane_id: str
    vehicle_count: int | None = None
    queue_length: float | None = None
    waiting_seconds: float | None = None

    def __post_init__(self):
        if not isinstance(self.lane_id, str) or not self.lane_id.strip():
            raise ObservationError("lane_id must be non-empty")
        if self.vehicle_count is not None:
            if type(self.vehicle_count) is not int or self.vehicle_count < 0:
                raise ObservationError("vehicle_count must be a non-negative integer or None")
        for name in ("queue_length", "waiting_seconds"):
            if getattr(self, name) is not None:
                _nonnegative(getattr(self, name), name)


@dataclass(frozen=True)
class MeasurementWindow:
    start_seconds: float
    end_seconds: float
    is_warmup: bool

    def __post_init__(self):
        _nonnegative(self.start_seconds, "window start")
        _nonnegative(self.end_seconds, "window end")
        if self.end_seconds < self.start_seconds or type(self.is_warmup) is not bool:
            raise ObservationError("Measurement window must be ordered and is_warmup boolean")


@dataclass(frozen=True)
class Observation:
    schema_version: str
    lanes: tuple[LaneMeasurement, ...]
    queue_unit: str | None
    current_signal_phase: int
    elapsed_phase_seconds: float
    simulation_time_seconds: float
    measurement_window: MeasurementWindow
    throughput_vehicles: int | None = None
    # Verified active green target, not inferred from an instantaneous transition
    # phase or the AI's most recent request. Production reporting is provisional.
    current_target_green_phase: int | None = None

    def __post_init__(self):
        if not isinstance(self.schema_version, str) or not self.schema_version.strip():
            raise ObservationError("Observation schema_version is required")
        if not isinstance(self.lanes, (tuple, list)) or not self.lanes:
            raise ObservationError("Observation requires explicitly supplied lane measurements")
        if any(not isinstance(lane, LaneMeasurement) for lane in self.lanes):
            raise ObservationError("lanes must contain LaneMeasurement records")
        object.__setattr__(self, "lanes", tuple(self.lanes))
        if len({lane.lane_id for lane in self.lanes}) != len(self.lanes):
            raise ObservationError("Duplicate lane identifiers")
        if self.queue_unit not in (None, "vehicles", "meters"):
            raise ObservationError("queue_unit must be vehicles, meters or None")
        if self.queue_unit is None and any(lane.queue_length is not None for lane in self.lanes):
            raise ObservationError("Queue measurements require an explicit queue_unit")
        if type(self.current_signal_phase) is not int or self.current_signal_phase < 0:
            raise ObservationError("current_signal_phase must be a non-negative integer")
        _nonnegative(self.elapsed_phase_seconds, "elapsed_phase_seconds")
        _nonnegative(self.simulation_time_seconds, "simulation_time_seconds")
        if self.elapsed_phase_seconds > self.simulation_time_seconds:
            raise ObservationError("Phase elapsed time cannot exceed simulation time")
        if not isinstance(self.measurement_window, MeasurementWindow):
            raise ObservationError("measurement_window must be a MeasurementWindow record")
        if self.measurement_window.end_seconds > self.simulation_time_seconds:
            raise ObservationError("Measurement window cannot end in the future")
        if self.throughput_vehicles is not None:
            if type(self.throughput_vehicles) is not int or self.throughput_vehicles < 0:
                raise ObservationError("throughput_vehicles must be a non-negative integer or None")
        if self.current_target_green_phase is not None:
            if type(self.current_target_green_phase) is not int or self.current_target_green_phase < 0:
                raise ObservationError("current_target_green_phase must be a non-negative integer or None")


class RequestStatus(str, Enum):
    APPLIED = "applied"
    DEFERRED = "deferred"
    OVERRIDDEN = "overridden"
    REJECTED = "rejected"


@dataclass(frozen=True)
class PhaseRequest:
    action_index: int
    target_green_phase: int


@dataclass(frozen=True)
class ActionFeedback:
    requested: PhaseRequest
    status: RequestStatus
    applied_target_green_phase: int | None
    reason: str | None


@dataclass(frozen=True)
class StepResult:
    observation: Observation
    feedback: ActionFeedback | None
    terminated: bool
    truncated: bool
    termination_reason: str | None
    is_mock: bool


@runtime_checkable
class SimulationAdapter(Protocol):
    """All target requests must pass through the simulation team's safety layer.

    advance() units and duration remain subject to team confirmation.
    The mock advances one explicitly scripted frame, without traffic dynamics.
    """

    is_mock: bool

    def initialize(self, scenario: str, seed: int) -> None: ...
    def reset(self) -> Observation: ...
    def get_observation(self) -> Observation: ...
    def get_valid_actions(self) -> tuple[int, ...]: ...
    def request_action(self, action_index: int) -> PhaseRequest: ...
    def request_target_phase(self, target_green_phase: int) -> PhaseRequest: ...
    def advance(self) -> StepResult: ...
    def close(self) -> None: ...

"""Script playback for interface tests, never a SUMO substitute or safety layer."""

from dataclasses import dataclass
from enum import Enum

from ..config import AIConfig
from ..errors import ActionError, AdapterError, ConfigurationError, LifecycleError, ObservationError
from .contract import ActionFeedback, Observation, PhaseRequest, RequestStatus, StepResult


@dataclass(frozen=True)
class MockFrame:
    observation: Observation
    valid_actions: tuple[int, ...]
    request_status: RequestStatus = RequestStatus.DEFERRED
    applied_target_green_phase: int | None = None
    reason: str | None = "synthetic scripted feedback"


class MockLifecycle(str, Enum):
    NEW = "new"
    READY = "ready"
    RUNNING = "running"
    TERMINATED = "terminated"
    CLOSED = "closed"


class MockSimulationAdapter:
    """Deterministic immutable frame sequence; seed is recorded, not used for RNG.

    Valid actions and requested/applied feedback come from fixtures. No timings,
    safety transitions, queues, rewards or scientific performance are generated.
    """

    is_mock = True
    _operations = frozenset({"initialize", "reset", "get_observation", "get_valid_actions", "request_action", "request_target_phase", "advance", "close"})

    def __init__(self, config: AIConfig, frames: tuple[MockFrame, ...], *, fail_on: frozenset[str] = frozenset()):
        if not isinstance(frames, (list, tuple)) or len(frames) < 2:
            raise ObservationError("MOCK requires at least two explicitly configured synthetic frames")
        if not isinstance(fail_on, frozenset) or not fail_on.issubset(self._operations):
            raise ConfigurationError("Unknown MOCK fault operation; fail_on must be a frozenset")
        self.config = config
        self.frames = tuple(frames)
        self.fail_on = fail_on
        self.state = MockLifecycle.NEW
        self.scenario: str | None = None
        self.seed: int | None = None
        self._index = 0
        self._pending: PhaseRequest | None = None
        first = self.frames[0].observation if isinstance(self.frames[0], MockFrame) else None
        previous_time = -1.0
        for frame in self.frames:
            if not isinstance(frame, MockFrame) or not isinstance(frame.observation, Observation):
                raise ObservationError("MOCK frames must contain validated Observation records")
            obs = frame.observation
            if obs.schema_version != first.schema_version or tuple(x.lane_id for x in obs.lanes) != tuple(x.lane_id for x in first.lanes) or obs.queue_unit != first.queue_unit:
                raise ObservationError("MOCK observation schema, lane ordering and units must remain stable")
            if obs.simulation_time_seconds <= previous_time:
                raise ObservationError("MOCK frame simulation times must strictly increase")
            previous_time = obs.simulation_time_seconds
            if not isinstance(frame.valid_actions, tuple):
                raise ActionError("MOCK valid_actions must be a tuple of distinct action indices")
            for action in frame.valid_actions:
                self._validate_index(action)
            if len(set(frame.valid_actions)) != len(frame.valid_actions):
                raise ActionError("MOCK valid_actions must contain distinct action indices")
            if not isinstance(frame.request_status, RequestStatus):
                raise ActionError("MOCK feedback requires a RequestStatus")
            phase = frame.applied_target_green_phase
            if phase is not None and (type(phase) is not int or phase not in config.reported_simulation.permitted_target_green_phases):
                raise ActionError("MOCK applied target phase must be a permitted green phase")
            if frame.request_status in (RequestStatus.APPLIED, RequestStatus.OVERRIDDEN) and phase is None:
                raise ActionError("MOCK applied/overridden feedback requires an applied target phase")

    def _check(self, operation: str, allowed: tuple[MockLifecycle, ...]) -> None:
        if self.state not in allowed:
            raise LifecycleError(f"MOCK {operation} unavailable in state {self.state.value}")
        if operation in self.fail_on:
            raise AdapterError(f"MOCK injected {operation} failure; no production operation performed")

    def _validate_index(self, action: int) -> None:
        if type(action) is not int or not 0 <= action < len(self.config.provisional_ai.action_mapping):
            raise ActionError(f"MOCK invalid action index: {action!r}")

    def initialize(self, scenario: str, seed: int) -> None:
        self._check("initialize", (MockLifecycle.NEW,))
        if scenario not in self.config.reported_simulation.scenarios:
            raise ConfigurationError(f"MOCK unknown scenario: {scenario!r}")
        if type(seed) is not int or seed < 0:
            raise ConfigurationError("MOCK seed must be a non-negative integer")
        self.scenario, self.seed = scenario, seed
        self.state = MockLifecycle.READY

    def reset(self) -> Observation:
        self._check("reset", (MockLifecycle.READY, MockLifecycle.RUNNING, MockLifecycle.TERMINATED))
        self._index, self._pending = 0, None
        self.state = MockLifecycle.RUNNING
        return self.frames[0].observation

    def get_observation(self) -> Observation:
        self._check("get_observation", (MockLifecycle.RUNNING, MockLifecycle.TERMINATED))
        return self.frames[self._index].observation

    def get_valid_actions(self) -> tuple[int, ...]:
        self._check("get_valid_actions", (MockLifecycle.RUNNING, MockLifecycle.TERMINATED))
        return () if self.state == MockLifecycle.TERMINATED else self.frames[self._index].valid_actions

    def request_action(self, action_index: int) -> PhaseRequest:
        self._check("request_action", (MockLifecycle.RUNNING,))
        self._validate_index(action_index)
        if self._pending is not None:
            raise LifecycleError("MOCK already has a pending request; advance or reset first")
        if action_index not in self.frames[self._index].valid_actions:
            raise ActionError("MOCK action is not in the explicitly scripted valid action set")
        self._pending = PhaseRequest(action_index, self.config.provisional_ai.action_mapping[action_index])
        return self._pending

    def request_target_phase(self, target_green_phase: int) -> PhaseRequest:
        self._check("request_target_phase", (MockLifecycle.RUNNING,))
        mapping = self.config.provisional_ai.action_mapping
        if type(target_green_phase) is not int or target_green_phase not in mapping:
            raise ActionError(f"MOCK unsupported target green phase: {target_green_phase!r}")
        return self.request_action(mapping.index(target_green_phase))

    def advance(self) -> StepResult:
        self._check("advance", (MockLifecycle.RUNNING,))
        frame = self.frames[self._index + 1]
        feedback = None
        if self._pending is not None:
            if frame.request_status == RequestStatus.APPLIED and frame.applied_target_green_phase != self._pending.target_green_phase:
                raise AdapterError("MOCK scripted APPLIED feedback contradicts the requested phase; use OVERRIDDEN")
            feedback = ActionFeedback(self._pending, frame.request_status, frame.applied_target_green_phase, frame.reason)
        self._index += 1
        self._pending = None
        terminated = self._index == len(self.frames) - 1
        if terminated:
            self.state = MockLifecycle.TERMINATED
        return StepResult(frame.observation, feedback, terminated, False, "mock_script_exhausted" if terminated else None, True)

    def close(self) -> None:
        self._check("close", tuple(MockLifecycle))
        self._pending = None
        self.state = MockLifecycle.CLOSED

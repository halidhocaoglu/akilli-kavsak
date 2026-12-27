"""Configurable action encoding and masks, without a traffic safety policy."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .adapters.contract import ActionFeedback, PhaseRequest, RequestStatus
from .config import AIConfig
from .errors import ActionError, AdapterError, ConfigurationError


@dataclass(frozen=True)
class ActionCodec:
    mapping: tuple[int, ...]
    permitted_target_phases: tuple[int, ...]
    confirmed: bool

    def __post_init__(self):
        for values in (self.mapping, self.permitted_target_phases):
            if not isinstance(values, tuple) or not values or any(type(value) is not int or value < 0 for value in values):
                raise ConfigurationError("Action phases must be explicit tuples of non-negative integers")
            if len(set(values)) != len(values):
                raise ConfigurationError("Action phases must be distinct")
        if not set(self.mapping).issubset(self.permitted_target_phases) or type(self.confirmed) is not bool:
            raise ConfigurationError("Action mapping must use permitted green targets and an explicit confirmation flag")

    @classmethod
    def from_config(cls, config: AIConfig) -> "ActionCodec":
        return cls(config.provisional_ai.action_mapping, config.reported_simulation.permitted_target_green_phases,
                   config.provisional_ai.action_mapping_confirmed)

    @property
    def count(self) -> int:
        return len(self.mapping)

    def request(self, action: int) -> PhaseRequest:
        if isinstance(action, (bool, np.bool_)) or not isinstance(action, Integral) or not 0 <= action < self.count:
            raise ActionError(f"Invalid discrete action index: {action!r}")
        return PhaseRequest(int(action), self.mapping[int(action)])

    def index_for_phase(self, phase: int) -> int:
        if type(phase) is not int or phase not in self.mapping:
            raise ActionError(f"Unsupported target green phase: {phase!r}")
        return self.mapping.index(phase)

    def validate_availability(self, actions: tuple[int, ...]) -> tuple[int, ...]:
        if not isinstance(actions, tuple) or any(type(action) is not int or not 0 <= action < self.count for action in actions):
            raise ActionError("Valid actions must be a tuple of supported integer indices")
        if len(set(actions)) != len(actions):
            raise ActionError("Valid actions must be distinct")
        return actions

    def mask(self, actions: tuple[int, ...]) -> np.ndarray:
        self.validate_availability(actions)
        result = np.zeros(self.count, dtype=np.bool_)
        result[list(actions)] = True
        return result

    def actions_from_mask(self, mask: np.ndarray) -> tuple[int, ...]:
        if not isinstance(mask, np.ndarray) or mask.shape != (self.count,) or mask.dtype != np.dtype("bool"):
            raise ActionError(f"Action mask must be a boolean ndarray of shape {(self.count,)}")
        return tuple(int(index) for index in np.flatnonzero(mask))

    def require_available(self, action: int, available: tuple[int, ...]) -> PhaseRequest:
        requested = self.request(action)
        if requested.action_index not in self.validate_availability(available):
            raise ActionError("Action is currently unavailable; no target request or simulation advancement performed")
        return requested

    def validate_feedback(self, feedback: ActionFeedback, requested: PhaseRequest) -> None:
        if not isinstance(feedback, ActionFeedback) or feedback.requested != requested or not isinstance(feedback.status, RequestStatus):
            raise AdapterError("Adapter feedback does not match the requested action")
        if not isinstance(feedback.requested, PhaseRequest) or type(feedback.requested.action_index) is not int or type(feedback.requested.target_green_phase) is not int:
            raise AdapterError("Adapter feedback must contain a typed phase request")
        if self.request(feedback.requested.action_index) != feedback.requested:
            raise AdapterError("Adapter feedback disagrees with action mapping")
        if feedback.reason is not None and (not isinstance(feedback.reason, str) or not feedback.reason.strip()):
            raise AdapterError("Adapter reasons must be non-empty text or None")
        applied = feedback.applied_target_green_phase
        if applied is not None and (type(applied) is not int or applied not in self.permitted_target_phases):
            raise AdapterError("Adapter feedback contains an unsupported applied green target")
        if feedback.status is RequestStatus.APPLIED and applied != requested.target_green_phase:
            raise AdapterError("APPLIED feedback must match the requested green target")
        if feedback.status is RequestStatus.OVERRIDDEN and applied is None:
            raise AdapterError("OVERRIDDEN feedback requires an applied green target")

    def to_metadata(self) -> dict:
        return {"mapping": list(self.mapping), "permitted_target_phases": list(self.permitted_target_phases),
                "confirmed": self.confirmed}

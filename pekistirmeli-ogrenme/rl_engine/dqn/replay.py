"""Bounded uniform replay, preserving masks, end flags and observation provenance."""

from copy import deepcopy
from dataclasses import asdict, dataclass, replace
import math
from numbers import Real

import numpy as np

from ..actions import ActionCodec
from ..environment.schema import ObservationSchema
from ..errors import ActionError, ConfigurationError, ObservationError, ReplayError


@dataclass(frozen=True)
class ReplayTransition:
    observation: np.ndarray
    action: int  # Selected/requested action INDEX; never an applied SUMO phase.
    reward: float
    next_observation: np.ndarray
    terminated: bool
    truncated: bool
    action_mask: np.ndarray
    next_action_mask: np.ndarray
    next_observation_source: str  # Explicit "step" or "final"; no auto-reset observation.


@dataclass(frozen=True)
class ReplayBatch:
    observations: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_observations: np.ndarray
    terminated: np.ndarray
    truncated: np.ndarray
    action_masks: np.ndarray
    next_action_masks: np.ndarray
    next_observation_sources: tuple[str, ...]


def float32_observation(values: np.ndarray, schema: ObservationSchema) -> np.ndarray:
    vector = schema.validate_vector(values)
    with np.errstate(over="ignore", invalid="ignore"):
        converted = vector.astype(np.float32)
    if not np.isfinite(converted).all():
        raise ObservationError("Observation cannot be represented as finite float32 DQN input")
    return converted


class ReplayBuffer:
    def __init__(self, capacity: int, schema: ObservationSchema, actions: ActionCodec, *, seed: int):
        if type(capacity) is not int or capacity < 1:
            raise ConfigurationError("Replay capacity must be a positive integer")
        if not isinstance(schema, ObservationSchema) or not isinstance(actions, ActionCodec):
            raise ConfigurationError("Replay requires the existing observation schema and action codec")
        if type(seed) is not int or seed < 0:
            raise ConfigurationError("Replay seed must be a non-negative integer")
        self.capacity, self.schema, self.actions = capacity, schema, actions
        self._rng = np.random.default_rng(seed)
        self._storage: list[ReplayTransition | None] = [None] * capacity
        self._size = self._write = self.insertions = 0

    def __len__(self) -> int:
        return self._size

    def _validate(self, transition: ReplayTransition) -> ReplayTransition:
        if not isinstance(transition, ReplayTransition):
            raise ReplayError("Replay requires a ReplayTransition")
        try:
            # Keep the schema dtype in storage, but require float32 representability.
            float32_observation(transition.observation, self.schema)
            float32_observation(transition.next_observation, self.schema)
            requested = self.actions.request(transition.action)
            available = self.actions.actions_from_mask(transition.action_mask)
            self.actions.require_available(requested.action_index, available)
            next_available = self.actions.actions_from_mask(transition.next_action_mask)
        except (ObservationError, ActionError) as exc:
            raise ReplayError(f"Invalid replay transition: {exc}") from exc
        if any(type(flag) is not bool for flag in (transition.terminated, transition.truncated)):
            raise ReplayError("Replay terminated/truncated flags must be separate booleans")
        if isinstance(transition.reward, (bool, np.bool_)) or not isinstance(transition.reward, Real) or not math.isfinite(transition.reward):
            raise ReplayError("Replay reward must be a finite real scalar")
        if abs(transition.reward) > float(np.finfo(np.float32).max):
            raise ReplayError("Replay reward cannot be represented in float32")
        source = transition.next_observation_source
        if not isinstance(source, str) or source not in ("step", "final"):
            raise ReplayError("Next observation source must be step or final; auto-reset/reset observations are forbidden")
        if (transition.terminated or transition.truncated) != (source == "final"):
            raise ReplayError("Episode-ending transitions require a verified final observation; active steps require step provenance")
        if not transition.terminated and not next_available:
            raise ReplayError("Non-terminal/truncated transition cannot bootstrap without a verified continuation action mask")
        result = replace(transition, action=requested.action_index, reward=float(transition.reward),
                         observation=transition.observation.copy(), next_observation=transition.next_observation.copy(),
                         action_mask=transition.action_mask.copy(), next_action_mask=transition.next_action_mask.copy())
        for values in (result.observation, result.next_observation, result.action_mask, result.next_action_mask):
            values.setflags(write=False)
        return result

    def append(self, transition: ReplayTransition) -> None:
        validated = self._validate(transition)
        self._storage[self._write] = validated
        self._write = (self._write + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)
        self.insertions += 1

    def transition(self, index: int) -> ReplayTransition:
        """Return an isolated snapshot in oldest-to-newest order."""
        if type(index) is not int or not 0 <= index < self._size:
            raise ReplayError("Replay transition index is out of range")
        value = self._storage[(self._write - self._size + index) % self.capacity]
        return replace(value, observation=value.observation.copy(), next_observation=value.next_observation.copy(),
                       action_mask=value.action_mask.copy(), next_action_mask=value.next_action_mask.copy())

    @staticmethod
    def _batch(transitions: list[ReplayTransition]) -> ReplayBatch:
        return ReplayBatch(
            np.stack([item.observation for item in transitions]),
            np.asarray([item.action for item in transitions], dtype=np.int64),
            np.asarray([item.reward for item in transitions], dtype=np.float32),
            np.stack([item.next_observation for item in transitions]),
            np.asarray([item.terminated for item in transitions], dtype=np.bool_),
            np.asarray([item.truncated for item in transitions], dtype=np.bool_),
            np.stack([item.action_mask for item in transitions]),
            np.stack([item.next_action_mask for item in transitions]),
            tuple(item.next_observation_source for item in transitions),
        )

    def sample(self, batch_size: int) -> ReplayBatch:
        if type(batch_size) is not int or batch_size < 1 or batch_size > self._size:
            raise ReplayError("Cannot sample replay before enough experiences exist; batch size must be positive")
        indices = self._rng.choice(self._size, size=batch_size, replace=False)
        return self._batch([self._storage[(self._write - self._size + int(index)) % self.capacity] for index in indices])

    def validate_batch(self, batch: ReplayBatch) -> ReplayBatch:
        if not isinstance(batch, ReplayBatch) or not isinstance(batch.actions, np.ndarray) or batch.actions.ndim != 1 or not batch.actions.size:
            raise ReplayError("Replay batch requires a non-empty action vector")
        size = len(batch.actions)
        shapes = {
            "observations": ((size, self.schema.dimension), np.dtype(self.schema.dtype)),
            "next_observations": ((size, self.schema.dimension), np.dtype(self.schema.dtype)),
            "actions": ((size,), np.dtype("int64")), "rewards": ((size,), np.dtype("float32")),
            "terminated": ((size,), np.dtype("bool")), "truncated": ((size,), np.dtype("bool")),
            "action_masks": ((size, self.actions.count), np.dtype("bool")),
            "next_action_masks": ((size, self.actions.count), np.dtype("bool")),
        }
        for name, (shape, dtype) in shapes.items():
            values = getattr(batch, name)
            if not isinstance(values, np.ndarray) or values.shape != shape or values.dtype != dtype:
                raise ReplayError(f"Replay batch {name} shape/dtype mismatch")
        if not isinstance(batch.next_observation_sources, tuple) or len(batch.next_observation_sources) != size:
            raise ReplayError("Replay batch must preserve observation provenance for every transition")
        rows = [self._validate(ReplayTransition(
            batch.observations[index], int(batch.actions[index]), float(batch.rewards[index]), batch.next_observations[index],
            bool(batch.terminated[index]), bool(batch.truncated[index]), batch.action_masks[index], batch.next_action_masks[index],
            batch.next_observation_sources[index])) for index in range(size)]
        return self._batch(rows)

    def state_dict(self) -> dict:
        return {"capacity": self.capacity, "insertions": self.insertions,
                "schema": self.schema.to_metadata(), "actions": self.actions.to_metadata(),
                "rng_state": deepcopy(self._rng.bit_generator.state),
                "transitions": [asdict(self.transition(index)) for index in range(len(self))]}

    def checkpoint_state(self) -> dict:
        """Columnar episode-boundary snapshot, without one archive object per row."""
        batch = self._batch([self.transition(index) for index in range(len(self))]) if len(self) else None
        return {"format": "columnar-v1", "capacity": self.capacity, "insertions": self.insertions,
                "schema": self.schema.to_metadata(), "actions": self.actions.to_metadata(),
                "rng_state": deepcopy(self._rng.bit_generator.state), "batch": asdict(batch) if batch is not None else None}

    def load_checkpoint_state(self, state: dict) -> None:
        """Validate into a fresh buffer before replacing any existing replay state."""
        if not isinstance(state, dict) or set(state) != {"format", "capacity", "insertions", "schema", "actions", "rng_state", "batch"}:
            raise ReplayError("Invalid replay checkpoint fields")
        if state["format"] != "columnar-v1" or type(state["capacity"]) is not int or state["capacity"] != self.capacity:
            raise ReplayError("Replay checkpoint format/capacity mismatch")
        if state["schema"] != self.schema.to_metadata() or state["actions"] != self.actions.to_metadata():
            raise ReplayError("Replay checkpoint schema/action mismatch")
        insertions = state["insertions"]
        if type(insertions) is not int or insertions < 0:
            raise ReplayError("Invalid replay insertion counter")
        fresh = ReplayBuffer(self.capacity, self.schema, self.actions, seed=0)
        try:
            fresh._rng.bit_generator.state = deepcopy(state["rng_state"])
            if state["batch"] is not None:
                raw = ReplayBatch(**state["batch"])
                if not isinstance(raw.actions, np.ndarray) or raw.actions.size > self.capacity:
                    raise ReplayError("Replay checkpoint exceeds capacity")
                batch = fresh.validate_batch(raw)
                for index in range(len(batch.actions)):
                    fresh.append(ReplayTransition(batch.observations[index], int(batch.actions[index]), float(batch.rewards[index]),
                        batch.next_observations[index], bool(batch.terminated[index]), bool(batch.truncated[index]),
                        batch.action_masks[index], batch.next_action_masks[index], batch.next_observation_sources[index]))
            if len(fresh) != min(insertions, self.capacity):
                raise ReplayError("Replay checkpoint size/insertion count mismatch")
        except (TypeError, ValueError, KeyError) as exc:
            if isinstance(exc, ReplayError):
                raise
            raise ReplayError(f"Invalid replay checkpoint: {exc}") from exc
        self._storage, self._size, self._write, self._rng = fresh._storage, fresh._size, fresh._write, fresh._rng
        self.insertions = insertions

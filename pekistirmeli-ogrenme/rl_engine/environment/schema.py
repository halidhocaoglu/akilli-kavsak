"""Explicit feature selection without production dimension or normalization defaults."""

from dataclasses import dataclass
import math

from gymnasium import spaces
import numpy as np

from ..adapters.contract import Observation
from ..errors import ConfigurationError, ObservationError


LANE_FIELDS = frozenset({"vehicle_count", "queue_length", "waiting_seconds"})
GLOBAL_FIELDS = frozenset({"current_signal_phase", "elapsed_phase_seconds", "simulation_time_seconds", "throughput_vehicles"})


@dataclass(frozen=True)
class FeatureSpec:
    field: str
    lane_id: str | None
    minimum: float
    maximum: float

    def __post_init__(self):
        if not isinstance(self.field, str) or self.field not in LANE_FIELDS | GLOBAL_FIELDS:
            raise ConfigurationError(f"Unsupported observation feature: {self.field!r}")
        if self.field in LANE_FIELDS:
            if not isinstance(self.lane_id, str) or not self.lane_id.strip():
                raise ConfigurationError("Per-lane features require an explicit lane_id")
        elif self.lane_id is not None:
            raise ConfigurationError("Global features must not specify a lane_id")
        for value in (self.minimum, self.maximum):
            if type(value) not in (int, float) or math.isnan(value):
                raise ConfigurationError("Feature bounds must be numeric and must not be NaN")
        if self.minimum >= self.maximum:
            raise ConfigurationError("Feature minimum must be less than maximum")


@dataclass(frozen=True)
class ObservationSchema:
    version: str
    lane_ordering: tuple[str, ...]
    features: tuple[FeatureSpec, ...]
    dtype: str
    queue_unit: str | None
    is_synthetic: bool

    def __post_init__(self):
        if not isinstance(self.version, str) or not self.version.strip():
            raise ConfigurationError("Observation schema version is required")
        if not isinstance(self.lane_ordering, tuple) or not self.lane_ordering:
            raise ConfigurationError("Observation schema requires an explicit lane_ordering tuple")
        if any(not isinstance(name, str) or not name.strip() for name in self.lane_ordering):
            raise ConfigurationError("Lane identifiers must be non-empty strings")
        if len(set(self.lane_ordering)) != len(self.lane_ordering):
            raise ConfigurationError("Schema lane identifiers must be distinct")
        if not isinstance(self.features, tuple) or not self.features or any(not isinstance(feature, FeatureSpec) for feature in self.features):
            raise ConfigurationError("Observation features must be a non-empty tuple of FeatureSpec")
        keys = [(feature.lane_id, feature.field) for feature in self.features]
        if len(set(keys)) != len(keys):
            raise ConfigurationError("Observation features must be distinct")
        if any(feature.lane_id is not None and feature.lane_id not in self.lane_ordering for feature in self.features):
            raise ConfigurationError("Feature lane_id must occur in lane_ordering")
        if not isinstance(self.dtype, str) or self.dtype not in ("float32", "float64"):
            raise ConfigurationError("Observation dtype must be float32 or float64")
        if self.queue_unit not in (None, "vehicles", "meters") or type(self.is_synthetic) is not bool:
            raise ConfigurationError("Invalid queue unit or synthetic schema label")
        if any(feature.field == "queue_length" for feature in self.features) and self.queue_unit is None:
            raise ConfigurationError("Queue features require an explicit unit")
        # Reject finite bounds that would overflow or collapse after dtype conversion.
        with np.errstate(over="ignore", invalid="ignore"):
            low = np.asarray([feature.minimum for feature in self.features], dtype=self.dtype)
            high = np.asarray([feature.maximum for feature in self.features], dtype=self.dtype)
        for index, feature in enumerate(self.features):
            if (math.isfinite(feature.minimum) and not np.isfinite(low[index])) or (math.isfinite(feature.maximum) and not np.isfinite(high[index])) or low[index] >= high[index]:
                raise ConfigurationError("Feature bounds are not representable in the configured dtype")

    def make_space(self) -> spaces.Box:
        return spaces.Box(
            low=np.asarray([feature.minimum for feature in self.features], dtype=self.dtype),
            high=np.asarray([feature.maximum for feature in self.features], dtype=self.dtype),
            dtype=np.dtype(self.dtype),
        )

    def validate_vector(self, values: np.ndarray) -> np.ndarray:
        if not isinstance(values, np.ndarray) or values.shape != (len(self.features),):
            raise ObservationError(f"Observation must be an ndarray of shape {(len(self.features),)}")
        if values.dtype != np.dtype(self.dtype):
            raise ObservationError(f"Observation dtype must be {self.dtype}")
        if not np.isfinite(values).all():
            raise ObservationError("Observation values must be finite")
        if not self.make_space().contains(values):
            raise ObservationError("Observation values exceed configured feature bounds")
        return values.copy()

    def encode(self, observation: Observation) -> np.ndarray:
        if not isinstance(observation, Observation):
            raise ObservationError("Adapter must return a structured Observation")
        if observation.schema_version != self.version:
            raise ObservationError("Observation schema version mismatch")
        if tuple(lane.lane_id for lane in observation.lanes) != self.lane_ordering:
            raise ObservationError("Observation lane identifiers or ordering mismatch")
        if observation.queue_unit != self.queue_unit:
            raise ObservationError("Observation queue unit mismatch")
        lanes = {lane.lane_id: lane for lane in observation.lanes}
        values = []
        for feature in self.features:
            source = observation if feature.lane_id is None else lanes[feature.lane_id]
            value = getattr(source, feature.field)
            if type(value) not in (int, float) or not math.isfinite(value):
                raise ObservationError(f"Missing or non-finite observation feature: {feature.field}")
            if not feature.minimum <= value <= feature.maximum:
                raise ObservationError(f"Observation feature outside bounds: {feature.field}")
            values.append(value)
        with np.errstate(over="ignore", invalid="ignore"):
            vector = np.asarray(values, dtype=self.dtype)
        return self.validate_vector(vector)

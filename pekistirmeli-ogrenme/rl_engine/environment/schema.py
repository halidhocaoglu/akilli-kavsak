"""Explicit feature selection without production dimension or normalization defaults."""

from dataclasses import dataclass
import math

from gymnasium import spaces
import numpy as np

from ..adapters.contract import Observation
from ..errors import ConfigurationError, ObservationError


LANE_FIELDS = frozenset({"vehicle_count", "queue_length", "waiting_seconds"})
GLOBAL_FIELDS = frozenset({"current_signal_phase", "current_target_green_phase", "elapsed_phase_seconds", "simulation_time_seconds", "throughput_vehicles"})


@dataclass(frozen=True)
class NormalizationSpec:
    """Fixed, serializable transforms; no fitting on any episode data."""

    strategy: str
    scale: float | None = None
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self):
        if self.strategy not in ("identity", "scale", "minmax"):
            raise ConfigurationError("Normalization strategy must be identity, scale or minmax; fitting is not supported")
        for value in (self.scale, self.minimum, self.maximum):
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value)):
                raise ConfigurationError("Normalization parameters must be explicitly supplied finite numbers")
        if self.strategy == "identity" and any(value is not None for value in (self.scale, self.minimum, self.maximum)):
            raise ConfigurationError("Identity normalization does not accept parameters")
        if self.strategy == "scale" and (self.scale is None or self.scale <= 0 or self.minimum is not None or self.maximum is not None):
            raise ConfigurationError("Scale normalization requires only a positive scale")
        if self.strategy == "minmax":
            if self.scale is not None or self.minimum is None or self.maximum is None or self.minimum >= self.maximum:
                raise ConfigurationError("Minmax normalization requires explicit increasing minimum/maximum")
            if not math.isfinite(self.maximum - self.minimum):
                raise ConfigurationError("Minmax normalization range must be finite")

    def transform(self, value: float) -> float:
        if self.strategy == "scale":
            return value / self.scale
        if self.strategy == "minmax":
            return (value - self.minimum) / (self.maximum - self.minimum)
        return value

    def to_metadata(self) -> dict:
        return {"strategy": self.strategy, "scale": self.scale, "minimum": self.minimum,
                "maximum": self.maximum, "fitted": False}


@dataclass(frozen=True)
class FeatureSpec:
    field: str
    lane_id: str | None
    minimum: float
    maximum: float
    unit: str | None = None
    encoding: str = "scalar"
    categories: tuple[int, ...] = ()
    normalization: NormalizationSpec | None = None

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
        if self.unit is not None and (not isinstance(self.unit, str) or not self.unit.strip()):
            raise ConfigurationError("Feature unit must be non-empty text or None")
        if self.normalization is not None and not isinstance(self.normalization, NormalizationSpec):
            raise ConfigurationError("Feature normalization must be a NormalizationSpec")
        if self.encoding not in ("scalar", "one_hot") or not isinstance(self.categories, tuple):
            raise ConfigurationError("Feature encoding must be scalar or one_hot, with a categories tuple")
        if self.encoding == "scalar" and self.categories:
            raise ConfigurationError("Scalar features must not specify categories")
        if self.encoding == "one_hot":
            if self.field != "current_target_green_phase" or not self.categories:
                raise ConfigurationError("One-hot encoding requires explicit current target green phase categories")
            if any(type(phase) is not int or phase < 0 or not self.minimum <= phase <= self.maximum for phase in self.categories):
                raise ConfigurationError("One-hot phase categories must be non-negative integers within feature bounds")
            if len(set(self.categories)) != len(self.categories):
                raise ConfigurationError("One-hot categories must be distinct")
            if self.normalization is not None and self.normalization.strategy != "identity":
                raise ConfigurationError("One-hot features cannot be scaled or minmax normalized")

    @property
    def dimension(self) -> int:
        return len(self.categories) if self.encoding == "one_hot" else 1

    def bounds(self) -> tuple[tuple[float, float], ...]:
        if self.encoding == "one_hot":
            return ((0.0, 1.0),) * self.dimension
        norm = self.normalization or NormalizationSpec("identity")
        result = (norm.transform(self.minimum), norm.transform(self.maximum))
        if any(math.isfinite(raw) and not math.isfinite(value) for raw, value in zip((self.minimum, self.maximum), result)):
            raise ConfigurationError("Normalized bounds are not finite for finite input bounds")
        return (result,)


@dataclass(frozen=True)
class ObservationSchema:
    version: str
    lane_ordering: tuple[str, ...]
    features: tuple[FeatureSpec, ...]
    dtype: str
    queue_unit: str | None
    is_synthetic: bool
    state_version: str | None = None
    require_units: bool = False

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
        if self.state_version is not None and (not isinstance(self.state_version, str) or not self.state_version.strip()):
            raise ConfigurationError("State schema version must be non-empty text when supplied")
        if type(self.require_units) is not bool:
            raise ConfigurationError("require_units must be boolean")
        for feature in self.features:
            if self.require_units and feature.unit is None:
                raise ConfigurationError("Explicit units are required for every state feature")
            expected = (self.queue_unit if feature.field == "queue_length" else
                        "vehicles" if feature.field in ("vehicle_count", "throughput_vehicles") else
                        "phase_id" if feature.field in ("current_signal_phase", "current_target_green_phase") else "seconds")
            if feature.unit is not None and feature.unit != expected:
                raise ConfigurationError(f"Feature {feature.field} unit must agree with the raw measurement contract: {expected}")
        if any(feature.field == "queue_length" for feature in self.features) and self.queue_unit is None:
            raise ConfigurationError("Queue features require an explicit unit")
        # Reject finite bounds that would overflow or collapse after dtype conversion.
        bounds = [bound for feature in self.features for bound in feature.bounds()]
        with np.errstate(over="ignore", invalid="ignore"):
            low = np.asarray([bound[0] for bound in bounds], dtype=self.dtype)
            high = np.asarray([bound[1] for bound in bounds], dtype=self.dtype)
        for index, (minimum, maximum) in enumerate(bounds):
            if (math.isfinite(minimum) and not np.isfinite(low[index])) or (math.isfinite(maximum) and not np.isfinite(high[index])) or low[index] >= high[index]:
                raise ConfigurationError("Feature bounds are not representable in the configured dtype")

    @property
    def dimension(self) -> int:
        return sum(feature.dimension for feature in self.features)

    @property
    def output_version(self) -> str:
        return self.state_version or self.version

    @property
    def feature_names(self) -> tuple[str, ...]:
        result = []
        for feature in self.features:
            name = f"{feature.lane_id}.{feature.field}" if feature.lane_id is not None else feature.field
            if feature.encoding == "one_hot":
                result.extend(f"{name}={phase}" for phase in feature.categories)
            else:
                result.append(name)
        return tuple(result)

    def make_space(self) -> spaces.Box:
        bounds = [bound for feature in self.features for bound in feature.bounds()]
        return spaces.Box(
            low=np.asarray([bound[0] for bound in bounds], dtype=self.dtype),
            high=np.asarray([bound[1] for bound in bounds], dtype=self.dtype),
            dtype=np.dtype(self.dtype),
        )

    def validate_vector(self, values: np.ndarray) -> np.ndarray:
        if not isinstance(values, np.ndarray) or values.shape != (self.dimension,):
            raise ObservationError(f"Observation must be an ndarray of shape {(self.dimension,)}")
        if values.dtype != np.dtype(self.dtype):
            raise ObservationError(f"Observation dtype must be {self.dtype}")
        if not np.isfinite(values).all():
            raise ObservationError("Observation values must be finite")
        if not self.make_space().contains(values):
            raise ObservationError("Observation values exceed configured feature bounds")
        offset = 0
        for feature in self.features:
            if feature.encoding == "one_hot":
                group = values[offset:offset + feature.dimension]
                if not np.all((group == 0) | (group == 1)) or np.count_nonzero(group) != 1:
                    raise ObservationError("Observation one-hot group must contain exactly one 1 and otherwise 0")
            offset += feature.dimension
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
            if feature.encoding == "one_hot":
                if type(value) is not int or value not in feature.categories:
                    raise ObservationError("Verified target green phase is not in the configured one-hot categories")
                values.extend(float(value == phase) for phase in feature.categories)
            else:
                norm = feature.normalization or NormalizationSpec("identity")
                values.append(norm.transform(value))
        with np.errstate(over="ignore", invalid="ignore"):
            vector = np.asarray(values, dtype=self.dtype)
        return self.validate_vector(vector)

    def to_metadata(self) -> dict:
        def bound(value):
            return value if math.isfinite(value) else "-inf" if value < 0 else "inf"
        return {
            "measurement_schema_version": self.version, "observation_schema_version": self.output_version,
            "lane_ordering": list(self.lane_ordering), "dtype": self.dtype, "queue_unit": self.queue_unit,
            "is_synthetic": self.is_synthetic, "require_units": self.require_units,
            "dimension": self.dimension, "feature_names": list(self.feature_names),
            "features": [{"field": feature.field, "lane_id": feature.lane_id, "unit": feature.unit,
                          "minimum": bound(feature.minimum), "maximum": bound(feature.maximum),
                          "encoding": feature.encoding, "categories": list(feature.categories),
                          "normalization": (feature.normalization or NormalizationSpec("identity")).to_metadata()}
                         for feature in self.features],
        }

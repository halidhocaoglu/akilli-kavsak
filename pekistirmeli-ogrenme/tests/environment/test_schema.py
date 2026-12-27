from dataclasses import replace

import numpy as np
import pytest

from rl_engine.environment import FeatureSpec
from rl_engine.errors import ConfigurationError, ObservationError


def test_explicit_schema_controls_dimension_dtype_and_order(schema, frames):
    vector = schema.encode(frames[0].observation)
    np.testing.assert_array_equal(vector, np.array([2, 0, 0], dtype=np.float32))
    assert schema.make_space().contains(vector)
    alternative = replace(schema, features=tuple(reversed(schema.features)), dtype="float64")
    np.testing.assert_array_equal(alternative.encode(frames[0].observation), np.array([0, 0, 2], dtype=np.float64))
    assert len(alternative.features) == 3  # Synthetic only; not a production dimension.


@pytest.mark.parametrize("values", [
    np.array([[1, 2, 3]], dtype=np.float32),
    np.array([1, 2], dtype=np.float32),
    np.array([1, 2, 3], dtype=np.float64),
    np.array([1, np.nan, 3], dtype=np.float32),
    np.array([1, np.inf, 3], dtype=np.float32),
    np.array([-1, 2, 3], dtype=np.float32),
    np.array([1, 2, 3], dtype=object),
])
def test_vector_rejects_shape_dtype_nonfinite_and_bounds(schema, values):
    with pytest.raises(ObservationError):
        schema.validate_vector(values)


def test_raw_observation_must_match_schema_and_available_features(schema, frames):
    raw = frames[0].observation
    invalid = [
        replace(raw, schema_version="other-version"),
        replace(raw, lanes=tuple(reversed(raw.lanes))),
        replace(raw, queue_unit="meters"),
        replace(raw, lanes=(replace(raw.lanes[0], vehicle_count=None), raw.lanes[1])),
        replace(raw, lanes=(replace(raw.lanes[0], vehicle_count=101), raw.lanes[1])),
    ]
    for observation in invalid:
        with pytest.raises(ObservationError):
            schema.encode(observation)
    throughput = replace(schema, features=(FeatureSpec("throughput_vehicles", None, 0, 100),))
    with pytest.raises(ObservationError, match="Missing"):
        throughput.encode(raw)


def test_invalid_schema_has_controlled_errors(schema):
    for changes in (dict(lane_ordering=()), dict(lane_ordering=("same", "same")),
                    dict(features=(schema.features[0], schema.features[0])),
                    dict(dtype="int32"), dict(is_synthetic="yes"),
                    dict(features=(FeatureSpec("vehicle_count", "unknown", 0, 100),))):
        with pytest.raises(ConfigurationError):
            replace(schema, **changes)
    for bounds in ((float("nan"), 1), (2, 1), (0, True)):
        with pytest.raises(ConfigurationError):
            FeatureSpec("simulation_time_seconds", None, *bounds)
    with pytest.raises(ConfigurationError, match="representable"):
        replace(schema, features=(FeatureSpec("vehicle_count", "synthetic_A", 0, 1e100),))
    with pytest.raises(ConfigurationError, match="explicit unit"):
        replace(schema, queue_unit=None, features=(FeatureSpec("queue_length", "synthetic_A", 0, 100),))

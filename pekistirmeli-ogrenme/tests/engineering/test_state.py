from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

from rl_engine.candidate_config import load_candidate_config
from rl_engine.environment import FeatureSpec, NormalizationSpec
from rl_engine.errors import ConfigurationError, ObservationError


SOURCE = Path(__file__).resolve().parents[2] / "configs" / "synthetic_candidate.toml"


def test_synthetic_29_state_is_derived_and_deterministic(candidate, candidate_frames):
    schema = candidate.schema
    first = schema.encode(candidate_frames[0].observation)
    assert schema.is_synthetic and schema.require_units
    assert schema.dimension == 3 * len(schema.lane_ordering) + len(candidate.reward.actions.mapping) + 1 == 29
    assert first.shape == schema.make_space().shape == (schema.dimension,)
    assert first.dtype == np.float32 and np.isfinite(first).all()
    np.testing.assert_allclose(first[:8], np.arange(10, 18) / 20)
    np.testing.assert_allclose(first[8:16], 0.2)
    np.testing.assert_allclose(first[16:24], 0.1)
    np.testing.assert_array_equal(first[24:28], [1, 0, 0, 0])
    np.testing.assert_array_equal(first, schema.encode(candidate_frames[0].observation))


def test_feature_selection_order_and_dimensions_are_configurable(candidate, candidate_frames):
    schema = candidate.schema
    raw = candidate_frames[0].observation
    selected = replace(schema, features=(schema.features[-1], schema.features[1], schema.features[-2]), state_version="synthetic-state-reordered-v2")
    assert selected.dimension == 6
    assert selected.feature_names == ("elapsed_phase_seconds", "synthetic_1.vehicle_count",
                                      "current_target_green_phase=0", "current_target_green_phase=3",
                                      "current_target_green_phase=6", "current_target_green_phase=9")
    np.testing.assert_allclose(selected.encode(raw), [0, 11 / 20, 1, 0, 0, 0])
    reversed_schema = replace(schema, lane_ordering=tuple(reversed(schema.lane_ordering)))
    with pytest.raises(ObservationError, match="ordering"):
        reversed_schema.encode(raw)
    aligned = replace(raw, lanes=tuple(reversed(raw.lanes)))
    np.testing.assert_array_equal(reversed_schema.encode(aligned), schema.encode(raw))


def test_phase_one_hot_uses_verified_target_and_preserves_category_order(candidate, candidate_frames):
    schema = candidate.schema
    transition_phase = candidate_frames[1].observation
    assert transition_phase.current_signal_phase == 1  # Synthetic yellow phase.
    assert transition_phase.current_target_green_phase == 0
    np.testing.assert_array_equal(schema.encode(transition_phase)[24:28], [1, 0, 0, 0])
    one_hot = replace(schema.features[-2], categories=(9, 6, 3, 0))
    changed = replace(schema, features=(one_hot,))
    np.testing.assert_array_equal(changed.encode(transition_phase), [0, 0, 0, 1])
    for value in (None, 1):
        with pytest.raises(ObservationError):
            schema.encode(replace(transition_phase, current_target_green_phase=value))


def test_fixed_normalization_bounds_and_metadata(candidate, candidate_frames):
    schema = candidate.schema
    raw = replace(candidate_frames[1].observation, simulation_time_seconds=30, elapsed_phase_seconds=30)
    assert schema.encode(raw)[-1] == 0.5
    altered = replace(schema.features[0], normalization=NormalizationSpec("scale", scale=10))
    changed = replace(schema, features=(altered,), state_version="synthetic-scale-v2")
    assert changed.encode(raw)[0] == pytest.approx(1.1)
    assert changed.make_space().high[0] == 10
    metadata = candidate.to_metadata()
    assert json.loads(json.dumps(metadata, allow_nan=False)) == metadata
    assert metadata["state"]["observation_schema_version"] == "synthetic-state-v1"
    assert metadata["state"]["features"][0]["normalization"]["fitted"] is False
    metadata["state"]["features"][0]["normalization"]["scale"] = 999
    assert schema.features[0].normalization.scale == 20


@pytest.mark.parametrize("arguments", [
    dict(strategy="scale", scale=0), dict(strategy="scale", scale=-1),
    dict(strategy="scale", scale=float("nan")), dict(strategy="scale", scale=float("inf")),
    dict(strategy="identity", scale=1), dict(strategy="minmax", minimum=1, maximum=1),
    dict(strategy="minmax", minimum=0), dict(strategy="fit"),
])
def test_invalid_normalization_is_rejected(arguments):
    with pytest.raises(ConfigurationError):
        NormalizationSpec(**arguments)


def test_missing_invalid_state_values_units_and_versions(candidate, candidate_frames):
    schema = candidate.schema
    raw = candidate_frames[0].observation
    for changed in (replace(raw, schema_version="other"), replace(raw, queue_unit="meters"),
                    replace(raw, lanes=(replace(raw.lanes[0], waiting_seconds=None), *raw.lanes[1:]))):
        with pytest.raises(ObservationError):
            schema.encode(changed)
    values = schema.encode(raw)
    for invalid in (values.astype(np.float64), values[:-1], np.full(values.shape, np.nan, dtype=np.float32),
                    np.full(values.shape, np.inf, dtype=np.float32)):
        with pytest.raises(ObservationError):
            schema.validate_vector(invalid)
    with pytest.raises(ObservationError):
        replace(raw.lanes[0], waiting_seconds=float("nan"))
    with pytest.raises(ConfigurationError, match="unit"):
        replace(schema, features=(replace(schema.features[0], unit="seconds"),))
    with pytest.raises(ConfigurationError, match="cannot be scaled"):
        replace(schema.features[-2], normalization=NormalizationSpec("scale", scale=2))
    with pytest.raises(ConfigurationError, match="current target"):
        FeatureSpec("current_signal_phase", None, 0, 9, encoding="one_hot", categories=(0, 3, 6, 9))


@pytest.mark.parametrize("old,new", [
    ('state_version = "synthetic-state-v1"', ''),
    ('scale = 20', 'scale = 0'),
    ('categories = [0, 3, 6, 9]', 'categories = [0, 1, 6, 9]'),
    ('measurement_schema_version = "synthetic-measurements-v2"', 'measurement_schema_version = "incompatible"'),
    ('weight = 0.1', 'weight = -1'),
    ('field = "vehicle_count"', 'field = "missing_field"'),
    ('per_lane = true', 'per_lane = "yes"'),
])
def test_candidate_parser_rejects_inconsistent_config(tmp_path, config, old, new):
    path = tmp_path / "invalid.toml"
    path.write_text(SOURCE.read_text().replace(old, new))
    with pytest.raises(ConfigurationError):
        load_candidate_config(path, config)


def test_candidate_configuration_is_opt_in_and_does_not_set_production_defaults(candidate, config, tmp_path):
    assert candidate.schema.is_synthetic and candidate.reward.is_synthetic
    assert config.unresolved_integration.lane_ids is None
    assert config.unresolved_integration.observation_dimension is None
    assert config.unresolved_integration.reward_coefficients is None
    assert config.provisional_ai.action_mapping_confirmed is False
    path = tmp_path / "production.toml"
    path.write_text(SOURCE.read_text().replace('is_synthetic = true', 'is_synthetic = false'))
    with pytest.raises(ConfigurationError, match="Production lane ordering"):
        load_candidate_config(path, config)


def test_candidate_loader_expands_a_different_lane_count(config, candidate_frames, tmp_path):
    text = SOURCE.read_text()
    start = text.index('lane_ordering = [')
    end = text.index('\n', start)
    changed = text[:start] + 'lane_ordering = ["synthetic_0", "synthetic_1"]' + text[end:]
    path = tmp_path / "two_synthetic_lanes.toml"
    path.write_text(changed)
    candidate = load_candidate_config(path, config)
    assert candidate.schema.dimension == 2 * 3 + 4 + 1 == 11
    raw = candidate_frames[0].observation
    assert candidate.schema.encode(replace(raw, lanes=raw.lanes[:2])).shape == (11,)


@pytest.mark.parametrize("invalid_hot", [(0, 0, 0, 0), (1, 1, 0, 0), (0.5, 0.5, 0, 0)])
def test_vector_and_replay_validate_one_hot_semantics(candidate, candidate_frames, invalid_hot):
    from rl_engine.dqn import ReplayBuffer, ReplayTransition
    from rl_engine.errors import ReplayError
    # Move the one-hot group away from the candidate's usual offset.
    schema = replace(candidate.schema, features=(candidate.schema.features[0],
                     candidate.schema.features[-2], candidate.schema.features[-1]))
    valid = schema.encode(candidate_frames[0].observation)
    invalid = valid.copy()
    invalid[1:5] = invalid_hot
    with pytest.raises(ObservationError, match="one-hot"):
        schema.validate_vector(invalid)
    replay = ReplayBuffer(2, schema, candidate.reward.actions, seed=100)
    mask = np.ones(4, dtype=bool)
    with pytest.raises(ReplayError, match="one-hot"):
        replay.append(ReplayTransition(valid, 0, 0, invalid, False, False, mask, mask, "step"))
    assert len(replay) == 0

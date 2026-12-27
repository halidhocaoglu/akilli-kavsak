from dataclasses import fields, replace
from pathlib import Path

import pytest

import rl_engine
from rl_engine.config import load_config
from rl_engine.errors import ConfigurationError


SOURCE = Path(__file__).resolve().parents[2] / "configs" / "ai_p0.toml"


def test_import_and_reported_configuration(config):
    assert rl_engine.__version__ == "0.1.0"
    sim = config.reported_simulation
    assert (sim.traffic_light_id, sim.incoming_road_count, sim.incoming_lane_count) == ("merkez", 4, 8)
    assert (sim.total_duration_seconds, sim.warmup_duration_seconds, sim.measurement_duration_seconds) == (3900, 300, 3600)
    assert sim.permitted_target_green_phases == (0, 3, 6, 9)
    assert sim.scenarios == ("low", "medium", "high")
    assert config.planned_evaluation_runs == 27
    assert config.provisional_ai.action_mapping_confirmed is False
    assert config.provisional_ai.device == "cpu"
    assert all(getattr(config.unresolved_integration, f.name) is None for f in fields(config.unresolved_integration))


@pytest.mark.parametrize("old,new", [
    ("total_duration_seconds = 3900", "total_duration_seconds = 3901"),
    ("incoming_lane_count = 8", "incoming_lane_count = true"),
    ("action_mapping = [0, 3, 6, 9]", "action_mapping = [0, 1, 6, 9]"),
    ("action_mapping = [0, 3, 6, 9]", "action_mapping = [0, 0, 6, 9]"),
    ("action_mapping = [0, 3, 6, 9]", "action_mapping = [0, 3]"),
    ("training_seeds = []", "training_seeds = [1]"),
    ("validation_seeds = []", "validation_seeds = [3]"),
    ("reserved_evaluation_seeds = [1, 2, 3]", "reserved_evaluation_seeds = [4, 5, 6]"),
    ("device = \"cpu\"", "device = \"cuda\""),
])
def test_reject_invalid_toml_values(tmp_path, old, new):
    path = tmp_path / "invalid.toml"
    path.write_text(SOURCE.read_text().replace(old, new))
    with pytest.raises(ConfigurationError):
        load_config(path)


@pytest.mark.parametrize("content", ["invalid = [", "", "[reported_simulation]\n", SOURCE.read_text() + "\nunknown_field = 7\n"])
def test_missing_malformed_or_unknown_configuration(tmp_path, content):
    path = tmp_path / "invalid.toml"
    path.write_text(content)
    with pytest.raises(ConfigurationError):
        load_config(path)


def test_missing_configuration_file(tmp_path):
    with pytest.raises(ConfigurationError, match="Cannot load"):
        load_config(tmp_path / "missing.toml")


def test_seed_groups_are_disjoint(config):
    protocol = replace(config.experiment_protocol, training_seeds=(101, 102), validation_seeds=(201,))
    assert protocol.reserved_evaluation_seeds == (1, 2, 3)
    with pytest.raises(ConfigurationError, match="disjoint"):
        replace(protocol, validation_seeds=(102,))


def test_mapping_is_configurable_without_network(config):
    changed = replace(config, provisional_ai=replace(config.provisional_ai, action_mapping=(9, 6, 3, 0)))
    assert changed.provisional_ai.action_mapping == (9, 6, 3, 0)


def test_explicit_integration_proposals_are_validated(config):
    unresolved = config.unresolved_integration
    with pytest.raises(ConfigurationError, match="positive"):
        replace(unresolved, simulation_step_seconds=float("nan"))
    with pytest.raises(ConfigurationError, match="lane_ordering"):
        replace(unresolved, lane_ids=("synthetic_A",), lane_ordering=("synthetic_B",))
    with pytest.raises(ConfigurationError, match="lane count"):
        replace(config, unresolved_integration=replace(unresolved, lane_ids=("synthetic_A",)))

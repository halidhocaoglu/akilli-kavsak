from dataclasses import replace

import pytest

from rl_engine.errors import ConfigurationError
from rl_engine.training import load_training_config
from .conftest import CONFIG


@pytest.mark.parametrize("changes", [
    {"training_seeds": (1, 100)}, {"validation_seeds": (2,)}, {"validation_seeds": (3,)},
    {"validation_seeds": (100,)}, {"training_seeds": (100, 100)}, {"validation_seeds": ()},
    {"episodes": 0}, {"max_episode_steps": True}, {"max_environment_steps": -1},
    {"replay_warmup": 1}, {"replay_warmup": 33}, {"optimize_every_steps": 0},
    {"validation_every_episodes": 0}, {"checkpoint_every_episodes": 0}, {"log_every_steps": 0},
    {"model_selection_metric": "traffic_delay"}, {"model_selection_direction": "largest"},
    {"device": "cuda"}, {"experiment_id": "../escape"}, {"agent_seed": 200}, {"is_synthetic": "yes"},
])
def test_invalid_run_settings_rejected(setup, changes):
    with pytest.raises(ConfigurationError):
        replace(setup.training, **changes)


def test_schedule_and_protocol_composition(setup):
    assert setup.training.training_pairs == (("low", 100), ("low", 101))
    assert setup.training.validation_pairs == (("medium", 200),)
    assert setup.ai.experiment_protocol.reserved_evaluation_seeds == (1, 2, 3)
    changed = replace(setup.training, training_scenarios=("high", "low"))
    assert changed.training_pairs == (("high", 100), ("high", 101), ("low", 100), ("low", 101))


def test_unknown_scenario_or_mismatched_protocol_rejected(setup):
    with pytest.raises(ConfigurationError):
        replace(setup, training=replace(setup.training, training_scenarios=("unknown",)))
    with pytest.raises(ConfigurationError):
        replace(setup, training=replace(setup.training, validation_seeds=(201,)))


def test_config_paths_are_relative_to_file_not_working_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    loaded = load_training_config(CONFIG)
    assert loaded.training.output_directory == CONFIG.parent.parent / "results"
    assert loaded.candidate.schema.dimension == 29


def test_malformed_and_unknown_configuration_errors(tmp_path):
    path = tmp_path / "bad.toml"
    path.write_text("[training]\nepisodes = 1\n", encoding="utf-8")
    with pytest.raises(ConfigurationError, match="inputs"):
        load_training_config(path)
    path.write_text("this is not TOML", encoding="utf-8")
    with pytest.raises(ConfigurationError):
        load_training_config(path)

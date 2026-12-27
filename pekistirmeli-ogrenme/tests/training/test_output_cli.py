import json
from pathlib import Path

import pytest

from rl_engine.errors import TrainingError
from rl_engine.training.__main__ import main
from rl_engine.training.output import ExperimentWriter
from .conftest import CONFIG


def test_output_isolation_and_configuration_logging(make_trainer):
    trainer = make_trainer()
    result = trainer.run(episode_budget=2)
    directory = Path(result["run_directory"])
    run = json.loads((directory / "run.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    assert run["configuration"]["training_seeds"] == [100, 101]
    assert run["configuration"]["validation_seeds"] == [200]
    assert run["started_at"] and run["is_synthetic"]
    assert summary["checkpoint"] == result["checkpoint"]
    sentinel = directory / "unrelated.txt"
    sentinel.write_text("preserve")
    with pytest.raises(TrainingError, match="exclusive"):
        make_trainer().run()
    assert sentinel.read_text() == "preserve"


def test_git_tracked_output_location_refused():
    with pytest.raises(TrainingError, match="ignored"):
        ExperimentWriter(CONFIG.parent.parent / "unignored-training-output", {})


def test_cli_bounded_training_resume_and_output_override(tmp_path, capsys):
    root = tmp_path / "first"
    assert main(["--config", str(CONFIG), "--output-dir", str(root), "--device", "cpu", "--episode-budget", "2"]) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["optimizer_steps"] == 3
    assert main(["--config", str(CONFIG), "--output-dir", str(tmp_path / "resume"), "--resume", first["checkpoint"]]) == 0
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["completed_episodes"] == 4 and resumed["optimizer_steps"] == 7
    assert resumed["validation_runs"] == 2


def test_cli_clear_configuration_resume_and_argument_errors(tmp_path, capsys):
    assert main(["--config", str(tmp_path / "missing.toml")]) == 2
    assert "AI-P4 error:" in capsys.readouterr().err
    assert main(["--config", str(CONFIG), "--output-dir", str(tmp_path), "--resume", str(tmp_path / "missing.aktrain")]) == 2
    assert "safely load" in capsys.readouterr().err
    assert main(["--config", str(CONFIG), "--output-dir", str(tmp_path), "--episode-budget", "0"]) == 2
    assert "positive" in capsys.readouterr().err
    with pytest.raises(SystemExit) as error:
        main(["--config", str(CONFIG), "--device", "cuda"])
    assert error.value.code == 2

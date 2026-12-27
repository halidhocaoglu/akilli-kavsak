import subprocess
import sys


def test_installed_package_import_without_source_path(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", "-c", "from rl_engine.adapters import MockSimulationAdapter; from rl_engine.config import load_config; import rl_engine; print(rl_engine.__version__)"],
        cwd=tmp_path, capture_output=True, text=True, timeout=10, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "0.1.0"

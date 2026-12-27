import pytest

from rl_engine import runtime
from rl_engine.errors import DependencyError


def test_simulation_dependencies_missing_or_incompatible(monkeypatch):
    def missing(name):
        raise runtime.metadata.PackageNotFoundError(name)
    monkeypatch.setattr(runtime.metadata, "version", missing)
    with pytest.raises(DependencyError, match="Missing simulation dependency"):
        runtime.require_simulation_dependencies()
    monkeypatch.setattr(runtime.metadata, "version", lambda name: "1.28.0")
    with pytest.raises(DependencyError, match="team clarification"):
        runtime.require_simulation_dependencies()


def test_unsupported_python_is_explicit(monkeypatch):
    monkeypatch.setattr(runtime.sys, "version_info", (3, 10, 0))
    with pytest.raises(DependencyError, match="Python >=3.11"):
        runtime.require_supported_python()

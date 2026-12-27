"""Read-only dependency checks; no simulator starts or GPU requirements."""

from importlib import metadata
import platform
import sys

from .errors import DependencyError


def require_supported_python() -> None:
    if sys.version_info < (3, 11):
        raise DependencyError("AI-P0 TOML tooling requires Python >=3.11; shared team version is not finalized")


def require_simulation_dependencies(expected_version: str = "1.29.0") -> dict[str, str]:
    versions = {}
    for name in ("eclipse-sumo", "traci", "sumolib"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError as exc:
            raise DependencyError(f"Missing simulation dependency: {name}; do not silently substitute MOCK") from exc
        if versions[name] != expected_version:
            raise DependencyError(f"{name}={versions[name]}, reported version={expected_version}; team clarification required")
    return versions


def inspect_runtime() -> dict:
    require_supported_python()
    packages = {}
    for name in ("pip", "setuptools", "eclipse-sumo", "sumo-data", "traci", "sumolib", "pytest", "torch", "numpy", "pandas", "matplotlib", "gymnasium", "tensorboard"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    torch_checks = {"cpu": None, "mps_built": None, "mps_available": None}
    if packages["torch"] is not None:
        import torch
        torch_checks = {"cpu": (torch.ones(1, device="cpu") + 1).item() == 2,
                        "mps_built": torch.backends.mps.is_built(),
                        "mps_available": torch.backends.mps.is_available()}
    return {"python": platform.python_version(), "executable": sys.executable, "prefix": sys.prefix,
            "base_prefix": sys.base_prefix, "architecture": platform.machine(),
            "default_device": "cpu", "packages": packages, "torch_checks": torch_checks}

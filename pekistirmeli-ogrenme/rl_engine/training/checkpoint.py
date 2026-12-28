"""Versioned local artifacts: integrity envelope and restricted tensor loading.

Checksums detect damage, not authenticity. Only use artifacts from trusted local
runs. No unrestricted pickle fallback is provided, including for legacy files.
"""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.metadata
import io
import json
import math
import os
from pathlib import Path
import platform
import random
import re
import subprocess
import tempfile
import zipfile
from datetime import datetime

import numpy as np
import torch

from ..dqn.agent import DQNAgent
from ..dqn.network import QNetwork
from ..environment import EpisodeContext
from ..errors import CheckpointError

MAGIC = b"AKAI-P4\n"
VERSION = 1
MAX_BYTES = 512 * 1024 * 1024


def software_versions() -> dict:
    return {"python": platform.python_version(), **{name: importlib.metadata.version(name)
            for name in ("torch", "numpy", "gymnasium", "eclipse-sumo", "traci", "sumolib")}}


def validate_provenance(payload: dict) -> None:
    try:
        moment = datetime.fromisoformat(payload["created_at"])
        git = payload["git"]
        if moment.tzinfo is None or set(git) != {"commit", "dirty"}:
            raise ValueError("Timestamp/Git fields")
        if git["commit"] is not None and (not isinstance(git["commit"], str) or re.fullmatch(r"[0-9a-f]{40,64}", git["commit"]) is None):
            raise ValueError("Git commit identifier")
        if git["dirty"] is not None and type(git["dirty"]) is not bool:
            raise ValueError("Git worktree flag")
    except Exception as exc:
        raise CheckpointError(f"Invalid artifact provenance: {exc}") from exc


def validate_validation(validation: dict, config) -> None:
    try:
        if set(validation) != {"mean_reward", "mean_length", "episodes", "is_synthetic", "training_episode"} or type(validation["is_synthetic"]) is not bool or validation["is_synthetic"] != config.is_synthetic:
            raise ValueError("Validation fields/label")
        episode = validation["training_episode"]
        if type(episode) is not int or not 1 <= episode <= config.episodes or episode % config.validation_every_episodes:
            raise ValueError("Validation episode boundary")
        summaries = validation["episodes"]
        if not isinstance(summaries, list) or [(item["scenario"], item["seed"]) for item in summaries] != list(config.validation_pairs):
            raise ValueError("Validation scenario/seed schedule")
        for item in summaries:
            if set(item) != {"scenario", "seed", "reward", "length", "terminated", "truncated"} or type(item["length"]) is not int or not 1 <= item["length"] <= config.max_episode_steps or type(item["seed"]) is not int:
                raise ValueError("Validation summary fields")
            if any(type(item[key]) is not bool for key in ("terminated", "truncated")) or not (item["terminated"] or item["truncated"]):
                raise ValueError("Validation end flags")
            if type(item["reward"]) not in (int, float) or not math.isfinite(item["reward"]):
                raise ValueError("Validation reward")
        for metric, field in (("mean_reward", "reward"), ("mean_length", "length")):
            value = validation[metric]
            if type(value) not in (int, float) or not math.isfinite(value) or not math.isclose(value, sum(item[field] for item in summaries) / len(summaries), rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Validation aggregate")
    except Exception as exc:
        raise CheckpointError(f"Invalid validation metadata: {exc}") from exc


def git_metadata(directory: Path) -> dict:
    def git(*args):
        return subprocess.run(["git", "-C", str(directory), *args], capture_output=True,
                              text=True, timeout=5, check=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


def _pack(value):
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biuf" or value.nbytes > MAX_BYTES or not np.isfinite(value).all():
            raise CheckpointError("Unsupported/non-finite NumPy checkpoint array")
        array = np.ascontiguousarray(value)
        return {"__ndarray__": True, "dtype": array.dtype.str, "shape": list(array.shape),
                "bytes": torch.from_numpy(array.view(np.uint8).reshape(-1).copy())}
    if isinstance(value, np.generic):
        return _pack(value.item())
    if isinstance(value, torch.Tensor):
        if value.layout != torch.strided or value.numel() * value.element_size() > MAX_BYTES or not bool(torch.isfinite(value).all()):
            raise CheckpointError("Unsupported/non-finite checkpoint tensor")
        return value.detach().cpu().contiguous().clone()
    if isinstance(value, str):
        return str(value)  # Strip TorchVersion and other str subclasses.
    if value is None or type(value) in (bool, int):
        return value
    if type(value) is float and math.isfinite(value):
        return value
    if isinstance(value, dict):
        if any(type(key) not in (str, int) for key in value):
            raise CheckpointError("Checkpoint dictionary keys must be strings or integers")
        return {key: _pack(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_pack(item) for item in value)
    raise CheckpointError(f"Unsupported checkpoint value type: {type(value).__name__}")


def _unpack(value):
    if isinstance(value, dict):
        if "__ndarray__" in value:
            if set(value) != {"__ndarray__", "dtype", "shape", "bytes"} or value["__ndarray__"] is not True:
                raise CheckpointError("Invalid NumPy encoding")
            dtype, shape, raw = np.dtype(value["dtype"]), value["shape"], value["bytes"]
            if dtype.kind not in "biuf" or not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
                raise CheckpointError("Invalid array dtype/shape")
            size = math.prod(shape) * dtype.itemsize
            if size > MAX_BYTES or not isinstance(raw, torch.Tensor) or raw.dtype != torch.uint8 or raw.ndim != 1 or raw.numel() != size:
                raise CheckpointError("Invalid array storage")
            array = np.frombuffer(raw.numpy().tobytes(), dtype=dtype).reshape(shape).copy()
            if not np.isfinite(array).all():
                raise CheckpointError("Non-finite checkpoint array")
            return array
        return {key: _unpack(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_unpack(item) for item in value)
    # Also reject classes or non-finite values in a deliberately forged envelope.
    return _pack(value)


def save_artifact(path: Path, kind: str, payload: dict) -> None:
    if kind not in ("training", "inference"):
        raise CheckpointError("Unsupported artifact kind")
    stream = io.BytesIO()
    torch.save(_pack(payload), stream)
    data = stream.getvalue()
    if len(data) > MAX_BYTES:
        raise CheckpointError("Checkpoint exceeds local artifact size limit")
    header = json.dumps({"version": VERSION, "kind": kind, "size": len(data),
                         "sha256": hashlib.sha256(data).hexdigest()}, sort_keys=True).encode() + b"\n"
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".artifact-", delete=False) as file:
            temporary = Path(file.name)
            file.write(MAGIC + header + data)
            file.flush()
            os.fsync(file.fileno())
        # Atomic publication without replacing an existing experiment artifact.
        os.link(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except OSError as exc:
        raise CheckpointError(f"Cannot publish artifact {path}: {exc}") from exc
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def load_artifact(path: Path, kind: str) -> dict:
    try:
        with Path(path).open("rb") as file:
            if os.fstat(file.fileno()).st_size > MAX_BYTES + 65536 or file.read(len(MAGIC)) != MAGIC:
                raise CheckpointError("Unsupported artifact format or size")
            line = file.readline(65536)
            if not line.endswith(b"\n"):
                raise CheckpointError("Invalid checkpoint header")
            header = json.loads(line)
            if set(header) != {"version", "kind", "size", "sha256"} or header["version"] != VERSION or header["kind"] != kind:
                raise CheckpointError("Artifact kind/version mismatch")
            if type(header["size"]) is not int or not 0 < header["size"] <= MAX_BYTES:
                raise CheckpointError("Invalid checkpoint payload size")
            data = file.read(MAX_BYTES + 1)
        if len(data) != header["size"] or hashlib.sha256(data).hexdigest() != header["sha256"]:
            raise CheckpointError("Checkpoint integrity validation failed")
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = archive.infolist()
            if len(entries) > 10000 or sum(entry.file_size for entry in entries) > MAX_BYTES:
                raise CheckpointError("Checkpoint archive resource limit exceeded")
        # Never allow unrestricted pickle, add_safe_globals, or automatic fallback.
        values = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
        values = _unpack(values)
        if not isinstance(values, dict):
            raise CheckpointError("Checkpoint payload must be a dictionary")
        return values
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"Cannot safely load artifact {path}: {exc}") from exc


def capture_rng() -> dict:
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state().clone(),
            "mps": torch.mps.get_rng_state().cpu().clone() if torch.backends.mps.is_available() else None}


def validate_rng(state: dict, *, device: str) -> None:
    try:
        if set(state) != {"python", "numpy", "torch", "mps"}:
            raise ValueError("RNG keys")
        random.Random().setstate(state["python"])
        np.random.RandomState().set_state(state["numpy"])
        torch.Generator(device="cpu").set_state(state["torch"])
        mps = state["mps"]
        if mps is not None:
            if not isinstance(mps, torch.Tensor) or mps.dtype != torch.uint8 or mps.ndim != 1:
                raise ValueError("MPS RNG tensor")
            if torch.backends.mps.is_available() and mps.shape != torch.mps.get_rng_state().shape:
                raise ValueError("MPS RNG size")
        elif device == "mps":
            # CPU -> MPS mapping is supported, but has no same-device RNG claim.
            pass
    except Exception as exc:
        raise CheckpointError(f"Invalid global RNG state: {exc}") from exc


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["mps"] is not None and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])


@contextmanager
def isolated_rng():
    state = capture_rng()
    try:
        yield
    finally:
        restore_rng(state)


def validate_weights(module: QNetwork, weights: dict) -> None:
    expected = module.state_dict()
    if not isinstance(weights, dict) or set(weights) != set(expected):
        raise CheckpointError("Network weight names mismatch")
    for key, tensor in weights.items():
        if not isinstance(tensor, torch.Tensor) or tensor.shape != expected[key].shape or tensor.dtype != expected[key].dtype or not bool(torch.isfinite(tensor).all()):
            raise CheckpointError(f"Invalid network weight: {key}")


def restore_agent(state: dict, setup) -> DQNAgent:
    """Validate in a fresh agent; never partially mutate the caller's live agent."""
    try:
        run = setup.training
        agent = DQNAgent(setup.candidate.schema, setup.candidate.reward.actions, run.dqn,
                         protocol=setup.ai.experiment_protocol, context=EpisodeContext.TRAINING, seed=run.agent_seed)
        expected = agent.state_dict(compact_replay=True)
        if set(state) != set(expected):
            raise CheckpointError("Agent state keys mismatch")
        for key in ("algorithm", "schema", "actions", "context", "seed", "python_version", "pytorch_version"):
            if state[key] != expected[key]:
                raise CheckpointError(f"Incompatible agent {key}")
        old_config, new_config = dict(state["config"]), dict(expected["config"])
        old_config.pop("device"); new_config.pop("device")
        if old_config != new_config or state["optimization_failed"] is not False:
            raise CheckpointError("Incompatible DQN configuration or failed optimizer")
        for key in ("decision_steps", "optimizer_steps"):
            if type(state[key]) is not int or state[key] < 0:
                raise CheckpointError("Invalid agent counter")
        validate_weights(agent.online, state["online"])
        validate_weights(agent.target, state["target"])
        optimizer = state["optimizer"]
        fresh = agent.optimizer.state_dict()
        if set(optimizer) != set(fresh) or optimizer["param_groups"] != fresh["param_groups"]:
            raise CheckpointError("Incompatible Adam parameter groups")
        parameters = list(agent.online.parameters())
        identifiers = fresh["param_groups"][0]["params"]
        required = set(identifiers) if state["optimizer_steps"] else set()
        if set(optimizer["state"]) != required:
            raise CheckpointError("Incomplete Adam state")
        for identifier, parameter in zip(identifiers, parameters):
            if identifier not in required:
                continue
            values = optimizer["state"][identifier]
            if set(values) != {"step", "exp_avg", "exp_avg_sq"}:
                raise CheckpointError("Unsupported Adam state fields")
            for key in ("exp_avg", "exp_avg_sq"):
                value = values[key]
                if not isinstance(value, torch.Tensor) or value.shape != parameter.shape or value.dtype != parameter.dtype or not bool(torch.isfinite(value).all()):
                    raise CheckpointError("Invalid Adam moment")
            step = values["step"]
            if bool((values["exp_avg_sq"] < 0).any()) or not isinstance(step, torch.Tensor) or step.ndim != 0 or step.dtype not in (torch.float32, torch.float64) or not bool(torch.isfinite(step)) or step.item() != state["optimizer_steps"]:
                raise CheckpointError("Invalid Adam step/second moment")
        rng = np.random.default_rng()
        rng.bit_generator.state = deepcopy(state["exploration_rng_state"])
        agent.replay.load_checkpoint_state(state["replay"])
        if agent.replay.insertions != state["decision_steps"]:
            raise CheckpointError("Replay/decision counter mismatch")
        agent.online.load_state_dict(state["online"])
        agent.target.load_state_dict(state["target"])
        agent.optimizer.load_state_dict(optimizer)
        agent._rng = rng
        agent.decision_steps, agent.optimizer_steps = state["decision_steps"], state["optimizer_steps"]
        return agent
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"Invalid resumable agent: {exc}") from exc


def load_inference(path: Path, setup) -> tuple[QNetwork, dict]:
    payload = load_artifact(path, "inference")
    try:
        if set(payload) != {"versions", "candidate", "dqn", "weights", "validation", "selection", "git", "created_at"} or payload["versions"] != software_versions() or payload["candidate"] != setup.candidate.to_metadata():
            raise CheckpointError("Incompatible inference metadata")
        validate_provenance(payload)
        validate_validation(payload["validation"], setup.training)
        selection = payload["selection"]
        if selection != {"metric": setup.training.model_selection_metric, "direction": setup.training.model_selection_direction,
                         "value": payload["validation"][setup.training.model_selection_metric]}:
            raise CheckpointError("Incompatible model-selection metadata")
        old, new = dict(payload["dqn"]), setup.training.dqn.to_metadata()
        old.pop("device"); new.pop("device")
        if old != new:
            raise CheckpointError("Incompatible inference architecture/configuration")
        model = QNetwork(setup.candidate.schema.dimension, setup.candidate.reward.actions.count,
                         setup.training.dqn.hidden_layers, seed=0)
        validate_weights(model, payload["weights"])
        model.load_state_dict(payload["weights"])
        model.to(setup.training.device).eval().requires_grad_(False)
        return model, payload["validation"]
    except CheckpointError:
        raise
    except Exception as exc:
        raise CheckpointError(f"Invalid inference artifact: {exc}") from exc

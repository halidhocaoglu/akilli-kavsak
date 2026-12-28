"""Versioned local artifacts: integrity envelope and restricted tensor loading.

Checksums detect damage, not authenticity. Only use artifacts from trusted local
runs. No unrestricted pickle fallback is provided, including for legacy files.
"""

from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
import platform
import random
import subprocess

import numpy as np
import torch

from ..artifacts import (MAGIC, VERSION, MAX_BYTES, load_artifact, save_artifact,
                         software_versions, validate_provenance, validate_validation,
                         validate_weights, load_inference_model)
from ..dqn.agent import DQNAgent
from ..dqn.network import QNetwork
from ..environment import EpisodeContext
from ..errors import CheckpointError


def git_metadata(directory: Path) -> dict:
    def git(*args):
        return subprocess.run(["git", "-C", str(directory), *args], capture_output=True,
                              text=True, timeout=5, check=True).stdout.strip()
    try:
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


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
    """Compatibility wrapper for existing training callers; no duplicate parsing."""
    model, payload, _ = load_inference_model(
        path, candidate=setup.candidate, dqn=setup.training.dqn,
        validation_contract=setup.training, device=setup.training.device)
    return model, payload["validation"]

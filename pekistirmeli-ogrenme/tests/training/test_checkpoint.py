from copy import deepcopy
from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from rl_engine.errors import CheckpointError
from rl_engine.training import Trainer
from rl_engine.training.checkpoint import (MAGIC, VERSION, capture_rng, load_artifact, load_inference,
                                            restore_agent, save_artifact)
from rl_engine.training.synthetic import synthetic_factory
from .conftest import assert_tree


def test_checkpoint_round_trip_replay_optimizer_epsilon_rng(make_trainer):
    trainer = make_trainer()
    result = trainer.run(episode_budget=2)
    data = load_artifact(Path(result["checkpoint"]), "training")
    restored = restore_agent(data["agent"], trainer.setup)
    assert restored.epsilon == trainer.agent.epsilon
    assert_tree(restored.state_dict(compact_replay=True), trainer.agent.state_dict(compact_replay=True))
    assert_tree(restored.replay.sample(2).__dict__, trainer.agent.replay.sample(2).__dict__)
    assert restored._rng.random() == trainer.agent._rng.random()
    assert data["git"]["commit"] and data["versions"]["torch"] == "2.16.0"
    assert data["compatibility"]["candidate"]["state"]["features"]
    assert not data["progress"]["episode_active"]


def test_deterministic_cpu_resume_matches_uninterrupted(make_trainer, tmp_path):
    full = make_trainer(output_directory=tmp_path / "full")
    full_result = full.run()
    partial = make_trainer(output_directory=tmp_path / "partial")
    first = partial.run(episode_budget=2)
    resumed = make_trainer(output_directory=tmp_path / "resumed", resume_checkpoint=Path(first["checkpoint"]))
    resumed_result = resumed.run()
    # The identical software/device/script produces exact float32 CPU states;
    # public guarantee is limited to this bounded fixture, not arbitrary SUMO.
    assert_tree(full.agent.state_dict(compact_replay=True), resumed.agent.state_dict(compact_replay=True))
    assert_tree(full.progress, resumed.progress)
    a, b = load_artifact(Path(full_result["checkpoint"]), "training"), load_artifact(Path(resumed_result["checkpoint"]), "training")
    assert_tree(a["rng"], b["rng"])
    assert_tree(a["best"], b["best"])
    model, validation = load_inference(Path(resumed_result["best_artifact"]), resumed.setup)
    assert not model.training and not any(p.requires_grad for p in model.parameters())
    assert validation["episodes"][0]["seed"] == 200


@pytest.mark.parametrize("mutation", ["bytes", "truncated", "kind", "version"])
def test_corrupt_artifact_rejected(make_trainer, tmp_path, mutation):
    result = make_trainer().run(episode_budget=1)
    raw = bytearray(Path(result["checkpoint"]).read_bytes())
    if mutation == "bytes":
        raw[-1] ^= 1
    elif mutation == "truncated":
        raw = raw[:-10]
    else:
        start, payload = bytes(raw).split(b"\n", 2)[1:]
        header = json.loads(start)
        header[mutation] = "inference" if mutation == "kind" else 99
        raw = MAGIC + json.dumps(header).encode() + b"\n" + payload
    path = tmp_path / "damaged.aktrain"
    path.write_bytes(raw)
    with pytest.raises(CheckpointError):
        load_artifact(path, "training")


@pytest.mark.parametrize("mutation", ["schema", "config", "versions", "progress", "optimizer", "replay", "rng", "weights", "best"])
def test_incompatible_or_invalid_state_rejected_before_live_mutation(make_trainer, tmp_path, mutation):
    original = make_trainer().run(episode_budget=2)
    data = load_artifact(Path(original["checkpoint"]), "training")
    if mutation == "schema":
        data["compatibility"]["candidate"]["state"]["state_version"] = "different"
    elif mutation == "config":
        data["compatibility"]["training"]["optimize_every_steps"] += 1
    elif mutation == "versions":
        data["versions"]["numpy"] = "unknown"
    elif mutation == "progress":
        data["progress"]["episode_active"] = True
    elif mutation == "optimizer":
        next(iter(data["agent"]["optimizer"]["state"].values()))["step"] += 1
    elif mutation == "replay":
        data["agent"]["replay"]["insertions"] += 1
    elif mutation == "rng":
        data["rng"]["numpy"] = ("invalid",)
    elif mutation == "weights":
        key = next(iter(data["agent"]["online"]))
        data["agent"]["online"][key] = torch.zeros(1)
    else:
        data["best"]["validation"]["episodes"][0]["seed"] = 1
    path = tmp_path / "invalid.aktrain"
    save_artifact(path, "training", data)
    trainer = make_trainer(output_directory=tmp_path / "target", resume_checkpoint=path)
    before, rng = trainer.agent.state_dict(compact_replay=True), capture_rng()
    with pytest.raises(CheckpointError):
        trainer.run()
    assert_tree(trainer.agent.state_dict(compact_replay=True), before)
    assert_tree(capture_rng(), rng)
    assert not (tmp_path / "target").exists()


def test_inference_and_training_formats_not_interchangeable(make_trainer):
    trainer = make_trainer()
    result = trainer.run()
    with pytest.raises(CheckpointError, match="kind"):
        load_artifact(Path(result["best_artifact"]), "training")
    with pytest.raises(CheckpointError, match="kind"):
        load_inference(Path(result["checkpoint"]), trainer.setup)
    artifact = load_artifact(Path(result["best_artifact"]), "inference")
    assert "optimizer" not in artifact and "replay" not in artifact


def test_atomic_artifact_publication_never_overwrites(tmp_path):
    path = tmp_path / "once.aktrain"
    save_artifact(path, "training", {"message": "original"})
    before = path.read_bytes()
    with pytest.raises(CheckpointError, match="publish"):
        save_artifact(path, "training", {"message": "replacement"})
    assert path.read_bytes() == before
    assert not list(tmp_path.glob(".artifact-*"))


class UnsupportedPayload:
    pass


def test_restricted_loading_no_legacy_or_pickle_fallback(tmp_path, monkeypatch):
    path = tmp_path / "legacy.pt"
    torch.save({"custom": UnsupportedPayload()}, path)
    with pytest.raises(CheckpointError, match="Unsupported"):
        load_artifact(path, "training")
    stream = io.BytesIO(path.read_bytes())
    data = stream.getvalue()
    header = {"version": VERSION, "kind": "training", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    path.write_bytes(MAGIC + json.dumps(header).encode() + b"\n" + data)
    calls, original = [], torch.load
    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, "load", spy)
    with pytest.raises(CheckpointError, match="safely"):
        load_artifact(path, "training")
    assert len(calls) == 1 and calls[0]["weights_only"] is True and calls[0]["map_location"] == "cpu"


def test_replay_ring_wrap_and_sampling_resume(make_trainer):
    trainer = make_trainer()
    trainer.run()
    replay = trainer.agent.replay
    for _ in range(40):
        replay.append(replay.transition(0))
    state = trainer.agent.state_dict(compact_replay=True)
    state["decision_steps"] = replay.insertions
    restored = restore_agent(state, trainer.setup)
    assert len(restored.replay) == 32 and restored.replay.insertions == 48
    for _ in range(3):
        assert_tree(replay.sample(3).__dict__, restored.replay.sample(3).__dict__)
    replay.append(replay.transition(0)); restored.replay.append(restored.replay.transition(0))
    assert_tree(replay.checkpoint_state(), restored.replay.checkpoint_state())


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable on this host")
def test_explicit_cpu_to_mps_mapping(make_trainer, tmp_path):
    partial = make_trainer(output_directory=tmp_path / "cpu")
    result = partial.run(episode_budget=2)
    mapped = make_trainer(output_directory=tmp_path / "mps", resume_checkpoint=Path(result["checkpoint"]),
                          device="mps", dqn=replace(partial.config.dqn, device="mps"))
    outcome = mapped.run()
    assert outcome["optimizer_steps"] == 7
    assert next(mapped.agent.online.parameters()).device.type == "mps"

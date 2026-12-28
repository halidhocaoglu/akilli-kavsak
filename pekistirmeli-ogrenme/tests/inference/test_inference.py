from copy import deepcopy
from dataclasses import FrozenInstanceError, replace
import hashlib
from pathlib import Path
import platform
import subprocess
import sys

import numpy as np
import pytest
import torch

from rl_engine.actions import ActionCodec
from rl_engine.candidate_config import ResearchCandidate
from rl_engine.dqn.network import QNetwork
from rl_engine.dqn.replay import ReplayBuffer
from rl_engine.environment.schema import FeatureSpec, NormalizationSpec, ObservationSchema
from rl_engine.errors import (ActionError, CheckpointError, ConfigurationError,
                              DependencyError, InferenceError, ModelLoadError,
                              ModelNotLoadedError, ObservationError)
from rl_engine.inference import EncodedObservation, InferenceService
from rl_engine.training.checkpoint import capture_rng, load_inference
from .conftest import assert_tree


def test_import_does_not_import_training_or_simulator():
    script = "import sys; import rl_engine.inference; assert not any(n.startswith(('rl_engine.training', 'traci', 'simulasyon', 'fastapi')) for n in sys.modules)"
    result = subprocess.run([sys.executable, "-c", script], cwd=Path(__file__).resolve().parents[2],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_existing_pipeline_artifact_loads_with_same_predictions(service, synthetic_run, observation, mask):
    setup, _, result, _ = synthetic_run
    metadata = service.load_model(result["best_artifact"])
    reference, validation = load_inference(Path(result["best_artifact"]), setup)
    expected = reference(torch.from_numpy(observation.values)).detach().numpy()
    prediction = service.predict(observation, mask, include_q_values=True)
    np.testing.assert_array_equal(prediction.q_values, expected)
    assert prediction.selected_action_index == int(expected.argmax())
    assert prediction.requested_target_green_phase == setup.candidate.reward.actions.mapping[prediction.selected_action_index]
    assert metadata.validation == validation
    assert metadata.is_synthetic and metadata.status == "synthetic_validation_selected"
    assert metadata.training_configuration is None
    assert metadata.software_versions["python"] == platform.python_version()
    assert metadata.training_provenance["git"]["commit"]
    assert not hasattr(prediction, "applied_phase")
    assert service.predict(observation, mask).q_values is None


def test_metadata_identity_is_verified_payload_digest(loaded, synthetic_run):
    raw = Path(synthetic_run[2]["best_artifact"]).read_bytes().split(b"\n", 2)[2]
    digest = hashlib.sha256(raw).hexdigest()
    metadata = loaded.get_model_metadata()
    assert metadata.model_id == f"sha256:{digest}" and metadata.model_version == digest
    assert metadata.artifact_integrity["payload_size_bytes"] == len(raw)
    assert metadata.artifact_integrity["authenticated"] is False
    assert metadata.input_dimension == len(metadata.feature_ordering)
    assert metadata.normalization == tuple(f["normalization"] for f in metadata.observation_schema["features"])


def test_unloaded_lifecycle_and_failed_initial_load(service, observation, mask, tmp_path):
    for operation in (lambda: service.predict(observation, mask), service.get_model_metadata):
        with pytest.raises(ModelNotLoadedError):
            operation()
    with pytest.raises(ModelLoadError):
        service.load_model(tmp_path / "absent.akmodel")
    with pytest.raises(ModelNotLoadedError):
        service.predict(observation, mask)


@pytest.mark.parametrize("damage", ["missing", "garbage", "truncated", "checksum", "version", "boolean_version", "training"])
def test_bad_envelopes_rejected(service, synthetic_run, write_payload, tmp_path, damage):
    if damage == "missing":
        path = tmp_path / "missing"
    elif damage in ("version", "boolean_version", "training"):
        path = write_payload(version=99 if damage == "version" else True if damage == "boolean_version" else 1,
                             kind="training" if damage == "training" else "inference")
    else:
        data = Path(synthetic_run[2]["best_artifact"]).read_bytes()
        if damage == "garbage":
            data = b"not an artifact"
        elif damage == "truncated":
            data = data[:-20]
        else:
            data = data[:-1] + bytes([data[-1] ^ 1])
        path = tmp_path / "bad.akmodel"
        path.write_bytes(data)
    with pytest.raises(ModelLoadError) as error:
        service.load_model(path)
    assert isinstance(error.value.__cause__, CheckpointError)
    with pytest.raises(ModelNotLoadedError):
        service.get_model_metadata()


@pytest.mark.parametrize("field", ["python", "torch", "numpy", "gymnasium", "traci", "sumolib", "eclipse-sumo",
                                  "schema", "dimension", "normalization", "feature_order", "mapping", "architecture",
                                  "device", "provenance", "validation", "selection", "missing", "extra"])
def test_incompatible_metadata_rejected(service, synthetic_run, write_payload, field):
    payload = deepcopy(synthetic_run[3])
    if field in payload["versions"]:
        payload["versions"][field] = ("3.11.18" if platform.python_version() == "3.12.16" else "3.12.16") if field == "python" else "0.0.0"
    elif field == "schema":
        payload["candidate"]["state"]["observation_schema_version"] = "other"
    elif field == "dimension":
        payload["candidate"]["state"]["dimension"] += 1
    elif field == "normalization":
        payload["candidate"]["state"]["features"][0]["normalization"]["scale"] = 999
    elif field == "feature_order":
        payload["candidate"]["state"]["feature_names"].reverse()
    elif field == "mapping":
        payload["candidate"]["actions"]["mapping"].reverse()
    elif field == "architecture":
        payload["dqn"]["hidden_layers"] = [7]
    elif field == "device":
        payload["dqn"]["device"] = "cuda"
    elif field == "provenance":
        payload["git"]["commit"] = "unknown"
    elif field == "validation":
        payload["validation"]["episodes"][0]["seed"] = 1
    elif field == "selection":
        payload["selection"]["value"] += 1
    elif field == "missing":
        del payload["created_at"]
    else:
        payload["optimizer"] = {}
    with pytest.raises(ModelLoadError):
        service.load_model(write_payload(payload))


@pytest.mark.parametrize("damage", ["shape", "dtype", "nan", "inf", "missing", "extra"])
def test_invalid_network_weights_rejected(service, synthetic_run, write_payload, damage):
    payload = deepcopy(synthetic_run[3])
    name = next(iter(payload["weights"]))
    weight = payload["weights"][name]
    if damage == "shape":
        payload["weights"][name] = torch.zeros(1)
    elif damage == "dtype":
        payload["weights"][name] = weight.double()
    elif damage in ("nan", "inf"):
        weight.flatten()[0] = float(damage)
    elif damage == "missing":
        del payload["weights"][name]
    else:
        payload["weights"]["extra"] = torch.zeros(1)
    with pytest.raises(ModelLoadError):
        service.load_model(write_payload(payload))


class UnsafeClass:
    pass


def test_restricted_deserialization_has_no_fallback(service, synthetic_run, write_payload, monkeypatch):
    original, calls = torch.load, []
    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)
    monkeypatch.setattr(torch, "load", spy)
    service.load_model(synthetic_run[2]["best_artifact"])
    payload = deepcopy(synthetic_run[3])
    payload["unsafe"] = UnsafeClass()
    with pytest.raises(ModelLoadError):
        service.load_model(write_payload(payload))
    assert len(calls) == 2
    assert all(call["weights_only"] is True and call["map_location"] == "cpu" for call in calls)


@pytest.mark.parametrize("damage", ["raw", "list", "shape", "batch", "dtype", "integer", "object", "nan", "inf", "bounds", "one_hot", "version", "version_type"])
def test_observation_validation(loaded, observation, mask, damage):
    value = deepcopy(observation)
    vector = value.values
    if damage == "raw":
        value = vector
    elif damage == "list":
        value = replace(value, values=vector.tolist())
    elif damage == "shape":
        value = replace(value, values=vector[:-1])
    elif damage == "batch":
        value = replace(value, values=vector[None, :])
    elif damage in ("dtype", "integer", "object"):
        value = replace(value, values=vector.astype({"dtype": "float64", "integer": "int64", "object": "object"}[damage]))
    elif damage in ("nan", "inf", "bounds"):
        vector[0] = {"nan": np.nan, "inf": np.inf, "bounds": 1e6}[damage]
    elif damage == "one_hot":
        vector[-5:-1] = 0
    else:
        value = replace(value, schema_version="other" if damage == "version" else np.array([1, 2]))
    with pytest.raises(ObservationError):
        loaded.predict(value, mask)


@pytest.mark.parametrize("invalid", [None, [True] * 4, np.ones(4, dtype=int), np.ones((1, 4), dtype=bool), np.ones(3, dtype=bool), np.zeros(4, dtype=bool)])
def test_action_mask_validation(loaded, observation, invalid):
    with pytest.raises(ActionError):
        loaded.predict(observation, invalid)


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_masked_greedy_and_lowest_index_tie(synthetic_run, contract, write_payload, observation, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable on this host")
    setup = synthetic_run[0]
    service = InferenceService(setup.candidate, setup.training.dqn, contract, device=device)
    payload = deepcopy(synthetic_run[3])
    for value in payload["weights"].values():
        value.zero_()
    payload["weights"][next(reversed(payload["weights"]))][:] = torch.tensor([3., 8., 8., 99.])
    service.load_model(write_payload(payload))
    mask = np.array([True, True, True, False])
    result = service.predict(observation, mask, include_q_values=True)
    assert result.selected_action_index == 1 and result.requested_target_green_phase == 3
    assert result.q_values == (3., 8., 8., 99.)
    mask[1] = False
    assert service.predict(observation, mask).selected_action_index == 2


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_determinism_rng_and_training_state_preserved(synthetic_run, contract, observation, mask, device):
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("MPS unavailable on this host")
    setup, trainer, result, _ = synthetic_run
    service = InferenceService(setup.candidate, setup.training.dqn, contract, device=device)
    state = trainer.agent.state_dict(compact_replay=True)
    rng = capture_rng()
    service.load_model(result["best_artifact"])
    first = service.predict(observation, mask, include_q_values=True)
    for _ in range(20):
        assert service.predict(observation, mask, include_q_values=True) == first
    assert_tree(capture_rng(), rng)
    assert_tree(trainer.agent.state_dict(compact_replay=True), state)
    model = service._loaded.model
    assert model.device.type == device and not model.training
    assert all(not p.requires_grad and p.grad is None for p in model.parameters())
    assert service.get_model_metadata().inference_device == device


def test_load_constructs_no_optimizer_or_replay(service, synthetic_run, observation, mask, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Training object must not be created")
    monkeypatch.setattr(torch.optim, "Adam", forbidden)
    monkeypatch.setattr(ReplayBuffer, "__init__", forbidden)
    service.load_model(synthetic_run[2]["best_artifact"])
    calls, forward = [], service._loaded.model.forward
    def checked(values):
        calls.append((torch.is_inference_mode_enabled(), torch.is_grad_enabled()))
        return forward(values)
    monkeypatch.setattr(service._loaded.model, "forward", checked)
    service.predict(observation, mask)
    assert calls == [(True, False)]


def test_failed_and_successful_replacement(loaded, synthetic_run, write_payload, observation, mask, tmp_path):
    before = loaded.predict(observation, mask, include_q_values=True)
    with pytest.raises(ModelLoadError):
        loaded.load_model(tmp_path / "absent")
    assert loaded.predict(observation, mask, include_q_values=True) == before
    payload = deepcopy(synthetic_run[3])
    for value in payload["weights"].values():
        value.zero_()
    payload["weights"][next(reversed(payload["weights"]))][-1] = 10
    bad = deepcopy(payload)
    bad["candidate"]["state"]["dimension"] += 1
    with pytest.raises(ModelLoadError):
        loaded.load_model(write_payload(bad))
    assert loaded.predict(observation, mask, include_q_values=True) == before
    metadata = loaded.load_model(write_payload(payload))
    after = loaded.predict(observation, mask, include_q_values=True)
    assert after.model_id == metadata.model_id != before.model_id
    assert after.selected_action_index == 3


def test_metadata_mutation_isolation(service, synthetic_run):
    first = service.load_model(synthetic_run[2]["best_artifact"])
    first.action_mapping["mapping"][0] = 999
    first.normalization[0]["scale"] = 999
    second = service.get_model_metadata()
    second.observation_schema["features"].clear()
    second.training_provenance["git"]["commit"] = "changed"
    second.validation["episodes"].clear()
    third = service.get_model_metadata()
    assert third.action_mapping["mapping"][0] == 0
    assert third.normalization[0]["scale"] != 999
    assert third.observation_schema["features"] and third.validation["episodes"]
    assert third.training_provenance["git"]["commit"] != "changed"
    with pytest.raises(FrozenInstanceError):
        third.model_id = "changed"


@pytest.mark.parametrize("dimension,count,dtype", [(1, 2, "float32"), (3, 3, "float64"), (7, 5, "float32")])
def test_dynamic_schemas_and_action_dimensions(synthetic_run, contract, write_payload, dimension, count, dtype):
    setup, _, _, base = synthetic_run
    lanes = tuple(f"synthetic_{i}" for i in range(dimension))
    features = tuple(FeatureSpec("vehicle_count", lane, 0, 100, "vehicles",
                                 normalization=NormalizationSpec("scale", scale=20)) for lane in lanes)
    schema = ObservationSchema("dynamic-raw-v1", lanes, features, dtype, None, True, "dynamic-state-v1", True)
    actions = ActionCodec(tuple(2 + i * 3 for i in range(count)), tuple(2 + i * 3 for i in range(count)), True)
    candidate = ResearchCandidate(schema, replace(setup.candidate.reward, lane_ordering=lanes, actions=actions,
                                                  measurement_schema_version=schema.version))
    dqn = replace(setup.training.dqn, hidden_layers=(5,))
    model = QNetwork(dimension, count, dqn.hidden_layers, seed=0)
    payload = deepcopy(base)
    payload.update(candidate=candidate.to_metadata(), dqn=dqn.to_metadata(), weights=model.state_dict())
    service = InferenceService(candidate, dqn, contract, device="cpu")
    metadata = service.load_model(write_payload(payload))
    values = np.ones(dimension, dtype=dtype)
    prediction = service.predict(EncodedObservation(values, schema.output_version), np.ones(count, dtype=bool), include_q_values=True)
    assert len(prediction.q_values) == count and metadata.input_dimension == dimension
    assert prediction.requested_target_green_phase == actions.mapping[prediction.selected_action_index]
    expected = model(torch.from_numpy(values.astype(np.float32))).detach().numpy()
    np.testing.assert_array_equal(prediction.q_values, expected)  # No second /20 normalization.


def test_nonfinite_output_rejected(loaded, observation, mask, monkeypatch):
    monkeypatch.setattr(loaded._loaded.model, "forward", lambda values: torch.full((4,), float("nan")))
    with pytest.raises(InferenceError, match="no action"):
        loaded.predict(observation, mask)


def test_prediction_preserves_readonly_inputs(loaded, observation, mask):
    vector, before_mask = observation.values.copy(), mask.copy()
    observation.values.setflags(write=False)
    mask.setflags(write=False)
    loaded.predict(observation, mask, include_q_values=True)
    np.testing.assert_array_equal(observation.values, vector)
    np.testing.assert_array_equal(mask, before_mask)


def test_include_q_values_requires_boolean(loaded, observation, mask):
    with pytest.raises(ConfigurationError):
        loaded.predict(observation, mask, include_q_values=1)


def test_actual_training_checkpoint_rejected(service, synthetic_run):
    with pytest.raises(ModelLoadError, match="kind/version"):
        service.load_model(synthetic_run[2]["checkpoint"])


def test_invalid_artifact_path_type(service):
    with pytest.raises(ModelLoadError, match="path must"):
        service.load_model(None)


def test_finite_weights_can_overflow_at_runtime(service, synthetic_run, observation, mask, write_payload):
    payload = deepcopy(synthetic_run[3])
    for value in payload["weights"].values():
        value.fill_(float(torch.finfo(torch.float32).max))
    service.load_model(write_payload(payload))
    with pytest.raises(InferenceError, match="non-finite"):
        service.predict(observation, mask)


def test_explicit_device_no_fallback(synthetic_run, contract, monkeypatch):
    setup = synthetic_run[0]
    with pytest.raises(ConfigurationError):
        InferenceService(setup.candidate, setup.training.dqn, contract, device="cuda")
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(DependencyError, match="no CPU fallback"):
        InferenceService(setup.candidate, setup.training.dqn, contract, device="mps")


@pytest.mark.parametrize("changes", [{"episodes": True}, {"max_episode_steps": 0}, {"validation_every_episodes": 0},
                                     {"validation_pairs": (("medium", 1),)}, {"validation_pairs": (("medium", 200),) * 2},
                                     {"is_synthetic": "yes"}, {"model_selection_metric": "unknown"},
                                     {"model_selection_direction": "unknown"}])
def test_invalid_validation_contract(contract, changes):
    with pytest.raises(ConfigurationError):
        replace(contract, **changes)

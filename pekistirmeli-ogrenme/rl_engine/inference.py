"""Standalone deterministic inference from trusted AI-P4 inference artifacts.

Inputs are schema-encoded vectors: this module never normalizes them again.
Callers must serialize load/predict operations; this is not a server or safety
controller. A selected phase is a request, never proof of simulation application.
"""

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .artifacts import load_inference_model
from .candidate_config import ResearchCandidate
from .dqn.config import DQNConfig
from .dqn.network import QNetwork, resolve_device
from .dqn.replay import float32_observation
from .errors import (ActionError, CheckpointError, ConfigurationError, DQNError,
                     InferenceError, ModelLoadError, ModelNotLoadedError, ObservationError)


@dataclass(frozen=True)
class ValidationContract:
    """Trusted expected selection schedule, independent of the training runner.

    These fields are not inferred from an artifact being validated. AI-P4's
    artifact lacks a complete training configuration; supply this contract from
    the trusted run configuration, not from arbitrary client metadata.
    """

    episodes: int
    max_episode_steps: int
    validation_every_episodes: int
    validation_pairs: tuple[tuple[str, int], ...]
    is_synthetic: bool
    model_selection_metric: str
    model_selection_direction: str

    def __post_init__(self):
        for name in ("episodes", "max_episode_steps", "validation_every_episodes"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ConfigurationError(f"{name} must be a positive integer")
        pairs = self.validation_pairs
        if not isinstance(pairs, tuple) or not pairs or any(
            not isinstance(pair, tuple) or len(pair) != 2
            or not isinstance(pair[0], str) or not pair[0].strip()
            or type(pair[1]) is not int or pair[1] < 0 or pair[1] in (1, 2, 3)
            for pair in pairs
        ):
            raise ConfigurationError("validation_pairs must be explicit scenario/seed pairs excluding reserved seeds")
        if len(set(pairs)) != len(pairs) or type(self.is_synthetic) is not bool:
            raise ConfigurationError("Validation pairs must be distinct and synthetic label boolean")
        if self.model_selection_metric not in ("mean_reward", "mean_length") or self.model_selection_direction not in ("maximize", "minimize"):
            raise ConfigurationError("Unsupported model-selection policy")


@dataclass(frozen=True)
class EncodedObservation:
    """Already encoded/normalized values in exactly schema.feature_names order.

    schema_version is ObservationSchema.output_version, not the raw measurement
    version. Construction does not attest that the caller encoded data correctly.
    """

    values: np.ndarray
    schema_version: str


@dataclass(frozen=True)
class PredictionResult:
    selected_action_index: int
    requested_target_green_phase: int
    model_id: str
    model_version: str
    # Unmasked finite network outputs in action-index order, including unavailable
    # actions. They are not probabilities, rewards or performance measurements.
    q_values: tuple[float, ...] | None


@dataclass(frozen=True)
class ModelMetadata:
    model_id: str
    model_version: str
    algorithm: str
    artifact_schema_version: int
    observation_schema: dict
    input_dimension: int
    feature_ordering: tuple[str, ...]
    normalization: tuple[dict, ...]
    action_mapping: dict
    network_architecture: dict
    training_configuration: dict | None
    training_provenance: dict
    software_versions: dict
    artifact_integrity: dict
    validation: dict
    selection: dict
    status: str
    is_synthetic: bool
    inference_device: str


@dataclass(frozen=True)
class _LoadedModel:
    model: QNetwork
    metadata: ModelMetadata


class InferenceService:
    """One model slot with atomic successful replacement and no training state.

    Before a successful load, predict/metadata raise ModelNotLoadedError. Failed
    initial load leaves the slot empty; failed replacement preserves the previous
    model and its identity. Calls must be serialized by the owning application.
    """

    def __init__(self, candidate: ResearchCandidate, dqn: DQNConfig,
                 validation: ValidationContract, *, device: str):
        if not isinstance(candidate, ResearchCandidate) or not isinstance(dqn, DQNConfig) or not isinstance(validation, ValidationContract):
            raise ConfigurationError("Inference requires a candidate, DQN config and validation contract")
        if validation.is_synthetic != candidate.schema.is_synthetic or validation.is_synthetic != candidate.reward.is_synthetic:
            raise ConfigurationError("Inference candidate and validation labels must agree")
        self._device = resolve_device(device)
        self._candidate = deepcopy(candidate)
        self._dqn = deepcopy(dqn)
        self._validation = deepcopy(validation)
        self._loaded: _LoadedModel | None = None

    def load_model(self, checkpoint_path: str | Path) -> ModelMetadata:
        """Restricted .akmodel loading; .aktrain and ordinary pickle are rejected."""
        try:
            if not isinstance(checkpoint_path, (str, Path)):
                raise CheckpointError("Artifact path must be a string or Path")
            model, payload, integrity = load_inference_model(
                Path(checkpoint_path), candidate=self._candidate, dqn=self._dqn,
                validation_contract=self._validation, device=self._device.type)
            schema = self._candidate.schema
            # Identity is content-addressed, not a claimed human release version.
            digest = integrity["payload_digest"]
            metadata = ModelMetadata(
                model_id=f"sha256:{digest}", model_version=digest,
                algorithm=payload["dqn"]["algorithm"],
                artifact_schema_version=integrity["artifact_schema_version"],
                observation_schema=schema.to_metadata(), input_dimension=schema.dimension,
                feature_ordering=schema.feature_names,
                normalization=tuple(feature["normalization"] for feature in schema.to_metadata()["features"]),
                action_mapping=self._candidate.reward.actions.to_metadata(),
                network_architecture={key: payload["dqn"][key] for key in
                                      ("hidden_layers", "activation", "network_dtype")},
                training_configuration=None,
                training_provenance={"git": payload["git"], "created_at": payload["created_at"],
                                     "dqn_configuration": payload["dqn"]},
                software_versions=payload["versions"], artifact_integrity=integrity,
                validation=payload["validation"], selection=payload["selection"],
                status="synthetic_validation_selected" if schema.is_synthetic else "validation_selected",
                is_synthetic=schema.is_synthetic, inference_device=self._device.type)
            replacement = _LoadedModel(model, deepcopy(metadata))
            result = deepcopy(metadata)
        except Exception as exc:
            raise ModelLoadError(f"Cannot load inference model: {exc}") from exc
        # No partially loaded network or mismatched metadata is made visible.
        self._loaded = replacement
        return result

    def _require_loaded(self) -> _LoadedModel:
        if self._loaded is None:
            raise ModelNotLoadedError("No inference model has been loaded")
        return self._loaded

    def get_model_metadata(self) -> ModelMetadata:
        """Return an isolated snapshot, including all nested mutable metadata."""
        return deepcopy(self._require_loaded().metadata)

    @torch.inference_mode()
    def predict(self, observation: EncodedObservation, valid_actions: np.ndarray,
                *, include_q_values: bool = False) -> PredictionResult:
        loaded = self._require_loaded()
        schema, actions = self._candidate.schema, self._candidate.reward.actions
        if not isinstance(observation, EncodedObservation):
            raise ObservationError("predict requires EncodedObservation, not raw measurements")
        if not isinstance(observation.schema_version, str) or observation.schema_version != schema.output_version:
            raise ObservationError("Encoded observation schema version mismatch")
        vector = float32_observation(observation.values, schema)
        available = actions.actions_from_mask(valid_actions)
        if not available:
            raise ActionError("Cannot predict from an empty valid-action mask")
        if type(include_q_values) is not bool:
            raise ConfigurationError("include_q_values must be boolean")
        try:
            q_values = loaded.model(torch.from_numpy(vector).to(self._device))
            if q_values.shape != (actions.count,) or not bool(torch.isfinite(q_values).all()):
                raise DQNError("Inference produced invalid Q-values")
            mask = torch.from_numpy(actions.mask(available)).to(self._device)
            # torch.argmax chooses the lowest action index on exact ties.
            selected = int(q_values.masked_fill(~mask, -torch.inf).argmax().item())
            requested = actions.require_available(selected, available)
            values = tuple(float(value) for value in q_values.cpu().tolist()) if include_q_values else None
        except Exception as exc:
            raise InferenceError(f"Inference failed; no action produced: {exc}") from exc
        return PredictionResult(requested.action_index, requested.target_green_phase,
                                loaded.metadata.model_id, loaded.metadata.model_version, values)

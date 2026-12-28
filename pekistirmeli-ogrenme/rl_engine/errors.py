"""Controlled errors exposed by AI components."""


class AIError(Exception):
    """Base error for the AI module."""


class ConfigurationError(AIError, ValueError):
    """Missing, malformed or inconsistent configuration."""


class AdapterError(AIError):
    """Adapter operation failed; never implies a successful simulation step."""


class LifecycleError(AdapterError):
    """Operation is incompatible with the adapter lifecycle."""


class ActionError(AdapterError, ValueError):
    """Unsupported action, target phase or scripted mask."""


class ObservationError(AdapterError, ValueError):
    """Observation violates the provisional structural contract."""


class DependencyError(AIError):
    """Required runtime dependency is unavailable or incompatible."""


class RewardError(AIError, ValueError):
    """Reward calculation returned an invalid value."""


class ReplayError(AIError, ValueError):
    """Replay transition, batch or sampling request is invalid."""


class DQNError(AIError, RuntimeError):
    """DQN computation or numerical optimization failed."""


class CheckpointError(AIError, ValueError):
    """Unsupported, corrupted or incompatible checkpoint/artifact."""


class TrainingError(AIError, RuntimeError):
    """Training orchestration or experiment output failed."""


class InferenceError(AIError, RuntimeError):
    """Inference computation failed; no fallback action is produced."""


class ModelNotLoadedError(InferenceError):
    """An explicit successful model load is required."""


class ModelLoadError(InferenceError):
    """Model replacement failed; any previously loaded model remains intact."""

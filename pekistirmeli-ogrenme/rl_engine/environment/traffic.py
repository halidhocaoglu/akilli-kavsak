"""Gymnasium environment using the existing provisional simulation contract."""

from collections.abc import Callable
from dataclasses import asdict
from enum import Enum
import math
from numbers import Real
from typing import NoReturn

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from ..adapters.contract import ActionFeedback, Observation, PhaseRequest, SimulationAdapter, StepResult
from ..actions import ActionCodec
from ..config import AIConfig
from ..errors import ActionError, AdapterError, ConfigurationError, LifecycleError, ObservationError, RewardError
from ..rewards import RewardCalculator, RewardEvaluation
from .schema import ObservationSchema


class EpisodeContext(str, Enum):
    MOCK_TEST = "mock_test"
    TRAINING = "training"
    VALIDATION = "validation"
    EVALUATION = "evaluation"


class EnvironmentState(str, Enum):
    NEW = "new"
    ACTIVE = "active"
    DONE = "done"
    FAILED = "failed"
    CLOSED = "closed"


class TrafficSignalEnv(gym.Env[np.ndarray, int]):
    """No simulator startup in __init__; every reset owns a fresh adapter.

    A caller must explicitly supply schema, reward, seed context and time limit.
    No warm-up, decision interval, normalization or safety policy is invented.
    """

    metadata = {"render_modes": []}
    render_mode = None

    def __init__(self, config: AIConfig, adapter_factory: Callable[[], SimulationAdapter],
                 schema: ObservationSchema, reward: RewardCalculator, *, scenario: str,
                 context: EpisodeContext, default_seed: int, time_limit_seconds: float | None):
        super().__init__()
        if not isinstance(config, AIConfig) or not callable(adapter_factory):
            raise ConfigurationError("Environment requires AIConfig and an adapter factory")
        if not isinstance(schema, ObservationSchema) or not callable(getattr(reward, "calculate", None)) or type(getattr(reward, "is_synthetic", None)) is not bool:
            raise ConfigurationError("Environment requires an explicit schema and labeled reward calculator")
        if not isinstance(context, EpisodeContext) or scenario not in config.reported_simulation.scenarios:
            raise ConfigurationError("Explicit valid episode context and scenario are required")
        if time_limit_seconds is not None and (type(time_limit_seconds) not in (int, float) or not math.isfinite(time_limit_seconds) or time_limit_seconds <= 0):
            raise ConfigurationError("Simulation time limit must be finite and positive, or explicitly None")
        self.config, self.schema, self.reward = config, schema, reward
        self.scenario, self.context = scenario, context
        self.time_limit_seconds = time_limit_seconds
        self._factory = adapter_factory
        self._seed = self._validate_seed(default_seed)
        self.actions = ActionCodec.from_config(config)
        for feature in schema.features:
            if feature.encoding == "one_hot" and not set(feature.categories).issubset(self.actions.permitted_target_phases):
                raise ConfigurationError("State one-hot categories must be permitted target green phases")
        self.action_space = spaces.Discrete(self.actions.count)
        self.observation_space = schema.make_space()
        self._state = EnvironmentState.NEW
        self._adapter: SimulationAdapter | None = None
        self._raw: Observation | None = None
        self._vector: np.ndarray | None = None
        self._episode_scenario = scenario
        self._start_time = 0.0

    @property
    def state(self) -> EnvironmentState:
        return self._state

    @property
    def simulation_time_seconds(self) -> float:
        self._require_observation()
        return self._raw.simulation_time_seconds

    def _validate_seed(self, seed: int) -> int:
        if type(seed) is not int or seed < 0:
            raise ConfigurationError("Episode seed must be a non-negative integer")
        protocol = self.config.experiment_protocol
        if self.context in (EpisodeContext.TRAINING, EpisodeContext.VALIDATION):
            if seed in protocol.reserved_evaluation_seeds:
                raise ConfigurationError("Reserved final evaluation seed cannot be used for training or validation")
            allowed = protocol.training_seeds if self.context is EpisodeContext.TRAINING else protocol.validation_seeds
            if seed not in allowed:
                raise ConfigurationError(f"Seed must be explicitly configured for {self.context.value}; an empty seed list does not authorize training")
        elif self.context is EpisodeContext.EVALUATION and seed not in protocol.reserved_evaluation_seeds:
            raise ConfigurationError("Final evaluation requires a reserved evaluation seed")
        return seed

    def _release_adapter(self) -> None:
        if self._adapter is not None:
            self._adapter.close()
            self._adapter = None

    def _fail(self, error: BaseException) -> NoReturn:
        self._state = EnvironmentState.FAILED
        try:
            self._release_adapter()
        except BaseException as cleanup_error:
            raise BaseExceptionGroup("Environment operation and adapter cleanup both failed", [error, cleanup_error]) from None
        raise error

    def _valid_actions(self) -> tuple[int, ...]:
        actions = self._adapter.get_valid_actions()
        try:
            return self.actions.validate_availability(actions)
        except ActionError as exc:
            raise AdapterError(f"Adapter returned invalid valid-action indices: {exc}") from exc

    def _info(self, observation: Observation, actions: tuple[int, ...], *, feedback: ActionFeedback | None = None,
              terminated: bool = False, truncated: bool = False, time_limit: bool = False,
              reason: str | None = None) -> dict:
        mask = self.actions.mask(actions)
        mapping = self.actions.mapping
        applied = feedback.applied_target_green_phase if feedback else None
        return {
            "is_mock": self._adapter.is_mock, "reward_is_synthetic": self.reward.is_synthetic,
            "scenario": self._episode_scenario, "seed": self._seed, "context": self.context.value,
            "observation_schema_version": self.schema.output_version, "measurement_schema_version": self.schema.version,
            "observation_dimension": self.schema.dimension, "action_count": self.actions.count,
            "valid_actions": actions, "action_mask": mask,
            "simulation_time_seconds": observation.simulation_time_seconds,
            "elapsed_simulation_seconds": observation.simulation_time_seconds - self._start_time,
            "measurement_window": asdict(observation.measurement_window),
            "requested_action_index": feedback.requested.action_index if feedback else None,
            "requested_target_green_phase": feedback.requested.target_green_phase if feedback else None,
            "applied_action_index": mapping.index(applied) if applied in mapping else None,
            "applied_target_green_phase": applied,
            "action_status": feedback.status.value if feedback else None,
            "action_reason": feedback.reason if feedback else None,
            "adapter_terminated": terminated, "adapter_truncated": truncated,
            "time_limit_reached": time_limit, "termination_reason": reason,
        }

    def reset(self, *, seed: int | None = None, options: dict | None = None) -> tuple[np.ndarray, dict]:
        if self._state is EnvironmentState.CLOSED:
            raise LifecycleError("Environment reset unavailable after close")
        if options is not None and (not isinstance(options, dict) or set(options) - {"scenario"}):
            raise ConfigurationError("Reset options support only an explicit scenario")
        scenario = (options or {}).get("scenario", self.scenario)
        if scenario not in self.config.reported_simulation.scenarios:
            raise ConfigurationError(f"Unknown scenario: {scenario!r}")
        selected_seed = self._validate_seed(self._seed if seed is None else seed)
        # Invalid user input leaves an existing episode and its resources intact.
        try:
            self._release_adapter()
        except BaseException:
            self._state = EnvironmentState.FAILED
            raise
        try:
            super().reset(seed=selected_seed)
            self.action_space.seed(selected_seed)
            self._seed, self._episode_scenario = selected_seed, scenario
            self._adapter = self._factory()
            if not isinstance(self._adapter, SimulationAdapter) or type(self._adapter.is_mock) is not bool:
                raise AdapterError("Factory must return a SimulationAdapter with an explicit is_mock label")
            if self._adapter.is_mock != self.schema.is_synthetic:
                raise ConfigurationError("Synthetic schema and mock adapter labels must agree")
            if self.reward.is_synthetic and not self._adapter.is_mock:
                raise ConfigurationError("Synthetic reward cannot be used with a production adapter")
            if self.context is EpisodeContext.MOCK_TEST and not self._adapter.is_mock:
                raise ConfigurationError("mock_test context requires an explicitly mock adapter")
            self._adapter.initialize(scenario, selected_seed)
            raw = self._adapter.reset()
            vector = self.schema.encode(raw)
            if self.time_limit_seconds is not None and raw.simulation_time_seconds >= self.time_limit_seconds:
                raise ObservationError("Reset observation is already at or beyond the configured simulation time limit")
            self._start_time = raw.simulation_time_seconds
            info = self._info(raw, self._valid_actions())
        except BaseException as error:
            self._fail(error)
        self._raw, self._vector, self._state = raw, vector, EnvironmentState.ACTIVE
        return vector.copy(), info

    def _validate_transition(self, result: StepResult, requested: PhaseRequest) -> None:
        if not isinstance(result, StepResult) or type(result.terminated) is not bool or type(result.truncated) is not bool:
            raise AdapterError("Adapter must return StepResult with separate boolean end flags")
        if type(result.is_mock) is not bool or result.is_mock != self._adapter.is_mock:
            raise AdapterError("Adapter result mock label mismatch")
        self.actions.validate_feedback(result.feedback, requested)
        reason = result.termination_reason
        if reason is not None and (not isinstance(reason, str) or not reason.strip()):
            raise AdapterError("Adapter reasons must be non-empty text or None")

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        if self._state is not EnvironmentState.ACTIVE:
            raise LifecycleError(f"Environment step unavailable in state {self._state.value}; reset is required")
        requested = self.actions.request(action)
        action = requested.action_index
        try:
            valid_actions = self._valid_actions()
        except BaseException as error:
            self._fail(error)
        self.actions.require_available(action, valid_actions)
        try:
            response = self._adapter.request_action(action)
            if not isinstance(response, PhaseRequest) or type(response.action_index) is not int or type(response.target_green_phase) is not int or response != requested:
                raise AdapterError("Adapter request disagrees with configured action-to-phase mapping")
            result = self._adapter.advance()
            self._validate_transition(result, requested)
            vector = self.schema.encode(result.observation)
            if result.observation.simulation_time_seconds <= self._raw.simulation_time_seconds:
                raise ObservationError("Simulation time must strictly increase after advance")
            details = None
            calculate_details = getattr(self.reward, "calculate_details", None)
            if callable(calculate_details):
                details = calculate_details(self._raw, result)
                if not isinstance(details, RewardEvaluation):
                    raise RewardError("Detailed reward calculator must return RewardEvaluation")
                reward = details.total
            else:
                reward = self.reward.calculate(self._raw, result)
            if isinstance(reward, (bool, np.bool_)) or not isinstance(reward, Real) or not math.isfinite(reward):
                raise RewardError("Reward calculator must return a finite real scalar")
            time_limit = self.time_limit_seconds is not None and result.observation.simulation_time_seconds >= self.time_limit_seconds
            terminated, truncated = result.terminated, bool(result.truncated or time_limit)
            done = terminated or truncated
            reason = result.termination_reason or ("simulation_time_limit" if time_limit else None)
            info = self._info(result.observation, () if done else self._valid_actions(), feedback=result.feedback,
                              terminated=result.terminated, truncated=result.truncated, time_limit=bool(time_limit), reason=reason)
            if details is not None:
                info["reward_breakdown"] = details.to_info()
        except BaseException as error:
            self._fail(error)
        self._raw, self._vector = result.observation, vector
        self._state = EnvironmentState.DONE if done else EnvironmentState.ACTIVE
        if done:
            try:
                self._release_adapter()
            except BaseException:
                self._state = EnvironmentState.FAILED
                raise
        return vector.copy(), float(reward), terminated, truncated, info

    def _require_observation(self) -> None:
        if self._state not in (EnvironmentState.ACTIVE, EnvironmentState.DONE):
            raise LifecycleError(f"Environment observation unavailable in state {self._state.value}")

    def get_observation(self) -> np.ndarray:
        self._require_observation()
        return self._vector.copy()

    def get_valid_actions(self) -> tuple[int, ...]:
        self._require_observation()
        if self._state is EnvironmentState.DONE:
            return ()
        try:
            return self._valid_actions()
        except BaseException as error:
            self._fail(error)

    def close(self) -> None:
        try:
            self._release_adapter()
        except BaseException:
            self._state = EnvironmentState.FAILED
            raise
        self._state = EnvironmentState.CLOSED

    def __enter__(self):
        if self._state is EnvironmentState.CLOSED:
            raise LifecycleError("Cannot enter a closed environment")
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        try:
            self.close()
        except BaseException as cleanup_error:
            if exc_value is not None:
                raise BaseExceptionGroup("Context body and environment cleanup both failed", [exc_value, cleanup_error]) from None
            raise

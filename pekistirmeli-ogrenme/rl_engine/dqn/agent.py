"""One-step standard DQN; episode orchestration and checkpoints belong to AI-P4."""

from copy import deepcopy
import math
import platform

import numpy as np
import torch

from ..actions import ActionCodec
from ..config import ExperimentProtocol, validate_context_seed
from ..environment import EpisodeContext, ObservationSchema, TrafficSignalEnv
from ..errors import ActionError, ConfigurationError, DQNError, LifecycleError, ReplayError
from .config import DQNConfig
from .network import QNetwork, resolve_device
from .optimization import OptimizationMetrics, bellman_targets
from .replay import ReplayBuffer, ReplayTransition, float32_observation


class DQNAgent:
    def __init__(self, schema: ObservationSchema, actions: ActionCodec, config: DQNConfig, *,
                 protocol: ExperimentProtocol, context: EpisodeContext, seed: int):
        if not isinstance(schema, ObservationSchema) or not isinstance(actions, ActionCodec) or not isinstance(config, DQNConfig):
            raise ConfigurationError("DQN requires existing observation/action interfaces and DQNConfig")
        if not isinstance(context, EpisodeContext):
            raise ConfigurationError("DQN requires an explicit EpisodeContext")
        validate_context_seed(protocol, context.value, seed)
        if seed >= 2**63:
            raise ConfigurationError("DQN seed must be less than 2**63")
        self.schema, self.actions, self.config = schema, actions, config
        self.protocol, self.context, self.seed = protocol, context, seed
        self.device = resolve_device(config.device)
        init_sequence, explore_sequence, replay_sequence = np.random.SeedSequence(seed).spawn(3)
        network_seed = int(init_sequence.generate_state(1, dtype=np.uint64)[0]) % 2**63
        replay_seed = int(replay_sequence.generate_state(1, dtype=np.uint64)[0])
        self._rng = np.random.default_rng(explore_sequence)
        self.online = QNetwork(schema.dimension, actions.count, config.hidden_layers, seed=network_seed).to(self.device)
        self.target = deepcopy(self.online)
        self.target.requires_grad_(False)
        self.target.eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=config.learning_rate)
        self.loss_function = torch.nn.HuberLoss(delta=config.huber_delta, reduction="mean")
        self.replay = ReplayBuffer(config.replay_capacity, schema, actions, seed=replay_seed)
        self.decision_steps = self.optimizer_steps = 0
        self._optimization_failed = False

    @classmethod
    def from_env(cls, env: TrafficSignalEnv, config: DQNConfig, *, seed: int) -> "DQNAgent":
        if not isinstance(env, TrafficSignalEnv):
            raise ConfigurationError("DQN from_env requires TrafficSignalEnv")
        if env.observation_space.shape != (env.schema.dimension,) or env.action_space.n != env.actions.count:
            raise ConfigurationError("Environment spaces disagree with configured observation/action schemas")
        return cls(env.schema, env.actions, config, protocol=env.config.experiment_protocol, context=env.context, seed=seed)

    @property
    def epsilon(self) -> float:
        return self.config.epsilon_at(self.decision_steps)

    def _require_learning_context(self) -> None:
        if self.context not in (EpisodeContext.MOCK_TEST, EpisodeContext.TRAINING):
            raise LifecycleError("Validation/evaluation agents are inference-only; training state must not be mutated")
        if self._optimization_failed:
            raise DQNError("A prior optimizer step failed; rebuild/restore the agent before further training")

    def _tensor(self, observation: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(float32_observation(observation, self.schema)).to(self.device)

    @torch.no_grad()
    def select_action(self, observation: np.ndarray, action_mask: np.ndarray, *, explore: bool = True) -> int:
        if type(explore) is not bool:
            raise ConfigurationError("explore must be boolean")
        if self._optimization_failed:
            raise DQNError("Agent has a failed optimizer state; inference is unavailable")
        values = self._tensor(observation)
        available = self.actions.actions_from_mask(action_mask)
        if not available:
            raise ActionError("Cannot select an action from an empty valid-action mask")
        if explore:
            self._require_learning_context()
        if explore and self._rng.random() < self.epsilon:
            action = int(self._rng.choice(available))
        else:
            q_values = self.online(values)
            mask = torch.from_numpy(action_mask.copy()).to(self.device)
            action = int(q_values.masked_fill(~mask, -torch.inf).argmax().item())
        if explore:
            self.decision_steps += 1
        return action

    def predict(self, observation: np.ndarray, action_mask: np.ndarray) -> int:
        """Greedy inference: no RNG draws, mode changes or training-state updates."""
        return self.select_action(observation, action_mask, explore=False)

    def remember(self, transition: ReplayTransition, *, requested_action_index: int | None = None) -> None:
        self._require_learning_context()
        if requested_action_index is not None:
            expected = self.actions.request(requested_action_index).action_index
            if not isinstance(transition, ReplayTransition) or transition.action != expected:
                raise ReplayError("Replay action must match the selected/requested action index, not the applied phase")
        self.replay.append(transition)

    @staticmethod
    def _finite_parameters(module: QNetwork, name: str) -> None:
        if any(not bool(torch.isfinite(parameter).all()) for parameter in module.parameters()):
            raise DQNError(f"Non-finite {name} network parameters")

    def _finite_optimizer(self) -> None:
        for values in self.optimizer.state.values():
            for value in values.values():
                if isinstance(value, torch.Tensor) and not bool(torch.isfinite(value).all()):
                    raise DQNError("Non-finite Adam optimizer state")

    @torch.no_grad()
    def sync_target(self) -> None:
        self._require_learning_context()
        self._finite_parameters(self.online, "online")
        try:
            self.target.load_state_dict(self.online.state_dict())
            self.target.requires_grad_(False)
            self.target.eval()
        except BaseException as exc:
            self._optimization_failed = True
            self.optimizer.zero_grad(set_to_none=True)
            if not isinstance(exc, Exception):
                raise
            raise DQNError("Target synchronization failed; agent must be rebuilt or restored") from exc

    def optimize(self) -> OptimizationMetrics:
        self._require_learning_context()
        if len(self.replay) < self.config.minimum_replay_size:
            raise ReplayError("Minimum replay size has not been reached; no optimizer update performed")
        self._finite_parameters(self.online, "online")
        self._finite_parameters(self.target, "target")
        self._finite_optimizer()
        batch = self.replay.validate_batch(self.replay.sample(self.config.batch_size))
        observations = torch.from_numpy(batch.observations.astype(np.float32)).to(self.device)
        next_observations = torch.from_numpy(batch.next_observations.astype(np.float32)).to(self.device)
        actions = torch.from_numpy(batch.actions).to(self.device)
        rewards = torch.from_numpy(batch.rewards).to(self.device)
        terminated = torch.from_numpy(batch.terminated).to(self.device)
        next_masks = torch.from_numpy(batch.next_action_masks).to(self.device)
        # Truncation deliberately does not enter this bootstrap mask.
        with torch.no_grad():
            next_q = torch.zeros((len(batch.actions), self.actions.count), dtype=torch.float32, device=self.device)
            bootstrap = ~terminated
            if self.config.gamma > 0 and bool(bootstrap.any()):
                next_q[bootstrap] = self.target(next_observations[bootstrap])
            targets = bellman_targets(rewards, terminated, next_masks, next_q, self.config.gamma)
        predicted = self.online(observations).gather(1, actions.unsqueeze(1)).squeeze(1)
        loss = self.loss_function(predicted, targets)
        if not bool(torch.isfinite(loss)):
            raise DQNError("Non-finite Huber loss")
        statistics = {
            "selected_q_mean": float(predicted.detach().mean().item()),
            "selected_q_minimum": float(predicted.detach().min().item()),
            "selected_q_maximum": float(predicted.detach().max().item()),
            "target_mean": float(targets.mean().item()),
            "target_minimum": float(targets.min().item()), "target_maximum": float(targets.max().item()),
        }
        if not all(math.isfinite(value) for value in statistics.values()):
            raise DQNError("Non-finite Q-value or target statistics")
        self.optimizer.zero_grad(set_to_none=True)
        try:
            loss.backward()
            gradients = [parameter.grad for parameter in self.online.parameters() if parameter.grad is not None]
            if not gradients or any(not bool(torch.isfinite(gradient).all()) for gradient in gradients):
                raise DQNError("Non-finite or missing online-network gradients")
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                self.online.parameters(), self.config.gradient_clip_norm, error_if_nonfinite=True, foreach=False)
            clipped_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(gradient) for gradient in gradients]))
            if not bool(torch.isfinite(clipped_norm)):
                raise DQNError("Non-finite clipped gradient norm")
        except Exception as exc:
            self.optimizer.zero_grad(set_to_none=True)
            if isinstance(exc, DQNError):
                raise
            raise DQNError(f"DQN backward/clipping failed: {exc}") from exc
        try:
            self.optimizer.step()
            self._finite_parameters(self.online, "updated online")
            self._finite_optimizer()
        except BaseException as exc:
            # No silent rollback or continued learning with invalid Adam moments.
            self._optimization_failed = True
            self.optimizer.zero_grad(set_to_none=True)
            if not isinstance(exc, Exception):
                raise
            raise DQNError("Optimizer step failed/non-finite state detected; agent must be rebuilt or restored") from exc
        self.optimizer_steps += 1
        synchronized = self.optimizer_steps % self.config.target_update_interval == 0
        if synchronized:
            self.sync_target()
        return OptimizationMetrics(
            loss=float(loss.detach().item()), epsilon=self.epsilon, **statistics,
            gradient_norm=float(gradient_norm.item()), clipped_gradient_norm=float(clipped_norm.item()),
            optimizer_step=self.optimizer_steps, target_synchronized=synchronized,
            batch_size=self.config.batch_size, replay_size=len(self.replay))

    def state_dict(self, *, compact_replay: bool = False) -> dict:
        """Isolated state for future checkpointing; no files are created or loaded."""
        def snapshot(value):
            if isinstance(value, torch.Tensor):
                return value.detach().cpu().clone()
            if isinstance(value, dict):
                return {key: snapshot(item) for key, item in value.items()}
            if isinstance(value, list):
                return [snapshot(item) for item in value]
            if isinstance(value, tuple):
                return tuple(snapshot(item) for item in value)
            return deepcopy(value)
        return {
            "algorithm": "standard_dqn", "config": self.config.to_metadata(),
            "schema": self.schema.to_metadata(), "actions": self.actions.to_metadata(),
            "context": self.context.value, "seed": self.seed,
            "decision_steps": self.decision_steps, "optimizer_steps": self.optimizer_steps,
            "optimization_failed": self._optimization_failed,
            "online": snapshot(self.online.state_dict()), "target": snapshot(self.target.state_dict()),
            "optimizer": snapshot(self.optimizer.state_dict()),
            "replay": self.replay.checkpoint_state() if compact_replay else self.replay.state_dict(),
            "exploration_rng_state": deepcopy(self._rng.bit_generator.state),
            "python_version": platform.python_version(), "pytorch_version": torch.__version__,
        }

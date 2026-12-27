"""Standard DQN target math and immutable update diagnostics."""

from dataclasses import dataclass
import math

import torch

from ..errors import ConfigurationError, DQNError


@torch.no_grad()
def bellman_targets(rewards: torch.Tensor, terminated: torch.Tensor, next_action_masks: torch.Tensor,
                    next_q_values: torch.Tensor, gamma: float) -> torch.Tensor:
    if type(gamma) not in (int, float) or not math.isfinite(gamma) or not 0 <= gamma <= 1:
        raise ConfigurationError("Bellman gamma must be finite and in [0, 1]")
    if not all(isinstance(value, torch.Tensor) for value in (rewards, terminated, next_action_masks, next_q_values)):
        raise DQNError("Bellman target inputs must be tensors")
    if rewards.ndim != 1 or not rewards.numel() or terminated.shape != rewards.shape:
        raise DQNError("Bellman rewards/terminated shapes must match a non-empty batch")
    if next_q_values.ndim != 2 or next_q_values.shape[0] != rewards.shape[0] or not next_q_values.shape[1] or next_action_masks.shape != next_q_values.shape:
        raise DQNError("Bellman next Q-values and masks must have shape [batch, action_count]")
    if rewards.dtype != torch.float32 or next_q_values.dtype != torch.float32 or terminated.dtype != torch.bool or next_action_masks.dtype != torch.bool:
        raise DQNError("Bellman targets require float32 values and boolean masks/flags")
    if any(value.device != rewards.device for value in (terminated, next_action_masks, next_q_values)):
        raise DQNError("Bellman inputs must share one device")
    if not bool(torch.isfinite(rewards).all()):
        raise DQNError("Bellman rewards must be finite")
    targets = rewards.detach().clone()
    bootstrap = ~terminated
    if gamma > 0 and bool(bootstrap.any()):
        masks = next_action_masks[bootstrap]
        if not bool(masks.any(dim=1).all()):
            raise DQNError("Bootstrap requires a verified non-empty next action mask, including at truncation")
        values = next_q_values[bootstrap]
        if not bool(torch.isfinite(values).all()):
            raise DQNError("Bootstrapping target Q-values must be finite")
        maxima = values.masked_fill(~masks, -torch.inf).max(dim=1).values
        targets[bootstrap] += gamma * maxima
    if not bool(torch.isfinite(targets).all()):
        raise DQNError("Bellman target overflow or non-finite target")
    return targets


@dataclass(frozen=True)
class OptimizationMetrics:
    loss: float
    epsilon: float
    selected_q_mean: float
    selected_q_minimum: float
    selected_q_maximum: float
    target_mean: float
    target_minimum: float
    target_maximum: float
    gradient_norm: float
    clipped_gradient_norm: float
    optimizer_step: int
    target_synchronized: bool
    batch_size: int
    replay_size: int

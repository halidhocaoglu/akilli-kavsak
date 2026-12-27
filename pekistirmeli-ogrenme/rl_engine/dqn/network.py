"""Simple float32 Q-network with explicit CPU/MPS selection."""

import torch
from torch import nn

from ..errors import ConfigurationError, DependencyError, DQNError, ObservationError


def resolve_device(name: str) -> torch.device:
    if name not in ("cpu", "mps"):
        raise ConfigurationError("Only cpu and mps devices are supported")
    if name == "mps" and not torch.backends.mps.is_available():
        raise DependencyError("MPS was explicitly requested but is unavailable; no CPU fallback performed")
    return torch.device(name)


class QNetwork(nn.Module):
    def __init__(self, observation_dimension: int, action_count: int, hidden_layers: tuple[int, ...], *, seed: int):
        super().__init__()
        if any(type(size) is not int or size < 1 for size in (observation_dimension, action_count)):
            raise ConfigurationError("Q-network dimensions must be positive integers")
        if not isinstance(hidden_layers, tuple) or not hidden_layers or any(type(size) is not int or size < 1 for size in hidden_layers):
            raise ConfigurationError("Q-network hidden_layers must be positive integer widths")
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ConfigurationError("Network seed must be an integer in [0, 2**63)")
        self.observation_dimension, self.action_count = observation_dimension, action_count
        # CPU-only initialization; restore the caller's CPU RNG afterwards.
        # No CUDA or MPS RNG is seeded or used during construction.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            layers = []
            size = observation_dimension
            for width in hidden_layers:
                layers.extend((nn.Linear(size, width, device="cpu", dtype=torch.float32), nn.ReLU()))
                size = width
            layers.append(nn.Linear(size, action_count, device="cpu", dtype=torch.float32))
            self.layers = nn.Sequential(*layers)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if not isinstance(inputs, torch.Tensor) or inputs.ndim not in (1, 2) or inputs.shape[-1] != self.observation_dimension:
            raise ObservationError("Q-network input must be [dimension] or [batch, dimension]")
        if inputs.ndim == 2 and inputs.shape[0] == 0:
            raise ObservationError("Q-network batch must not be empty")
        if inputs.dtype != torch.float32 or inputs.device != self.device:
            raise ObservationError("Q-network input must be float32 on the network device")
        if not bool(torch.isfinite(inputs).all()):
            raise ObservationError("Q-network inputs must be finite")
        result = self.layers(inputs)
        if not bool(torch.isfinite(result).all()):
            raise DQNError("Q-network produced non-finite Q-values")
        return result

"""Replaceable reward boundary; production reward design belongs to AI-P2."""

from dataclasses import dataclass
import math
from typing import Protocol

from .adapters.contract import Observation, StepResult
from .errors import ConfigurationError


class RewardCalculator(Protocol):
    is_synthetic: bool

    def calculate(self, previous: Observation, transition: StepResult) -> float: ...


@dataclass(frozen=True)
class SyntheticConstantReward:
    """Explicit test fixture value, unrelated to traffic performance."""

    value: float
    is_synthetic = True

    def __post_init__(self):
        if type(self.value) not in (int, float) or not math.isfinite(self.value):
            raise ConfigurationError("Synthetic reward must be an explicitly supplied finite number")

    def calculate(self, previous: Observation, transition: StepResult) -> float:
        return float(self.value)

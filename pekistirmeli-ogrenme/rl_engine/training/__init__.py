"""AI-P4 research training infrastructure; no production simulator integration."""

from .config import TrainingConfig, TrainingSetup, load_training_config
from .runner import Trainer

__all__ = ["TrainingConfig", "TrainingSetup", "Trainer", "load_training_config"]

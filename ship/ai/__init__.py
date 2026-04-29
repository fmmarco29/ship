"""AI module: surrogate model and training utilities."""

from ship.ai.model import HullSurrogate, MLPRegressor
from ship.ai.trainer import Trainer

__all__ = ["HullSurrogate", "MLPRegressor", "Trainer"]
"""
Training Package for TSP Solver

This package provides the core training functionality for the TSP solver,
including training loops, loss functions, and metric tracking. It manages
the complete training lifecycle of the TSP models.
"""

from .trainer import TSPTrainer
from .loss import compute_tour_loss_with_labels
from .metrics import TrainingMetrics


# Package version
__version__ = '1.0.0'

# Define public interface
__all__ = [
    'TSPTrainer',
    'compute_tour_loss_with_labels',
    'TrainingMetrics'
]

# Package metadata
__author__ = 'Bernard Patrice Helles'
__email__ = 'bhelles@wgu.edu'
__description__ = 'Training components for TSP solving using transformer architectures'

# Optional: Define commonly used constants
DEFAULT_TEMPERATURE = 1.0
DISTANCE_WEIGHT = 30.5
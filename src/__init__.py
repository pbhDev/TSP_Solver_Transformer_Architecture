"""
TSP Solver Package
A neural network-based solution for the Traveling Salesman Problem using Transformer architecture.
"""

__version__ = '1.0.0'
__author__ = 'Bernard Patrice Helles'

# Import core components for easy access
from .models.transformer import TSPTransformer
from .data.dataset import TSPDataset
from .training.trainer import TSPTrainer
from .training.loss import compute_tour_loss_with_labels
from .visualization.plotting import (
    visualize_comparison,
    visualize_distance_patterns,
    visualize_training_history
)

# Make key configuration and utilities available
from configs.config import Config
from .data.utils import get_device

# Defines what should be available when using `from src import *`
__all__ = [
    'TSPTransformer',
    'TSPDataset',
    'train_model',
    'compute_tour_loss_with_labels',
    'visualize_comparison',
    'visualize_distance_patterns',
    'visualize_training_history',
    'Config',
    'get_device'
]

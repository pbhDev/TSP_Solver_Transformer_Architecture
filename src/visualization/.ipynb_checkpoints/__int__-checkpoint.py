"""
Visualization Package for TSP Solver

This package provides visualization tools for the TSP solver, including
training metrics plotting, tour visualization, and distance pattern analysis.
It supports both training-time and inference-time visualizations.
"""

from .plotting import (
    visualize_comparison,
    visualize_distance_patterns,
    visualize_training_history
)

# Package version
__version__ = '1.0.0'

# Define public interface
__all__ = [
    'visualize_comparison',
    'visualize_distance_patterns',
    'visualize_training_history'
]

# Package metadata
__author__ = 'Bernard Patrice Helles'
__email__ = 'bhelles@wgu.edu'
__description__ = 'Visualization tools for TSP solving using transformer architectures'

# Try to import optional visualization dependencies
try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False
    import warnings
    warnings.warn("Seaborn not available. Using matplotlib for basic plotting.")
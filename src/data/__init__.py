"""
Data Management Package for TSP Solver

This package handles all data-related operations including dataset creation,
preprocessing of city coordinates, and data utilities for the TSP solver.
It provides tools for loading, processing, and managing TSP problem instances.
"""

from .dataset import TSPDataset
from .preprocessing import process_city_data, validate_coordinates
from .utils import save_dataset, load_dataset, validate_batch_size

# Define package version
__version__ = '1.0.0'

# Define public interface
__all__ = [
    'TSPDataset',
    'process_city_data',
    'validate_coordinates',
    'save_dataset',
    'load_dataset'
]

# Optional: Add package metadata
__author__ = 'Bernard Patrice Helles'
__email__ = 'bhelles@wgu.edu'
__description__ = 'Data management tools for TSP solving'
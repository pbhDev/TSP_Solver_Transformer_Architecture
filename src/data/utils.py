"""
Utility Functions for TSP Data Management

This module provides utility functions for handling data operations in the TSP solver,
including dataset saving/loading, distance calculations, and data validation helpers.
"""

import torch
import numpy as np
import os
from typing import Optional, Tuple, List, Dict
import logging
from datetime import datetime

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def save_dataset(dataset: torch.utils.data.Dataset, path: str) -> None:
    """
    Save a dataset to the specified path with error handling and logging.
    
    Args:
        dataset: The dataset to save
        path: Path where the dataset should be saved
    """
    try:
        directory = os.path.dirname(path)
        if directory and not os.path.exists(directory):
            os.makedirs(directory)
            
        torch.save(dataset, path)
        logger.info(f"Dataset successfully saved to {path}")
    except Exception as e:
        logger.error(f"Error saving dataset: {str(e)}")
        raise RuntimeError(f"Failed to save dataset: {str(e)}")

def load_dataset(path: str) -> torch.utils.data.Dataset:
    """
    Load a dataset from the specified path with error handling.
    
    Args:
        path: Path to the saved dataset
        
    Returns:
        Loaded dataset
        
    Raises:
        FileNotFoundError: If dataset file doesn't exist
        RuntimeError: If loading fails
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
        
    try:
        dataset = torch.load(path)
        logger.info(f"Dataset successfully loaded from {path}")
        return dataset
    except Exception as e:
        logger.error(f"Error loading dataset: {str(e)}")
        raise RuntimeError(f"Failed to load dataset: {str(e)}")

def calculate_tour_length(cities: np.ndarray, tour: List[int]) -> float:
    """
    Calculate the total length of a tour.
    
    Args:
        cities: Array of city coordinates
        tour: List of city indices representing the tour
        
    Returns:
        Total tour length
    """
    return sum(
        np.linalg.norm(cities[tour[i]] - cities[tour[i + 1]])
        for i in range(len(tour) - 1)
    )

def generate_dataset_filename(num_cities: int, num_samples: int, seed: int) -> str:
    """
    Generate a standardized filename for dataset storage.
    
    Args:
        num_cities: Number of cities in the dataset
        num_samples: Number of samples in the dataset
        seed: Random seed used for generation
        
    Returns:
        Formatted filename string
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"dataset_{num_cities}_{num_samples}_{seed}_{timestamp}.pt"

def get_device() -> torch.device:
    """
    Determine the best available device for computation.
    
    Returns:
        torch.device object for the optimal available device
    """
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")

def validate_batch_size(batch_size: int, dataset_size: int) -> bool:
        """
        Validate and adjust batch size if necessary.
        
        Args:
            batch_size: Requested batch size
            dataset_size: Total size of the dataset
            
        Returns:
            Valid batch size
        """
        if batch_size % 8 > 0:
            print(f"Batch size ({batch_size}) is not a multiple of 8 ")
            return False
            
                         
        elif batch_size > dataset_size * 0.7:
            print(f"Not enough samples for training, validation and \ntest given Batch size ({batch_size}) "
                          f" Please lower batch size or add more samples")
            return False
        else:
        
            return True


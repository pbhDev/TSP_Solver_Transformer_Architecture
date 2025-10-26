"""
Data Preprocessing Module for TSP Solver

This module handles the preprocessing of city coordinates, including loading,
normalization, validation, and caching of coordinate data. It ensures data 
quality and consistency for the TSP solver.
"""

import pandas as pd
import numpy as np
import os
from typing import Optional, Tuple, Union
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def process_city_data(file_in: str = 'data/raw/cities_data_long_lat.csv',
                     file_out: str = 'data/processed/normalized_cities_data.csv') -> np.ndarray:
    """
    Process and normalize city coordinate data from input CSV file.
    
    Args:
        file_in: Path to input CSV file containing raw city coordinates
        file_out: Path to output file for storing normalized coordinates
        
    Returns:
        Normalized city coordinates as a numpy array
        
    Raises:
        ValueError: If input data is invalid or missing required columns
        RuntimeError: If data processing fails
    """
    try:
        # Check for existing normalized data and the data if exist
        if os.path.exists(file_out):
            return _load_normalized_data(file_out)
        
        # Process original data, if no normalized data found
        return _process_raw_data(file_in, file_out)
        
    except Exception as e:
        logger.error(f"Error in data processing: {str(e)}")
        raise

def _load_normalized_data(file_path: str) -> np.ndarray:
    """
    Load and validate existing normalized coordinate data.
    
    Args:
        file_path: Path to normalized data file
        
    Returns:
        Normalized coordinate array
        
    Raises:
        ValueError: If loaded data is invalid
    """
    try:
        normalized_data = pd.read_csv(file_path)
        
        # Validate data structure
        if not all(col in normalized_data.columns for col in ['latitude_X', 'longitude_Y']):
            raise ValueError("Normalized data file missing required columns")
        
        # Convert to numpy array
        city_coords = normalized_data[['latitude_X', 'longitude_Y']].values
        
        # Verify normalization
        if not validate_coordinates(city_coords):
            raise ValueError("Loaded data falls outside expected range [-1, 1]")
        
        logger.info(f"Successfully loaded normalized data from {file_path}")
        return city_coords
        
    except Exception as e:
        logger.error(f"Error loading normalized data: {str(e)}")
        raise

def _process_raw_data(file_in: str, file_out: str) -> np.ndarray:
    """
    Process raw coordinate data and save normalized version.
    
    Args:
        file_in: Input file path
        file_out: Output file path
        
    Returns:
        Normalized coordinate array
        
    Raises:
        ValueError: If input data is invalid
    """
    try:
        # Read and validate input data
        df = pd.read_csv(file_in)
        _validate_raw_data(df)
        
        # Clean data
        df = df.dropna()
        df = df.drop_duplicates()
        
        # Normalize coordinates
        normalized_coords = _normalize_coordinates(df)
        
        # Save normalized data
        normalized_df = pd.DataFrame(
            normalized_coords,
            columns=['latitude_X', 'longitude_Y']
        )
        normalized_df.to_csv(file_out, index=False)
        
        logger.info(f"Successfully processed and saved normalized data to {file_out}")
        return normalized_coords
        
    except Exception as e:
        logger.error(f"Error processing raw data: {str(e)}")
        raise

def _validate_raw_data(df: pd.DataFrame) -> None:
    """
    Validate raw coordinate data structure and values.
    
    Args:
        df: DataFrame containing raw coordinate data
        
    Raises:
        ValueError: If data validation fails
    """
    if not all(col in df.columns for col in ['latitude', 'longitude']):
        raise ValueError("Input file missing column(s): latitude and/or longitude")

    # make sure coordinates are within global range
    if not (df['latitude'].between(-90, 90).all() and 
            df['longitude'].between(-180, 180).all()):
        raise ValueError("Coordinates outside valid ranges")

def _normalize_coordinates(df: pd.DataFrame) -> np.ndarray:
    """
    Normalize latitude and longitude coordinates to [-1, 1] range.
    
    Args:
        df: DataFrame containing raw coordinates
        
    Returns:
        Normalized coordinate array
    """
    normalized_coords = np.zeros_like(df[['latitude', 'longitude']].values, dtype=float)
    
    # Normalize latitude (-90 to 90 -> -1 to 1)
    normalized_coords[:, 0] = df['latitude'] / 90.0
    
    # Normalize longitude (-180 to 180 -> -1 to 1)
    normalized_coords[:, 1] = df['longitude'] / 180.0
    
    return normalized_coords

def validate_coordinates(coords: np.ndarray) -> bool:
    """
    Validate normalized coordinate array.
    
    Args:
        coords: Array of coordinates to validate
        
    Returns:
        True if coordinates are valid, False otherwise
    """
    if not isinstance(coords, np.ndarray):
        return False
        
    if coords.ndim != 2 or coords.shape[1] != 2:
        return False
        
    if not (np.all(coords >= -1) and np.all(coords <= 1)):
        return False
        
    return True
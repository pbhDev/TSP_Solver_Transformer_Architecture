"""
TSP Dataset Implementation

This module provides the dataset functionality for handling TSP problem instances,
including data loading, processing, and batch generation for training.
"""

import torch
from torch.utils.data import Dataset
import numpy as np
import os
from typing import Dict, List, Optional, Tuple
from src.data.preprocessing import process_city_data, validate_coordinates
import random
import math


class TSPDataset(Dataset):
    def __init__(self, num_cities, num_samples, seed, config, same_seed ):
        """
        Initialize TSP Dataset with real city coordinates using varied seeds.
        """
        self.data = []
        self.num_cities = num_cities
        self.num_samples = num_samples
        self.seed = seed
        self.config = config
        self.same_seed = same_seed
        
        if same_seed :
            self.get_data_same_seed()
        else:
            self.get_data_incremental_seed(self.config)        
                
    def get_data_same_seed(self,):

        random.seed(self.seed)
        try:
            city_pool = self._load_city_data(self.config.cities_file_path, self.config)
            
            if not validate_coordinates(city_pool):
                raise ValueError("Invalid city coordinates detected")
            
            if len(city_pool) < self.num_cities:
                raise ValueError(f"Not enough cities in dataset. Need {self.num_cities}, have {len(city_pool)}")
                
        except Exception as e:
            print(f"Warning: Could not load city data: {str(e)}")
            print("Falling back to random coordinate generation")
            city_pool = None
        
                   
        list_of_indices = []
            
        if city_pool is not None:
                 # Generate samples with different seeds
                while len(list_of_indices) < self.num_samples:
                    # Set a different seed for each sample
                    # random.seed(seed + len(list_of_indices))
                    
                    # Randomly select cities from the pool
                    indices = random.sample(range(len(city_pool)), self.num_cities)
                    indices = set(indices)
                    # check for duplicates 
                    # eg. {23,14,52} and {14,23,52} are the same tour
                    if indices not in list_of_indices:
                        list_of_indices.append(indices)
                        indices = list(indices)
                        #print (indices)
                        cities = city_pool[indices]
                        #print("cities =", cities[:1])
                        # Compute distance matrix
                        dist_matrix = np.linalg.norm(cities[:, None, :] - cities[None, :, :], axis=-1)
                        
                        # Generate tours
                        greedy_tour = self._generate_greedy_tour(cities)
                        optimal_tour = self._optimize_tour(cities, greedy_tour)
                        
                        features = {
                            'coordinates': torch.tensor(cities, dtype=torch.float32),
                            'distance_matrix': torch.tensor(dist_matrix, dtype=torch.float32),
                            'greedy_tour': torch.tensor(greedy_tour, dtype=torch.long),
                            'optimal_tour': torch.tensor(optimal_tour, dtype=torch.long),
                        }
                        
                        self.data.append(features)
            
        else:
                # Generate samples with different seeds
                for sample_idx in range(self.num_samples):
                    # Set a different seed for each sample
                    # random.seed(seed + sample_idx)
                    # Generate random coordinates
                    cities = np.array([[random.random(), random.random()] for _ in range(self.num_cities)])
                
                    # Compute distance matrix
                    dist_matrix = np.linalg.norm(cities[:, None, :] - cities[None, :, :], axis=-1)
                    
                    # Generate tours
                    greedy_tour = self._generate_greedy_tour(cities)
                    optimal_tour = self._optimize_tour(cities, greedy_tour)
                    
                    features = {
                        'coordinates': torch.tensor(cities, dtype=torch.float32),
                        'distance_matrix': torch.tensor(dist_matrix, dtype=torch.float32),
                        'greedy_tour': torch.tensor(greedy_tour, dtype=torch.long),
                        'optimal_tour': torch.tensor(optimal_tour, dtype=torch.long),
                    }
                    
                    self.data.append(features)


    def get_data_incremental_seed(self,config):
        try:
            city_pool = self._load_city_data(config.cities_file_path, config)
            
            if not validate_coordinates(city_pool):
                raise ValueError("Invalid city coordinates detected")
            
            if len(city_pool) < self.num_cities:
                raise ValueError(f"Not enough cities in dataset. Need {self.num_cities}, have {len(city_pool)}")
                
        except Exception as e:
            print(f"Warning: Could not load city data: {str(e)}")
            print("Falling back to random coordinate generation")
            city_pool = None
        
        # Generate samples with different seeds
        for sample_idx in range(self.num_samples):
            # Set a different seed for each sample
            random.seed(self.seed + sample_idx)
            
            if city_pool is not None:
                # Randomly select cities from the pool
                indices = random.sample(range(len(city_pool)), self.num_cities)
                cities = city_pool[indices]
            else:
                # Generate random coordinates
                cities = np.array([[random.random(), random.random()] for _ in range(self.num_cities)])
            
            # Compute distance matrix
            dist_matrix = np.linalg.norm(cities[:, None, :] - cities[None, :, :], axis=-1)
            
            # Generate tours
            greedy_tour = self._generate_greedy_tour(cities)
            optimal_tour = self._optimize_tour(cities, greedy_tour)
            
            features = {
                'coordinates': torch.tensor(cities, dtype=torch.float32),
                'distance_matrix': torch.tensor(dist_matrix, dtype=torch.float32),
                'greedy_tour': torch.tensor(greedy_tour, dtype=torch.long),
                'optimal_tour': torch.tensor(optimal_tour, dtype=torch.long),
            }
            
            self.data.append(features)

    
    @staticmethod
    def generate_random_tour(num_cities):
        """Generate a random tour visiting all cities."""
        tour = list(range(num_cities))
        random.shuffle(tour)
        return tour

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]
    
        
    def _load_city_data(self, cities_file: str, config) -> np.ndarray:
        """
        Load and validate city coordinates from file.
        
        Args:
            cities_file: Path to the file containing city coordinates
            
        Returns:
            Array of normalized city coordinates
        """
        cities_file = config.cities_file_path
        file_out = config.cities_file_norm_path
        
        if not os.path.exists(cities_file):
            raise FileNotFoundError(f"City data file not found: {cities_file}")
            
        
        
        city_pool = process_city_data(cities_file, file_out)
        if not validate_coordinates(city_pool):
            raise ValueError("Invalid city coordinates in file")
            
        return city_pool
    
    
    def _compute_distance_matrix(self, cities: np.ndarray) -> np.ndarray:
        """
        Compute pairwise distance matrix between cities.
        
        Args:
            cities: Array of city coordinates
            
        Returns:
            Matrix of pairwise distances between cities
        """
        return np.linalg.norm(cities[:, None, :] - cities[None, :, :], axis=-1)
        
    
    @staticmethod
    def _optimize_tour(cities, tour):
        """Improve tour using 2-opt local search."""
        best = tour
        improved = True

        while improved:
            improved = False
            for i in range(1, len(tour) - 2):
                for j in range(i + 1, len(tour)):
                    if j - i == 1:
                        continue

                    new_tour = tour[:i] + tour[i:j][::-1] + tour[j:]
                    if TSPDataset.tour_distance(cities, new_tour) < TSPDataset.tour_distance(cities, best):
                        best = new_tour
                        improved = True

        return best
    
    @staticmethod
    def _generate_greedy_tour(cities: np.ndarray) -> List[int]:
        """
        Generate a greedy TSP solution.
        
        Args:
            cities: Array of city coordinates
            
        Returns:
            List of city indices representing the tour
        """
        num_cities = cities.shape[0]
        visited = [0]  # Start from first city
        unvisited = set(range(1, num_cities))
        
        while unvisited:
            last = visited[-1]
            next_city = min(unvisited,
                          key=lambda city: np.linalg.norm(cities[last] - cities[city]))
            visited.append(next_city)
            unvisited.remove(next_city)
            
        return visited

    @staticmethod
    def tour_distance(cities, tour):
        """Calculate the total distance of a tour."""
        return sum(np.linalg.norm(cities[tour[i]] - cities[tour[i + 1]])
                  for i in range(len(tour) - 1))



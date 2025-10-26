"""
Loss Functions for TSP Solver

This module implements specialized loss functions for training the TSP solver,
combining tour distance optimization with cross-entropy learning signals.
"""

import torch
import torch.nn.functional as F
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)

def compute_tour_loss_with_labels(scores, target_tours, distance_matrix,temperature=1.0):
    """Loss function combining tour length and solution quality"""
    """Enhanced loss function focusing on tour quality"""
    """Loss function without in-place operations"""
    batch_size, num_cities = scores.size()
    device = scores.device
    
    ce_loss = 0
    tour_distance = 0
    visited_mask = torch.zeros(batch_size, num_cities, dtype=torch.bool, device=device)
    current_cities = torch.zeros(batch_size, dtype=torch.long, device=device)
    
    for step in range(num_cities):
        # Create new mask for current scores instead of in-place operation
        current_scores = scores.clone()
        mask = visited_mask.clone()  # Create a new mask each time
        current_scores = torch.where(mask, torch.full_like(current_scores, -1e4), current_scores)
        
        # Temperature scaling
        scaled_scores = current_scores / temperature
        
        # Current targets and predictions
        targets = target_tours[:, step]
        log_probs = F.log_softmax(scaled_scores, dim=1)
        
        # Cross entropy loss
        ce_loss += F.nll_loss(log_probs, targets)
        
        # Calculate distance component
        if step > 0:
            assert torch.all(current_cities < num_cities), f"Out-of-bounds current_cities at step {step}"
            step_distance = distance_matrix[torch.arange(batch_size, device=device), current_cities, targets]
            tour_distance += step_distance.mean()
        
        # Update visited mask without in-place operations
        visit_update = torch.zeros_like(visited_mask)
        visit_update[torch.arange(batch_size, device=device), targets] = True
        visited_mask = visited_mask | visit_update  # Using | instead of in-place operations
        
        current_cities = targets
    
    # Add return to start distance
    tour_distance += distance_matrix[torch.arange(batch_size, device=device), current_cities, target_tours[:, 0]].mean()
    
    # Combine losses with dynamic weighting
    total_loss = ce_loss / num_cities # + 30.5 * tour_distance / num_cities (as alternative)
    
    return total_loss, tour_distance / num_cities

  
def calculate_tour_distance(
    tour: torch.Tensor,
    distance_matrix: torch.Tensor
) -> torch.Tensor:
    """
    Calculate the total distance of a tour.
    
    Args:
        tour: Tensor of city indices representing the tour (batch_size, num_cities)
        distance_matrix: Pairwise distances between cities (batch_size, num_cities, num_cities)
        
    Returns:
        Tensor containing total tour distances (batch_size,)
    """
    batch_size = tour.size(0)
    device = tour.device
    
    total_distance = torch.zeros(batch_size, device=device)
    
    # Calculate distances between consecutive cities
    for i in range(tour.size(1) - 1):
        current_cities = tour[:, i]
        next_cities = tour[:, i + 1]
        
        step_distance = distance_matrix[
            torch.arange(batch_size, device=device),
            current_cities,
            next_cities
        ]
        total_distance += step_distance
    
    # Add return distance to start
    return_distance = distance_matrix[
        torch.arange(batch_size, device=device),
        tour[:, -1],
        tour[:, 0]
    ]
    total_distance += return_distance
    
    return total_distance


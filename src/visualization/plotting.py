"""
Plotting Functions for TSP Solver

This module provides visualization functions for analyzing TSP solutions
and training metrics, including tour comparisons and distance patterns.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from typing import Optional, Dict
import logging

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False
    logging.warning("Seaborn not available. Using basic matplotlib styling.")

def visualize_comparison(model: torch.nn.Module,
                        test_dataset: torch.utils.data.Dataset,
                        config: Dict,
                        tour_sample_index: int) -> None:
    """
    Visualize and compare model's predicted tour with the greedy solution.
    
    Args:
        model_path: Path to saved model
        test_dataset: Test dataset containing TSP instances
        config: Configuration dictionary
        tour_sample_index: Index of tour to visualize
    """
    # Set up the plot
    plt.figure(figsize=(12, 6))
    
    # Get test sample
    test_sample = test_dataset[tour_sample_index]
    coordinates = test_sample['coordinates'].unsqueeze(0).to(config.device)
    cities = test_sample['coordinates'].cpu().numpy()
    distance_matrix = test_sample['distance_matrix'].unsqueeze(0).to(config.device)
    
    with torch.no_grad():
        city_scores = model(coordinates, distance_matrix)
        _, predicted_order = torch.sort(city_scores, dim=-1, descending=True)
        predicted_order = predicted_order.squeeze().tolist()
    
    # Ensure starting from city 0
    if predicted_order[0] != 0:
        zero_index = predicted_order.index(0)
        predicted_order = predicted_order[zero_index:] + predicted_order[:zero_index]
    predicted_order.append(predicted_order[0])
    
    # Get greedy solution
    greedy_solution = test_sample['greedy_tour'].numpy().tolist()
    if greedy_solution[0] != 0:
        zero_index = greedy_solution.index(0)
        greedy_solution = greedy_solution[zero_index:] + greedy_solution[:zero_index]
    greedy_solution.append(greedy_solution[0])
    
    # Calculate distances
    model_distance = calculate_total_distance(predicted_order, cities)
    greedy_distance = calculate_total_distance(greedy_solution, cities)
    distance_diff_percentage = ((model_distance - greedy_distance) / greedy_distance) * 100
    
    # Plot model tour
    plt.subplot(1, 2, 1)
    _plot_tour(cities, predicted_order, 'Model Tour', model_distance)
    
    # Plot greedy tour
    plt.subplot(1, 2, 2)
    _plot_tour(cities, greedy_solution, 'Greedy Tour', greedy_distance)
    
    plt.suptitle(f"Tour Comparison\nDistance Difference: {distance_diff_percentage:.2f}%")
    plt.tight_layout()
    if config.visualize_comparison_path:
        plt.savefig(config.visualize_comparison_path+"_"+str(tour_sample_index) +".png")

def visualize_distance_patterns(model: torch.nn.Module,
                              test_dataset: torch.utils.data.Dataset,
                              config: Dict,
                              sample_index: int = 0) -> None:
    """
    Visualize distance patterns and model predictions for a specific tour.
    
    Args:
        model: The TSP solver model
        test_dataset: Test dataset containing TSP instances
        config: Configuration dictionary
        sample_index: Index of sample to visualize
    """
    model.eval()
    test_sample = test_dataset[sample_index]
    coordinates = test_sample['coordinates'].unsqueeze(0).to(config.device)
    distance_matrix = test_sample['distance_matrix'].unsqueeze(0).to(config.device)
    
    with torch.no_grad():
        city_scores = model(coordinates, distance_matrix)
        _, predicted_order = torch.sort(city_scores, dim=-1, descending=True)
        predicted_order = predicted_order.squeeze().cpu().numpy()
    
    # Create visualization
    fig = plt.figure(figsize=(15, 5))
    gs = plt.GridSpec(1, 3, width_ratios=[1.5, 1, 1])
    
    # Distance matrix heatmap
    ax1 = plt.subplot(gs[0])
    distance_matrix_np = distance_matrix.squeeze().cpu().numpy()
    if SEABORN_AVAILABLE:
        sns.heatmap(distance_matrix_np, cmap='viridis', ax=ax1)
    else:
        im = ax1.imshow(distance_matrix_np, cmap='viridis')
        plt.colorbar(im, ax=ax1)
    ax1.set_title('City-to-City Distances')
    
    # Tour pattern
    ax2 = plt.subplot(gs[1])
    cities = coordinates.squeeze().cpu().numpy()
    _plot_tour_pattern(cities, predicted_order, ax2)
    
    # Distance distribution
    ax3 = plt.subplot(gs[2])
    _plot_distance_distribution(distance_matrix_np, ax3)
    
    plt.tight_layout()
    if config.distance_distr_path:
        plt.savefig(config.distance_distr_path)
 

def visualize_training_history(metrics: Dict,
                             config: Dict,
                             save_path: Optional[str] = None) -> None:
    """
    Visualize training metrics over time.
    
    Args:
        metrics: Dictionary containing training metrics
        config: Configuration dictionary
        save_path: Optional path to save the plot
    """
    plt.figure(figsize=(15, 8))
    
    # Create grid for subplots
    gs = plt.GridSpec(2, 1, height_ratios=[2, 1])
    
    # Plot losses
    ax1 = plt.subplot(gs[0])
    epochs = range(1, len(metrics.train_loss) + 1)
    ax1.plot(epochs, metrics.train_loss, 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, metrics.val_loss, 'r--', label='Validation Loss', linewidth=2)
    
    # Add learning rate annotations
    for epoch, lr in metrics.learning_rates.items():
        ax1.axvline(x=epoch, color='gray', linestyle=':', alpha=0.5)
        ax1.text(epoch, ax1.get_ylim()[1], f'LR: {lr:.1e}',
                rotation=90, verticalalignment='top')
    
    ax1.set_title('Training Progress')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend(loc='upper right')
    
    # Plot distances
    ax2 = plt.subplot(gs[1])
    ax2.plot(epochs, metrics.train_distance, 'g-', label='Training Distance', linewidth=2)
    ax2.plot(epochs, metrics.val_distance, 'm--', label='Validation Distance', linewidth=2)
    ax2.set_xlabel('Epoch')
    ax2.set_ylabel('Average Tour Distance')
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend(loc='upper right')
    
    plt.tight_layout()
    
    if config.visual_train_hist_path:
        plt.savefig(config.visual_train_hist_path)

def _plot_tour(cities: np.ndarray,
               tour: list,
               title: str,
               distance: float) -> None:
    """Helper function to plot a single tour."""
    for i in range(len(tour) - 1):
        start, end = cities[tour[i]], cities[tour[i + 1]]
        plt.plot([start[0], end[0]], [start[1], end[1]], '-o', markersize=14, label=f'{i}')
        # Annotate the starting point of the edge with its index
        plt.text(start[0], start[1], str(tour[i]), color="blue", fontsize=9, ha="center", va="center") 
    # Annotate the last city in the tour
    end = cities[tour[-1]]
    plt.text(end[0], end[1], str(tour[-1]), color="blue", fontsize=9, ha="center", va="center")
    
    plt.title(f"{title}\nDistance: {distance:.2f}")
    

def _plot_tour_pattern(cities: np.ndarray,
                      tour: np.ndarray,
                      ax: plt.Axes) -> None:
    """Helper function to plot tour pattern with gradient colors."""
    ax.scatter(cities[:, 0], cities[:, 1], c='blue', s=100)
    
    for i, (x, y) in enumerate(cities):
        ax.annotate(f'City {i}', (x, y), xytext=(5, 5),
                   textcoords='offset points')
    
    ax.set_title('Predicted Tour Pattern')


def _plot_distance_distribution(distances: np.ndarray,
                              ax: plt.Axes) -> None:
    """Helper function to plot distance distribution."""
    if SEABORN_AVAILABLE:
        sns.histplot(distances.flatten(), bins=30, ax=ax)
    else:
        ax.hist(distances.flatten(), bins=30, color='blue', alpha=0.7)
    ax.set_title('Distance Distribution')
    ax.set_xlabel('Distance')
    ax.set_ylabel('Frequency')


def calculate_total_distance(tour: list,
                           cities: np.ndarray) -> float:
    """Calculate total distance of a tour."""
    return sum(np.linalg.norm(cities[tour[i]] - cities[tour[i + 1]])
              for i in range(len(tour) - 1))



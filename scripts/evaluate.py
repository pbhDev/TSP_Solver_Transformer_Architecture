"""
Evaluation Script for TSP Solver

This script provides functionality for evaluating trained TSP models,
including performance metrics calculation and solution visualization.
"""

import argparse
import logging
import os
import sys
import torch
import numpy as np
import json
from datetime import datetime

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from configs.config import Config
from src.models.transformer import TSPTransformer
from src.visualization.plotting import (
    visualize_comparison,
    visualize_distance_patterns
)
from src.data.dataset import TSPDataset
from torch.utils.data import DataLoader

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def evaluate_model(model, test_loader, config): # calculate_batch_tour_distances
    """
    1. Comprehensive model evaluation on test sets
    2. Performance metrics calculation
    3. Optional visualization generation
    4. Results saving and logging
    ---
    Evaluate model performance on test set.
    
    Returns dictionary of evaluation metrics.
    """
    
    model.eval()
    total_model_distance = 0
    total_greedy_distance = 0
    num_samples = 0
    
    with torch.no_grad():
        for batch in test_loader:
        
            # Prepare inputs - add batch dimension
            coordinates = batch['coordinates'].unsqueeze(0).to(config.device)
            distance_matrix = batch['distance_matrix'].unsqueeze(0).to(config.device)
            greedy_tour = batch['greedy_tour'].unsqueeze(0).to(config.device)
            
            # Get model predictions
            scores = model(coordinates, distance_matrix)
            _, predicted_order = torch.sort(scores, dim=-1, descending=True)

            predicted_order = predicted_order.squeeze().cpu().numpy()
            greedy_tour = greedy_tour.squeeze().cpu().numpy()
            
            # Ensure tour starts from city 0
            if predicted_order[0] != 0:
                zero_index = np.where(predicted_order == 0)[0][0]
                predicted_order = np.concatenate([
                    predicted_order[zero_index:],
                    predicted_order[:zero_index]
                ])
            
            # Add return to start
            predicted_order = np.append(predicted_order, predicted_order[0])
            greedy_tour = np.append(greedy_tour, greedy_tour[0])

            
            # Calculate distances
            model_distances = calculate_total_distance(predicted_order, coordinates.squeeze().cpu().numpy())
            greedy_distances = calculate_total_distance(greedy_tour, coordinates.squeeze().cpu().numpy())
            
            total_model_distance += model_distances.sum().item()
            total_greedy_distance += greedy_distances.sum().item()
            num_samples += coordinates.size(0)
    
    avg_model_distance = total_model_distance / num_samples
    avg_greedy_distance = total_greedy_distance / num_samples
    improvement = ((avg_greedy_distance - avg_model_distance) / avg_greedy_distance) * 100
    
    return {
        'avg_model_distance': avg_model_distance,
        'avg_greedy_distance': avg_greedy_distance,
        'improvement_percentage': improvement,
        'num_samples': num_samples
    }

def generate_visualizations(model, test_dataset, config, num_samples=5):
    """Generate and save visualizations of model solutions."""
    os.makedirs(os.path.join(config.output_dir, 'visualizations'), exist_ok=True)
    
    for i in range(num_samples):
        # Tour comparison
        visualize_comparison(
            model=model,
            test_dataset=test_dataset,
            config=config,
            tour_sample_index=i
        )
        plt.savefig(
            os.path.join(config.output_dir, f'visualizations/tour_comparison_{i}.png')
        )
        plt.close()
        
        # Distance patterns
        visualize_distance_patterns(
            model=model,
            test_dataset=test_dataset,
            config=config,
            sample_index=i
        )
        plt.savefig(
            os.path.join(config.output_dir, f'visualizations/distance_patterns_{i}.png')
        )
        plt.close()

def calculate_total_distance(tour, cities):
    """Calculate the total distance of a tour, excluding self-distances."""
    return sum(np.linalg.norm(cities[tour[i]] - cities[tour[i + 1]]) for i in range(-1, len(tour) - 1) if tour[i] != tour[i + 1])

def main():
    """Main evaluation function."""
    args = parse_arguments()
    
    try:
        # Load configuration
        config = Config(args.config_path) if args.config_path else Config()
        
        # Create output directory
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_dir = os.path.join(args.output_dir, f"eval_{timestamp}")
        os.makedirs(output_dir, exist_ok=True)
        
        # Create test dataset
        logger.info("Creating test dataset...")
        test_dataset = TSPDataset(
            num_cities=config.num_cities,
            num_samples=args.num_test_samples,
            seed=config.seed + 1000  # Different seed for test set
        )
        
        test_loader = DataLoader(
            test_dataset,
            batch_size=config.batch_size,
            shuffle=False,
            num_workers=4,
            pin_memory=True
        )
        
        # Load model
        logger.info("Loading model...")
        model = TSPTransformer(
            num_cities=config.num_cities,
            d_model=config.d_model,
            nhead=config.nhead,
            num_layers=config.num_layers,
            dropout=0.0  # No dropout during evaluation
        ).to(config.device)
        
        model.load_state_dict(torch.load(args.model_path, map_location=config.device), weights_only=True)
        
        # Evaluate model
        logger.info("Evaluating model...")
        results = evaluate_model(model, test_loader, config)
        
        # Save results
        results_file = os.path.join(output_dir, 'evaluation_results.json')
        with open(results_file, 'w') as f:
            json.dump(results, f, indent=4)
        
        # Log results
        logger.info("Evaluation Results:")
        logger.info(f"Average Model Distance: {results['avg_model_distance']:.4f}")
        logger.info(f"Average Greedy Distance: {results['avg_greedy_distance']:.4f}")
        logger.info(f"Improvement: {results['improvement_percentage']:.2f}%")
        

        # Generate visualizations
        logger.info("Generating visualizations...")
        generate_visualizations(
            model=model,
            test_dataset=test_dataset,
            config=config,
            output_dir=output_dir,
            num_samples=args.num_visualizations
        )
        
        logger.info(f"Evaluation results saved to {output_dir}")
        
    except Exception as e:
        logger.error(f"Error during evaluation: {str(e)}")
        raise
    
    logger.info("Evaluation completed successfully.")

if __name__ == "__main__":
    main()

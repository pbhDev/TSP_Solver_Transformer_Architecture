"""
Training Metrics Tracking Module

This module implements metrics tracking and analysis for the TSP solver training process.
It provides functionality to record, analyze, and export training metrics for monitoring
model performance and training progress.
"""

from typing import Dict, List, Optional
import numpy as np
from dataclasses import dataclass, field
import json
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

@dataclass
class TrainingMetrics:
    """
    Tracks and manages training metrics throughout the training process.
    
    Attributes:
        train_loss: List of training loss values per epoch
        val_loss: List of validation loss values per epoch
        train_distance: List of average training tour distances per epoch
        val_distance: List of average validation tour distances per epoch
        learning_rates: Dictionary mapping epoch numbers to learning rates
        best_val_distance: Best validation distance achieved
        epoch_times: List of epoch completion timestamps
    """
    
    train_loss: List[float] = field(default_factory=list)
    val_loss: List[float] = field(default_factory=list)
    train_distance: List[float] = field(default_factory=list)
    val_distance: List[float] = field(default_factory=list)
    learning_rates: Dict[int, float] = field(default_factory=dict)
    best_val_distance: float = float('inf')
    epoch_times: List[str] = field(default_factory=list)

    def update(self, epoch: int, train_loss: float, val_loss: float,
               train_distance: float, val_distance: float, learning_rate: float) -> None:
        """
        Update metrics with new values from an epoch.
        
        Args:
            epoch: Current epoch number
            train_loss: Training loss value
            val_loss: Validation loss value
            train_distance: Average training tour distance
            val_distance: Average validation tour distance
            learning_rate: Current learning rate
        """
        self.train_loss.append(train_loss)
        self.val_loss.append(val_loss)
        self.train_distance.append(train_distance)
        self.val_distance.append(val_distance)
        self.learning_rates[epoch] = learning_rate
        self.epoch_times.append(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
        

    def get_current_metrics(self) -> Dict[str, float]:
        """
        Get the most recent metrics values.
        
        Returns:
            Dictionary containing latest metric values
        """
        return {
            'train_loss': self.train_loss[-1] if self.train_loss else None,
            'val_loss': self.val_loss[-1] if self.val_loss else None,
            'train_distance': self.train_distance[-1] if self.train_distance else None,
            'val_distance': self.val_distance[-1] if self.val_distance else None,
            'best_val_distance': self.best_val_distance
        }

    def get_improvement_percentage(self) -> float:
        """
        Calculate the percentage improvement in validation distance.
        
        Returns:
            Percentage improvement from first to best validation distance
        """
        if not self.val_distance:
            return 0.0
            
        initial_distance = self.val_distance[0]
        return ((initial_distance - self.best_val_distance) / initial_distance) * 100

    def save_to_file(self, filepath: str) -> None:
        """
        Save metrics to a JSON file.
        
        Args:
            filepath: Path where metrics should be saved
        """
        try:
            metrics_dict = {
                'train_loss': self.train_loss,
                'val_loss': self.val_loss,
                'train_distance': self.train_distance,
                'val_distance': self.val_distance,
                'learning_rates': {str(k): v for k, v in self.learning_rates.items()},
                'best_val_distance': self.best_val_distance,
                'epoch_times': self.epoch_times
            }
            
            with open(filepath, 'w') as f:
                json.dump(metrics_dict, f, indent=4)
                
            logger.info(f"Metrics saved to {filepath}")
            
        except Exception as e:
            logger.error(f"Error saving metrics: {str(e)}")

    def load_from_file(self, filepath: str) -> None:
        """
        Load metrics from a JSON file.
        
        Args:
            filepath: Path to the metrics file
        """
        try:
            with open(filepath, 'r') as f:
                metrics_dict = json.load(f)
                
            self.train_loss = metrics_dict['train_loss']
            self.val_loss = metrics_dict['val_loss']
            self.train_distance = metrics_dict['train_distance']
            self.val_distance = metrics_dict['val_distance']
            self.learning_rates = {int(k): v for k, v in metrics_dict['learning_rates'].items()}
            self.best_val_distance = metrics_dict['best_val_distance']
            self.epoch_times = metrics_dict['epoch_times']
            
            logger.info(f"Metrics loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Error loading metrics: {str(e)}")

    def get_summary(self) -> str:
        """
        Generate a summary of the training metrics.
        
        Returns:
            String containing a summary of key metrics
        """
        return (
            f"Training Summary:\n"
            f"Total Epochs: {len(self.train_loss)}\n"
            f"Best Validation Distance: {self.best_val_distance:.4f}\n"
            f"Final Training Loss: {self.train_loss[-1]:.4f}\n"
            f"Final Validation Loss: {self.val_loss[-1]:.4f}\n"
            f"Improvement: {self.get_improvement_percentage():.2f}%\n"
            f"Training Duration: {self._calculate_duration()}"
        )

    def _calculate_duration(self) -> str:
        """Calculate the total training duration."""
        if len(self.epoch_times) < 2:
            return "N/A"
            
        start = datetime.strptime(self.epoch_times[0], "%Y-%m-%d %H:%M:%S")
        end = datetime.strptime(self.epoch_times[-1], "%Y-%m-%d %H:%M:%S")
        duration = end - start
        
        return str(duration)
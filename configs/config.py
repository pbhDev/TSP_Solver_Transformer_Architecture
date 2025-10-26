"""
Configuration Module for TSP Solver

This module defines the configuration parameters for training and evaluating
the TSP solver, including model architecture, training settings, and data parameters.
"""

import torch
from dataclasses import dataclass
from typing import Optional
from datetime import datetime
import os
import yaml
import logging

logger = logging.getLogger(__name__)

@dataclass
class Config:
    """Configuration class containing all parameters for the TSP solver."""
    
    def __init__(self, num_cities, num_samples, batch_size = 64, num_epochs = 32, config_path: Optional[str] = None):
        """
        Initialize configuration with default values or from a config file.
        
        Args:
            config_path: Optional path to YAML configuration file
        """
        # Data parameters
        self.num_cities: int = num_cities
        self.num_samples: int = num_samples
        self.seed: int = 42
        
        # Model architecture
        self.d_model: int = 256
        self.nhead: int = 8
        self.num_layers: int = 4
        self.dropout: float = 0.1
        
        # Training hyperparameters
        self.batch_size: int = batch_size
        self.learning_rate: float = 1e-5 #5e-5
        self.weight_decay: float = 1e-5
        self.num_epochs: int = num_epochs # 200 # 256
        self.patience: int = 10 # 100
        self.scheduler_patience: int = 1
        self.scheduler_factor: float = 0.5
        self.min_lr: float = 1e-6
        self.gradient_clip: float = 0.4
        
        # Optimizer settings
        self.beta1: float = 0.9
        self.beta2: float = 0.999
        self.epsilon: float = 1e-8
        
        # Loss function parameters
        self.temperature_start: float = 1.0
        self.temperature_end: float = 0.5
        self.distance_weight: float = 30.5
        
        # Data augmentation
        self.use_augmentation: bool = True
        self.augment_probability: float = 0.5
        
        # Early stopping
        self.early_stopping: bool = True
        self.early_stopping_min_delta: float = 1e-4
        
        # Checkpoint settings
        self.checkpoint_frequency: int = 10
        
        # Beam search parameters
        self.beam_width: int = 5
        self.length_penalty: float = 0.1
        
        # Hardware settings
        self.device = torch.device('cuda' if torch.cuda.is_available()  else 'mps' if torch.backends.mps.is_available()  else 'cpu')
                
        ##### Paths , Comment if needed when using an online Notebook editor #####
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.model_dir = "models"
        self.log_dir = "logs"
        self.data_dir = "data"
        self.output_dir = "outputs"
        self.data_processed_dir = "data/processed"
        self.data_raw_dir = "data/raw"
        self.visualization_dir = "visualizations"
       
        ##### Remove comment if needed when using Google Colab ####
        # self.model_dir = "/content/drive/MyDrive/Colab Notebooks/models"
        # self.log_dir = "/content/drive/MyDrive/Colab Notebooks/logs"
        # self.data_dir = "/content/drive/MyDrive/Colab Notebooks/data"
        # self.output_dir = "/content/drive/MyDrive/Colab Notebooks/outputs"
        # self.data_processed_dir = "/content/drive/MyDrive/Colab Notebooks/data/processed"
        # self.data_raw_dir = "/content/drive/MyDrive/Colab Notebooks/data/raw"
        # self.visualization_dir = "/content/drive/MyDrive/Colab Notebooks/visualizations"


        # File paths
        self.model_path = os.path.join(self.model_dir, f"tsp_model.pth") 
        self.best_model_path = os.path.join(self.model_dir, f"tsp_model_{timestamp}.pth")
        self.checkpoint_path = os.path.join(self.model_dir, )
        self.log_file = os.path.join(self.log_dir, f"training_log_{timestamp}.txt")
        self.config_save_path = os.path.join(self.log_dir, f"config_{timestamp}.yaml")
        self.test_dataset_path = os.path.join(self.data_dir, f"cached/test_data.pth")
        self.dataset_saved_file = "" 
        self.cities_file_path = os.path.join(self.data_raw_dir, f"cities_data_long_lat.csv")
        self.cities_file_norm_path = os.path.join(self.data_processed_dir, f"normalized_cities_data.csv")
        self.visual_dist_matrix_path = os.path.join(self.visualization_dir, f"visual_dist_{timestamp}.png")
        self.tour_pattern_path = os.path.join(self.visualization_dir, f"tour_pattern_{timestamp}.png")
        self.visual_train_hist_path = os.path.join(self.visualization_dir,  f"visual_train_hist_{timestamp}.png")
        self.distance_distr_path = os.path.join(self.visualization_dir, f"distance_distr_{timestamp}.png")
        self.visualize_comparison_path = os.path.join(self.visualization_dir, f"visualize_comparison_{timestamp}_")

        # Load from config file if provided
        if config_path:
            self.load_config(config_path)
            
        # Save current config
        self.save_config()
            
        
    def load_config(self, config_path: str) -> None:
        """
        Load configuration from a YAML file.
        
        Args:
            config_path: Path to configuration file
        """
        try:
            with open(config_path, 'r') as f:
                config_dict = yaml.safe_load(f)
            
            # Update attributes from config file
            for key, value in config_dict.items():
                if hasattr(self, key):
                    setattr(self, key, value)
                else:
                    logger.warning(f"Unknown configuration parameter: {key}")
                    
            logger.info(f"Configuration loaded from {config_path}")
            
        except Exception as e:
            logger.error(f"Error loading configuration: {str(e)}")
            raise
    
    def save_config(self) -> None:
        """Save current configuration to a YAML file."""
        try:
            config_dict = {key: value for key, value in vars(self).items()
                          if not key.startswith('_')}
            
            # Handle non-serializable objects
            config_dict['device'] = str(config_dict['device'])
            
            with open(self.config_save_path, 'w') as f:
                yaml.dump(config_dict, f, default_flow_style=False)
                
            logger.info(f"Configuration saved to {self.config_save_path}")
            
        except Exception as e:
            logger.error(f"Error saving configuration: {str(e)}")
            
    def __str__(self) -> str:
        """Return string representation of configuration."""
        return (f"TSP Solver Configuration:\n"
                f"- Data: {self.num_cities} cities, {self.num_samples} samples\n"
                f"- Model: {self.d_model} dimensions, {self.num_layers} layers\n"
                f"- Training: {self.num_epochs} epochs, batch size {self.batch_size}\n"
                f"- Device: {self.device}")
    
    def validate(self) -> bool:
        """
        Validate configuration parameters.
        
        Returns:
            True if configuration is valid
        """
        try:
            assert self.num_cities > 0, "Number of cities must be positive"
            assert self.num_samples > 0, "Number of samples must be positive"
            assert self.d_model > 0, "Model dimension must be positive"
            assert 0 <= self.dropout < 1, "Dropout must be between 0 and 1"
            assert self.learning_rate > 0, "Learning rate must be positive"
            return True
        except AssertionError as e:
            logger.error(f"Configuration validation failed: {str(e)}")
            return False

    
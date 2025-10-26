import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from typing import Dict, Tuple, Optional
import logging
import time
from datetime import datetime
import os

from .metrics import TrainingMetrics
from .loss import compute_tour_loss_with_labels
from security.encrypt import encrypt_model

logger = logging.getLogger(__name__)
 
class TSPTrainer:
    """
    Manages the training process for the TSP solver model.
    
    This class handles the complete training lifecycle, including training loops,
    validation, checkpoint management, and metric tracking.
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau,
        config: Dict,
        model_path: str = "checkpoints"
        
    ):
        """
        Initialize the trainer with model and training configurations.
        
        Args:
            model: The TSP solver model
            optimizer: Optimizer for model parameters
            scheduler: Learning rate scheduler
            config: Training configuration parameters
            model_path: Directory for saving model
        """
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.model_path = config.model_path
        self.metrics = TrainingMetrics()
        
        # Ensure checkpoint directory exists
        os.makedirs(model_path, exist_ok=True)
        
        # Setup device
        self.device = config.device
        self.model = self.model.to(self.device)

    def train(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        security_key: str = "this_1_my_32bytes_encryption_key" # b is not counted.
    ) -> Tuple[TrainingMetrics, float]:
        """
        Execute the complete training loop.
        
        Args:
            train_loader: DataLoader for training data
            val_loader: DataLoader for validation data
            
        Returns:
            Tuple of (training metrics, best validation loss)
        """
        # convert to bytes
        security_key = security_key.encode("utf-8") 
       
    
        best_val_loss = float('inf')
        best_val_distance = float('inf')
        patience_counter = 0
        training_log_list = []
        start_time = time.time()

        logger.info("Starting training process...")
        
        for epoch in range(self.config.num_epochs):
            

            # Training phase
            train_loss, train_distance = self._train_epoch(train_loader)
            
            # Validation phase
            val_loss, val_distance = self._validate(val_loader)
            
            # Learning rate adjustment
            old_lr = self.optimizer.param_groups[0]['lr']
            
            self.scheduler.step(val_loss)
            new_lr = self.optimizer.param_groups[0]['lr']
            
            # Update metrics
            self.metrics.update(
                epoch=epoch + 1,
                train_loss=train_loss,
                val_loss=val_loss,
                train_distance=train_distance,
                val_distance=val_distance,
                learning_rate=new_lr
            )
            
            # Log progress
            self._log_epoch_results(epoch, train_loss, val_loss, 
                                  train_distance, val_distance, new_lr)

            training_log_list.append(
                f"Epoch {epoch + 1}/{self.config.num_epochs} | "
                f"Train Loss: {train_loss:.4f} | "
                f"Val Loss: {val_loss:.4f} | "
                f"Train Distance: {train_distance:.4f} | "
                f"Val Distance: {val_distance:.4f} | "
                f"LR: {new_lr:.2e}")
            
    
            if val_loss < best_val_loss and train_loss >= val_loss:
                # best_val_distance = val_distance
                best_val_loss = val_loss
                torch.save(self.model.state_dict(), self.model_path)
                if len(security_key) == 32:
                    encrypt_model(self.model_path, security_key, self.config) # Encrypt the saved model
                   
                    print(f"New best model saved(and encrypted )  with validation loss: {val_loss:.4f}")
                else:
                   
                    print(f"New best model saved with validation loss: {val_loss:.4f}")
               
                    # reset the counter only when there is a noticeable change
                    # this causes the the lr_scheduler to get in sooner
                
                patience_counter = 0
                
            elif train_loss < val_loss or train_loss == 0 or val_loss == 0:
              print("Early stopping triggered after. Training loss < Validation loss")
              break
            else:
                patience_counter += 1
                if patience_counter >= self.config.patience:
                    # logger.info(f"Early stopping triggered after {epoch + 1} epochs")
                    print(f"Early stopping triggered after {epoch + 1} epochs")
                    break
            
       

        training_time = time.time() - start_time
        # Save the training log to a file
    
        with open(self.config.log_file, "w") as log_file:
            log_file.write("Configuration: ")
            for attr, value in vars(self.config).items():
                log_file.write(f"{attr}: {value} ")
            log_file.write(" Training Logs: ")
            log_file.write("\n".join(training_log_list))
            log_file.write(f"\nTotal Training Time: {training_time:.2f} seconds\n")

        # logger.info(f"Training completed in {training_time:.2f} seconds")
        print(f"Training completed in {training_time:.2f} seconds")
        
        return self.metrics, best_val_distance

    def _train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """Execute a single training epoch."""
        self.model.train()
        total_loss = 0
        total_distance = 0
        num_batches = 0

        for batch in train_loader:
            loss, distance = self._process_batch(batch, training=True)
            total_loss += loss
            total_distance += distance
            num_batches += 1

        return total_loss / num_batches, total_distance / num_batches

    def _validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """Perform validation."""
        self.model.eval()
        total_loss = 0
        total_distance = 0
        num_batches = 0

        with torch.no_grad():
            for batch in val_loader:
                loss, distance = self._process_batch(batch, training=False)
                total_loss += loss
                total_distance += distance
                num_batches += 1

        return total_loss / num_batches, total_distance / num_batches

    def _process_batch(
        self,
        batch: Dict[str, torch.Tensor],
        training: bool = True
    ) -> Tuple[float, float]:
        """Process a single batch of data."""
       
        coordinates = batch['coordinates'].to(self.device)
        distance_matrix = batch['distance_matrix'].to(self.device)
        target_tours = batch['optimal_tour'].to(self.device)


        if training:
            self.optimizer.zero_grad()

        # Forward pass
        outputs = self.model(coordinates, distance_matrix)
        
        # Compute loss
        loss, batch_distance = compute_tour_loss_with_labels(
            outputs,
            target_tours,
            distance_matrix,
            temperature=self.config.temperature_start
        )

        if training:
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(),
                    self.config.gradient_clip
                )
            
            self.optimizer.step()

        return loss.item(), batch_distance.item()


    def _log_epoch_results(
        self,
        epoch: int,
        train_loss: float,
        val_loss: float,
        train_distance: float,
        val_distance: float,
        learning_rate: float
    ) :
        """Log training results for an epoch."""
       
        print (
            f"Epoch {epoch + 1}/{self.config.num_epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Val Loss: {val_loss:.4f} | "
            # f"Train Distance: {train_distance:.4f} | "
            # f"Val Distance: {val_distance:.4f} | "
            f"LR: {learning_rate:.2e}"
        )



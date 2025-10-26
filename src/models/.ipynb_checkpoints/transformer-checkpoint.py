"""
Transformer-based Neural Network Model for Solving TSP

This module implements a transformer architecture specifically designed for the 
Traveling Salesman Problem, using attention mechanisms to learn optimal tour patterns.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class TSPTransformer(nn.Module):
    """
    A transformer model for solving the Traveling Salesman Problem.
    
    The model uses a combination of coordinate embeddings, distance information,
    and positional encodings to learn optimal tour patterns through self-attention
    mechanisms.
    
    Args:
        num_cities (int): Number of cities in the TSP instance
        d_model (int, optional): Dimension of the model. Defaults to 256
        nhead (int, optional): Number of attention heads. Defaults to 8
        num_layers (int, optional): Number of transformer layers. Defaults to 4
        dropout (float, optional): Dropout rate. Defaults to 0.1
    """
    
    def __init__(self, num_cities, d_model=256, nhead=8, num_layers=4, dropout=0.1):
        super(TSPTransformer, self).__init__()
        self.num_cities = num_cities
        self.d_model = d_model
        
        # Coordinate embedding network
        self.coord_embedder = nn.Sequential(
            nn.Linear(2, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model)
        )
        
        # Distance embedding network
        self.distance_embedder = nn.Sequential(
            nn.Linear(1, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model)
        )
        
        # Position encoding
        self.register_buffer(
            'position_encoding',
            self._generate_position_encoding(num_cities, d_model)
        )
        
        # Transformer layers
        self.transformer_layers = nn.ModuleList([
            nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=4*d_model,
                dropout=dropout,
                batch_first=True,
                norm_first=True
            ) for _ in range(num_layers)
        ])
        
        # Output network
        self.output_net = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1)
        )
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize network weights using Xavier initialization."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight, gain=0.01)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    
    def _generate_position_encoding(self, max_len, d_model):
        """Generate sinusoidal position encodings."""
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(position * div_term)
        pe[0, :, 1::2] = torch.cos(position * div_term)
        return pe
    
    def forward(self, coordinates, distance_matrix):
        """
        Forward pass of the model.
        
        Args:
            coordinates: Tensor of city coordinates (batch_size, num_cities, 2)
            distance_matrix: Tensor of pairwise distances (batch_size, num_cities, num_cities)
            
        Returns:
            Tensor of city scores (batch_size, num_cities)
        """
        batch_size = coordinates.shape[0]
        
        # Process coordinates
        coord_features = self.coord_embedder(coordinates)

         # 2. Process distances with better normalization
        normalized_distances = (distance_matrix - distance_matrix.mean()) / (distance_matrix.std() + 1e-8)
        #distance_features = self.distance_embedder(distance_matrix)
        distance_features = self.distance_embedder(normalized_distances.unsqueeze(-1))
        
        # 3. Combine features with position encoding
        x = coord_features + distance_features.mean(dim=2) + self.position_encoding
        
        # 4. Apply transformer layers with gradient checkpointing
        for layer in self.transformer_layers:
            if self.training:
                x = torch.utils.checkpoint.checkpoint(layer, x,use_reentrant=False)
            else:
                x = layer(x)
        
        # 5. Generate scores
        scores = self.output_net(x).squeeze(-1)
        
                
        return scores
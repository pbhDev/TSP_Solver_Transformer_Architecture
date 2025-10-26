"""
Custom Neural Network Layers for TSP Solving

This module provides specialized layer implementations designed for processing
city coordinates and distance information in the context of TSP solving.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class DistanceAwareAttention(nn.Module):
    """
    Attention layer that incorporates distance information into the attention mechanism.
    This layer helps the model learn relationships between cities based on their spatial proximity.
    """
    
    def __init__(self, d_model, nhead, dropout=0.1):
        super(DistanceAwareAttention, self).__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.dropout = dropout
        
        self.scaling = float(d_model // nhead) ** -0.5
        
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        
        self.dist_proj = nn.Sequential(
            nn.Linear(1, d_model // 4),
            nn.ReLU(),
            nn.Linear(d_model // 4, nhead)
        )
        
        self.out_proj = nn.Linear(d_model, d_model)
        
    def forward(self, x, distance_matrix):
        """
        Forward pass incorporating distance information into attention weights.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            distance_matrix: Distance matrix of shape (batch_size, seq_len, seq_len)
        """
        batch_size, seq_len, _ = x.shape
        
        # Project queries, keys, and values
        q = self.q_proj(x).view(batch_size, seq_len, self.nhead, -1).transpose(1, 2)
        k = self.k_proj(x).view(batch_size, seq_len, self.nhead, -1).transpose(1, 2)
        v = self.v_proj(x).view(batch_size, seq_len, self.nhead, -1).transpose(1, 2)
        
        # Compute attention scores
        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scaling
        
        # Incorporate distance information
        dist_weights = self.dist_proj(distance_matrix.unsqueeze(-1))
        dist_weights = dist_weights.permute(0, 3, 1, 2)
        scores = scores + dist_weights
        
        # Apply attention
        attn = F.softmax(scores, dim=-1)
        attn = F.dropout(attn, p=self.dropout, training=self.training)
        
        output = torch.matmul(attn, v)
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
        
        return self.out_proj(output)

class CoordinateEmbedding(nn.Module):
    """
    Specialized embedding layer for city coordinates that preserves spatial relationships.
    This layer processes raw coordinate inputs into a format suitable for the transformer.
    """
    
    def __init__(self, d_model, dropout=0.1):
        super(CoordinateEmbedding, self).__init__()
        
        self.coord_net = nn.Sequential(
            nn.Linear(2, d_model // 2),
            nn.LayerNorm(d_model // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model // 2, d_model),
            nn.LayerNorm(d_model)
        )
        
        self.scale_factor = nn.Parameter(torch.ones(1))
        
    def forward(self, coordinates):
        """
        Process and embed city coordinates.
        
        Args:
            coordinates: Tensor of shape (batch_size, num_cities, 2)
        """
        # Normalize coordinates
        mean = coordinates.mean(dim=1, keepdim=True)
        std = coordinates.std(dim=1, keepdim=True) + 1e-8
        normalized_coords = (coordinates - mean) / std
        
        # Embed coordinates
        embeddings = self.coord_net(normalized_coords)
        return embeddings * self.scale_factor

class TSPDecoderLayer(nn.Module):
    """
    Custom decoder layer for TSP processing that combines coordinate and distance information.
    This layer helps in generating optimal tour sequences.
    """
    
    def __init__(self, d_model, nhead, dim_feedforward=256, dropout=0.1):
        super(TSPDecoderLayer, self).__init__()
        
        self.distance_attention = DistanceAwareAttention(d_model, nhead, dropout)
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model)
        )
        
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, distance_matrix):
        """
        Process input through the decoder layer.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            distance_matrix: Distance matrix of shape (batch_size, seq_len, seq_len)
        """
        # Distance-aware attention
        dist_attn = self.distance_attention(x, distance_matrix)
        x = self.norm1(x + self.dropout(dist_attn))
        
        # Self-attention
        self_attn, _ = self.self_attn(x, x, x)
        x = self.norm2(x + self.dropout(self_attn))
        
        # Feed-forward
        ff = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff))
        
        return x
"""
Neural Network Models for TSP Solving

This package contains transformer-based neural network architectures designed 
to solve the Traveling Salesman Problem through learning optimal tour patterns.
"""

from .transformer import TSPTransformer

__all__ = ['TSPTransformer']

# Version of the models subpackage
__version__ = '1.0.0'
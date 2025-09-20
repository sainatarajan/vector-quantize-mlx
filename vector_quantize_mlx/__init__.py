"""
Vector Quantize MLX - High-performance vector quantization for Apple's MLX framework.

This library provides efficient implementations of various vector quantization methods
optimized for Apple Silicon through the MLX framework.
"""

from .vector_quantize import VectorQuantize, EuclideanCodebook, CosineSimCodebook
from .finite_scalar_quantization import FSQ, ResidualFSQ, GroupedResidualFSQ

__version__ = "0.1.0"

__all__ = [
    "VectorQuantize",
    "EuclideanCodebook", 
    "CosineSimCodebook",
    "FSQ",
    "ResidualFSQ",
    "GroupedResidualFSQ",
]
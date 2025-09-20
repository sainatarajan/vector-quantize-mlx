"""
Utilities for vector quantization with MLX optimizations.
"""

import mlx.core as mx
import mlx.nn as nn
from typing import Optional, Tuple, Union, Callable
import math


def exists(val):
    """Check if a value exists (is not None)."""
    return val is not None


def default(val, d):
    """Return val if it exists, otherwise return d."""
    return val if exists(val) else d


def identity(x):
    """Identity function."""
    return x


def pack_one(x, pattern):
    """Pack dimensions according to pattern (simplified version)."""
    return x, lambda t: t


def lens_to_mask(lens, max_len):
    """Convert sequence lengths to boolean mask."""
    batch_size = len(lens)
    indices = mx.arange(max_len)[None, :]  # (1, max_len)
    lens = mx.array(lens)[:, None]  # (batch_size, 1)
    return indices < lens  # (batch_size, max_len)


def log(t, eps=1e-20):
    """Safe logarithm with epsilon for numerical stability."""
    return mx.log(mx.maximum(t, eps))


def gumbel_noise(shape, dtype=mx.float32):
    """Generate Gumbel noise for sampling."""
    u = mx.random.uniform(shape=shape, dtype=dtype)
    return -log(-log(u))


def gumbel_sample(logits, temperature=1., stochastic=True, straight_through=False, dim=-1):
    """Gumbel sampling for discrete distributions."""
    if not stochastic:
        return logits.argmax(axis=dim, keepdims=True)
    
    if temperature == 0:
        return logits.argmax(axis=dim, keepdims=True)
    
    gumbel = gumbel_noise(logits.shape, logits.dtype)
    sample = (logits + gumbel) / temperature
    indices = sample.argmax(axis=dim, keepdims=True)
    
    if straight_through:
        # Straight-through estimator
        one_hot = mx.zeros_like(logits)
        one_hot = mx.scatter(one_hot, indices, 1.0, axis=dim)
        return one_hot + logits - mx.stop_gradient(logits)
    
    return indices


def rotate_to(x, target):
    """
    Rotation trick for gradient propagation through VQ layer.
    Based on: https://arxiv.org/abs/2410.06424
    
    Note: SVD is not yet supported on GPU in MLX, so we fall back to 
    standard straight-through estimator for now.
    """
    # TODO: Implement proper rotation trick when SVD is supported on GPU
    # For now, use standard straight-through estimator
    return x + mx.stop_gradient(target - x)


def batched_cdist_l2(x, y):
    """
    Compute L2 distances between all pairs of vectors in x and y.
    
    Args:
        x: Input tensor of shape (..., n, d)
        y: Codebook tensor of shape (..., m, d)
    
    Returns:
        Distance matrix of shape (..., n, m)
    """
    # Expand dimensions for broadcasting
    x_expanded = mx.expand_dims(x, axis=-2)  # (..., n, 1, d)
    y_expanded = mx.expand_dims(y, axis=-3)  # (..., 1, m, d)
    
    # Compute squared L2 distance
    diff = x_expanded - y_expanded  # (..., n, m, d)
    dist_sq = mx.sum(diff * diff, axis=-1)  # (..., n, m)
    
    return dist_sq


def batched_cdist_cosine(x, y, eps=1e-8):
    """
    Compute cosine distances between all pairs of vectors in x and y.
    
    Args:
        x: Input tensor of shape (..., n, d)
        y: Codebook tensor of shape (..., m, d)
        eps: Small value for numerical stability
    
    Returns:
        Distance matrix of shape (..., n, m) (1 - cosine_similarity)
    """
    # Normalize vectors
    x_norm = x / (mx.linalg.norm(x, axis=-1, keepdims=True) + eps)
    y_norm = y / (mx.linalg.norm(y, axis=-1, keepdims=True) + eps)
    
    # Compute cosine similarity
    x_expanded = mx.expand_dims(x_norm, axis=-2)  # (..., n, 1, d)
    y_expanded = mx.expand_dims(y_norm, axis=-3)  # (..., 1, m, d)
    
    cosine_sim = mx.sum(x_expanded * y_expanded, axis=-1)  # (..., n, m)
    
    # Return cosine distance (1 - similarity)
    return 1.0 - cosine_sim


def kmeans_init_mlx(data, num_clusters, use_cosine_sim=False, num_iters=10):
    """
    K-means initialization for codebook using MLX operations.
    
    Args:
        data: Input data tensor of shape (batch_size, seq_len, dim) or (total_samples, dim)
        num_clusters: Number of clusters (codebook size)
        use_cosine_sim: Whether to use cosine similarity
        num_iters: Number of k-means iterations
    
    Returns:
        Initialized codebook of shape (num_clusters, dim)
    """
    if data.ndim > 2:
        data = data.reshape(-1, data.shape[-1])
    
    num_samples, dim = data.shape
    
    if num_samples < num_clusters:
        # If we have fewer samples than clusters, pad with random initialization
        indices = mx.random.choice(num_samples, size=(num_clusters,), replace=True)
        centroids = data[indices]
        # Add small random noise to duplicated centroids
        noise = mx.random.normal(centroids.shape) * 0.01
        centroids = centroids + noise
    else:
        # Random initialization
        indices = mx.random.choice(num_samples, size=(num_clusters,), replace=False)
        centroids = data[indices]
    
    # K-means iterations
    for _ in range(num_iters):
        # Compute distances
        if use_cosine_sim:
            distances = batched_cdist_cosine(data[None], centroids[None])[0]
        else:
            distances = batched_cdist_l2(data[None], centroids[None])[0]
        
        # Assign points to nearest centroid
        assignments = mx.argmin(distances, axis=1)
        
        # Update centroids
        new_centroids = []
        for k in range(num_clusters):
            mask = (assignments == k)
            if mx.sum(mask) > 0:
                cluster_points = data[mask]
                if use_cosine_sim:
                    # For cosine similarity, use mean and normalize
                    new_centroid = mx.mean(cluster_points, axis=0)
                    new_centroid = new_centroid / (mx.linalg.norm(new_centroid) + 1e-8)
                else:
                    new_centroid = mx.mean(cluster_points, axis=0)
            else:
                # If no points assigned, keep old centroid
                new_centroid = centroids[k]
            new_centroids.append(new_centroid)
        
        centroids = mx.stack(new_centroids)
    
    return centroids


def ema_update_mlx(old_embed, new_embed, decay, eps=1e-5):
    """
    Exponential moving average update for codebook embeddings.
    
    Args:
        old_embed: Old embedding tensor
        new_embed: New embedding tensor  
        decay: EMA decay factor
        eps: Small value for numerical stability
    
    Returns:
        Updated embedding tensor
    """
    return decay * old_embed + (1 - decay) * new_embed


class Sequential(nn.Module):
    """Sequential container for MLX modules."""
    
    def __init__(self, *modules):
        super().__init__()
        self.modules_list = [m for m in modules if m is not None]
    
    def __call__(self, x):
        for module in self.modules_list:
            x = module(x)
        return x
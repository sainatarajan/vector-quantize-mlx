"""
Core VectorQuantize implementation with MLX optimizations.
Based on the lucidrains/vector-quantize-pytorch implementation.
"""

import mlx.core as mx
import mlx.nn as nn
from typing import Optional, Tuple, Union, Callable
import math

from .utils import (
    exists, default, identity, pack_one, lens_to_mask, 
    rotate_to, batched_cdist_l2, batched_cdist_cosine,
    kmeans_init_mlx, ema_update_mlx, Sequential
)


class EuclideanCodebook(nn.Module):
    """Euclidean distance-based codebook for vector quantization."""
    
    def __init__(
        self,
        dim: int,
        codebook_size: int,
        num_codebooks: int = 1,
        kmeans_init: bool = False,
        kmeans_iters: int = 10,
        decay: float = 0.8,
        eps: float = 1e-5,
        threshold_ema_dead_code: float = 0.0,
        learnable_codebook: bool = False,
        sample_codebook_temp: float = 1.0,
        gumbel_sample: Optional[Callable] = None,
        ema_update: bool = True,
        manual_ema_update: bool = False,
        affine_param: bool = False,
        sync_affine_param: bool = False,
        affine_param_batch_decay: float = 0.99,
        affine_param_codebook_decay: float = 0.9,
        **kwargs
    ):
        super().__init__()
        
        self.decay = decay
        self.eps = eps
        self.threshold_ema_dead_code = threshold_ema_dead_code
        self.learnable_codebook = learnable_codebook
        self.sample_codebook_temp = sample_codebook_temp
        self.gumbel_sample = gumbel_sample
        self.ema_update = ema_update
        self.manual_ema_update = manual_ema_update
        
        self.num_codebooks = num_codebooks
        self.codebook_size = codebook_size
        self.dim = dim
        
        # Initialize codebook embeddings
        embed = mx.random.normal((num_codebooks, codebook_size, dim)) * 0.02
        self.embed = embed
        self.learnable_codebook = learnable_codebook
        
        # For EMA updates
        if ema_update and not learnable_codebook:
            self.cluster_size = mx.zeros((num_codebooks, codebook_size))
            self.embed_avg = mx.zeros((num_codebooks, codebook_size, dim))
        
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self._initted = mx.array(False)
        
        # Affine parameters (not implemented in this version)
        self.affine_param = affine_param
        if affine_param:
            raise NotImplementedError("Affine parameters not implemented yet")
    
    def transform_input(self, x):
        """Transform input for Euclidean distance computation (identity)."""
        return x
    
    def expire_codes_(self, x):
        """Expire dead codes and replace with random samples."""
        if self.threshold_ema_dead_code == 0:
            return
        
        if not hasattr(self, 'cluster_size'):
            return
        
        # Find dead codes
        expired_codes = self.cluster_size < self.threshold_ema_dead_code
        
        if not mx.any(expired_codes):
            return
        
        # Replace dead codes with random samples from input
        x_flat = x.reshape(-1, x.shape[-1])
        
        for codebook_idx in range(self.num_codebooks):
            expired_mask = expired_codes[codebook_idx]
            num_expired = mx.sum(expired_mask)
            
            if num_expired > 0:
                # Sample random vectors from input
                if len(x_flat) >= num_expired:
                    indices = mx.random.choice(len(x_flat), size=(num_expired,), replace=False)
                    new_codes = x_flat[indices]
                else:
                    # If not enough samples, sample with replacement
                    indices = mx.random.choice(len(x_flat), size=(num_expired,), replace=True)
                    new_codes = x_flat[indices]
                
                # Update embeddings for expired codes
                if self.learnable_codebook:
                    # For learnable codebook, direct assignment
                    expired_indices = mx.where(expired_mask)[0]
                    for i, idx in enumerate(expired_indices):
                        self.embed[codebook_idx, idx] = new_codes[i]
                else:
                    # For EMA codebook, reset statistics
                    expired_indices = mx.where(expired_mask)[0]
                    for i, idx in enumerate(expired_indices):
                        self.embed = mx.array(self.embed)  # Convert to regular array if needed
                        embed_data = self.embed.tolist()
                        embed_data[codebook_idx][idx] = new_codes[i].tolist()
                        self.embed = mx.array(embed_data)
                        
                        if hasattr(self, 'cluster_size'):
                            cluster_size_data = self.cluster_size.tolist()
                            cluster_size_data[codebook_idx][idx] = 1.0
                            self.cluster_size = mx.array(cluster_size_data)
                            
                            embed_avg_data = self.embed_avg.tolist()
                            embed_avg_data[codebook_idx][idx] = new_codes[i].tolist()
                            self.embed_avg = mx.array(embed_avg_data)
    
    def __call__(
        self,
        x,
        sample_codebook_temp: Optional[float] = None,
        mask: Optional[mx.array] = None,
        freeze_codebook: bool = False,
        codebook_transform_fn: Optional[Callable] = None,
        ema_update_weight: Optional[mx.array] = None,
        accum_ema_update: bool = False
    ):
        """
        Forward pass through the codebook.
        
        Args:
            x: Input tensor of shape (num_codebooks, batch_size, seq_len, dim) or (batch_size, seq_len, dim)
            sample_codebook_temp: Temperature for sampling
            mask: Optional mask for variable length sequences
            freeze_codebook: Whether to freeze codebook updates
            codebook_transform_fn: Optional transform function for codebook
            ema_update_weight: Optional weight for EMA updates
            accum_ema_update: Whether to accumulate EMA updates
            
        Returns:
            Tuple of (quantized, indices, distances)
        """
        if x.ndim == 3:
            # Single codebook case: (batch_size, seq_len, dim)
            x = mx.expand_dims(x, axis=0)  # (1, batch_size, seq_len, dim)
        
        num_codebooks, batch_size, seq_len, dim = x.shape
        assert num_codebooks == self.num_codebooks
        
        # Apply codebook transform if provided
        embed = self.embed
        if exists(codebook_transform_fn):
            embed = codebook_transform_fn(embed)
        
        # Flatten spatial dimensions
        x_flat = x.reshape(num_codebooks, -1, dim)  # (num_codebooks, batch_size * seq_len, dim)
        
        # Compute distances
        distances = batched_cdist_l2(x_flat, embed)  # (num_codebooks, batch_size * seq_len, codebook_size)
        
        # Handle mask
        if exists(mask):
            mask_flat = mask.reshape(-1)  # (batch_size * seq_len,)
            mask_value = float('inf')
            # Apply mask to distances - set invalid positions to inf
            mask_expanded = mask_flat[:, None]  # (batch_size * seq_len, 1)
            mask_broadcast = mx.broadcast_to(mask_expanded, (mask_flat.shape[0], self.codebook_size))
            
            # Apply mask to all codebooks
            distances_list = []
            for cb_idx in range(num_codebooks):
                cb_distances = distances[cb_idx]  # (batch_size * seq_len, codebook_size)
                masked_distances = mx.where(
                    mask_broadcast, 
                    cb_distances, 
                    mask_value
                )
                distances_list.append(masked_distances)
            distances = mx.stack(distances_list)
        
        # Find nearest codes
        embed_ind = mx.argmin(distances, axis=-1)  # (num_codebooks, batch_size * seq_len)
        
        # Get quantized values
        quantized_flat = []
        for cb_idx in range(num_codebooks):
            quantized_cb = embed[cb_idx][embed_ind[cb_idx]]  # (batch_size * seq_len, dim)
            quantized_flat.append(quantized_cb)
        
        quantized_flat = mx.stack(quantized_flat)  # (num_codebooks, batch_size * seq_len, dim)
        
        # Reshape back
        quantized = quantized_flat.reshape(num_codebooks, batch_size, seq_len, dim)
        embed_ind = embed_ind.reshape(num_codebooks, batch_size, seq_len)
        
        # EMA updates during training
        if self.training and self.ema_update and not freeze_codebook and not self.learnable_codebook:
            self._ema_update(x_flat, embed_ind.reshape(num_codebooks, -1), mask)
        
        # K-means initialization if needed
        if self.kmeans_init and not self._initted and self.training:
            self._kmeans_init(x_flat[0])  # Use first codebook's data for init
            self._initted = mx.array(True)
        
        return quantized, embed_ind, distances
    
    def _ema_update(self, x, indices, mask=None):
        """Update embeddings using exponential moving average."""
        if not hasattr(self, 'cluster_size'):
            return
        
        num_codebooks, num_samples, dim = x.shape
        
        for cb_idx in range(num_codebooks):
            cb_indices = indices[cb_idx]  # (num_samples,)
            cb_x = x[cb_idx]  # (num_samples, dim)
            
            # Apply mask if provided
            if exists(mask):
                valid_mask = mask.reshape(-1)
                cb_indices = cb_indices[valid_mask]
                cb_x = cb_x[valid_mask]
            
            # Count occurrences of each code
            cluster_size_new = mx.zeros(self.codebook_size)
            embed_sum_new = mx.zeros((self.codebook_size, dim))
            
            for i in range(self.codebook_size):
                mask_i = (cb_indices == i)
                count = mx.sum(mask_i.astype(mx.float32))
                
                if count > 0:
                    # Use array assignment instead of scatter
                    cluster_size_list = cluster_size_new.tolist()
                    cluster_size_list[i] = count.item()
                    cluster_size_new = mx.array(cluster_size_list)
                    
                    # Calculate embed sum using weighted sum instead of indexing
                    # mask_i is shape (num_samples,), cb_x is shape (num_samples, dim)
                    weights = mask_i.astype(mx.float32)[:, None]  # (num_samples, 1)
                    embed_sum = mx.sum(cb_x * weights, axis=0)  # (dim,)
                    embed_sum_list = embed_sum_new.tolist()
                    embed_sum_list[i] = embed_sum.tolist()
                    embed_sum_new = mx.array(embed_sum_list)
            
            # EMA update
            cluster_size_data = self.cluster_size.tolist()
            embed_avg_data = self.embed_avg.tolist()
            embed_data = self.embed.tolist() if isinstance(self.embed, mx.array) else self.embed
            
            # Update cluster sizes
            for i in range(self.codebook_size):
                cluster_size_data[cb_idx][i] = (
                    self.decay * cluster_size_data[cb_idx][i] + 
                    (1 - self.decay) * cluster_size_new[i].item()
                )
                
                # Update embedding averages
                if cluster_size_new[i] > 0:
                    new_avg = embed_sum_new[i] / (cluster_size_new[i] + self.eps)
                    for d in range(dim):
                        embed_avg_data[cb_idx][i][d] = (
                            self.decay * embed_avg_data[cb_idx][i][d] + 
                            (1 - self.decay) * new_avg[d].item()
                        )
                
                # Update embeddings
                if cluster_size_data[cb_idx][i] > self.eps:
                    for d in range(dim):
                        embed_data[cb_idx][i][d] = (
                            embed_avg_data[cb_idx][i][d] / 
                            (cluster_size_data[cb_idx][i] + self.eps)
                        )
            
            self.cluster_size = mx.array(cluster_size_data)
            self.embed_avg = mx.array(embed_avg_data)
            self.embed = mx.array(embed_data)
    
    def _kmeans_init(self, x):
        """Initialize codebook using k-means."""
        # x shape: (num_samples, dim)
        centroids = kmeans_init_mlx(
            x, 
            self.codebook_size, 
            use_cosine_sim=False, 
            num_iters=self.kmeans_iters
        )
        
        # Update all codebooks with the same initialization
        embed_data = self.embed.tolist() if isinstance(self.embed, mx.array) else self.embed
        for cb_idx in range(self.num_codebooks):
            embed_data[cb_idx] = centroids.tolist()
        
        self.embed = mx.array(embed_data)


class CosineSimCodebook(EuclideanCodebook):
    """Cosine similarity-based codebook for vector quantization."""
    
    def transform_input(self, x):
        """Transform input for cosine similarity computation (L2 normalize)."""
        return x / (mx.linalg.norm(x, axis=-1, keepdims=True) + self.eps)
    
    def __call__(
        self,
        x,
        sample_codebook_temp: Optional[float] = None,
        mask: Optional[mx.array] = None,
        freeze_codebook: bool = False,
        codebook_transform_fn: Optional[Callable] = None,
        ema_update_weight: Optional[mx.array] = None,
        accum_ema_update: bool = False
    ):
        """
        Forward pass through the cosine similarity codebook.
        """
        if x.ndim == 3:
            x = mx.expand_dims(x, axis=0)
        
        num_codebooks, batch_size, seq_len, dim = x.shape
        assert num_codebooks == self.num_codebooks
        
        # L2 normalize input
        x = self.transform_input(x)
        
        # L2 normalize codebook
        embed = self.embed
        if exists(codebook_transform_fn):
            embed = codebook_transform_fn(embed)
        
        embed = embed / (mx.linalg.norm(embed, axis=-1, keepdims=True) + self.eps)
        
        # Flatten spatial dimensions
        x_flat = x.reshape(num_codebooks, -1, dim)
        
        # Compute cosine distances
        distances = batched_cdist_cosine(x_flat, embed)
        
        # Handle mask
        if exists(mask):
            mask_flat = mask.reshape(-1)
            mask_value = float('inf')
            for cb_idx in range(num_codebooks):
                distances = mx.where(
                    mask_flat[:, None], 
                    distances[cb_idx], 
                    mask_value
                )
        
        # Find nearest codes
        embed_ind = mx.argmin(distances, axis=-1)
        
        # Get quantized values (use normalized embeddings)
        quantized_flat = []
        for cb_idx in range(num_codebooks):
            quantized_cb = embed[cb_idx][embed_ind[cb_idx]]
            quantized_flat.append(quantized_cb)
        
        quantized_flat = mx.stack(quantized_flat)
        
        # Reshape back
        quantized = quantized_flat.reshape(num_codebooks, batch_size, seq_len, dim)
        embed_ind = embed_ind.reshape(num_codebooks, batch_size, seq_len)
        
        # EMA updates during training
        if self.training and self.ema_update and not freeze_codebook and not self.learnable_codebook:
            self._ema_update(x_flat, embed_ind.reshape(num_codebooks, -1), mask)
        
        # K-means initialization if needed
        if self.kmeans_init and not self._initted and self.training:
            self._kmeans_init(x_flat[0])
            self._initted = mx.array(True)
        
        return quantized, embed_ind, distances
    
    def _kmeans_init(self, x):
        """Initialize codebook using k-means with cosine similarity."""
        centroids = kmeans_init_mlx(
            x, 
            self.codebook_size, 
            use_cosine_sim=True, 
            num_iters=self.kmeans_iters
        )
        
        embed_data = self.embed.tolist() if isinstance(self.embed, mx.array) else self.embed
        for cb_idx in range(self.num_codebooks):
            embed_data[cb_idx] = centroids.tolist()
        
        self.embed = mx.array(embed_data)


class VectorQuantize(nn.Module):
    """
    Vector Quantization module with MLX optimizations.
    
    This is the main interface that matches the PyTorch version's API exactly.
    """
    
    def __init__(
        self,
        dim: int,
        codebook_size: int,
        codebook_dim: Optional[int] = None,
        heads: int = 1,
        separate_codebook_per_head: bool = False,
        decay: float = 0.8,
        eps: float = 1e-5,
        freeze_codebook: bool = False,
        kmeans_init: bool = False,
        kmeans_iters: int = 10,
        sync_kmeans: bool = True,
        use_cosine_sim: bool = False,
        layernorm_after_project_in: bool = False,
        threshold_ema_dead_code: float = 0.0,
        channel_last: bool = True,
        accept_image_fmap: bool = False,
        commitment_weight: float = 1.0,
        commitment_use_cross_entropy_loss: bool = False,
        orthogonal_reg_weight: float = 0.0,
        orthogonal_reg_active_codes_only: bool = False,
        orthogonal_reg_max_codes: Optional[int] = None,
        codebook_diversity_loss_weight: float = 0.0,
        codebook_diversity_temperature: float = 100.0,
        stochastic_sample_codes: bool = False,
        sample_codebook_temp: float = 1.0,
        straight_through: bool = False,
        rotation_trick: bool = True,
        sync_codebook: Optional[bool] = None,
        sync_affine_param: bool = False,
        ema_update: bool = True,
        manual_ema_update: bool = False,
        learnable_codebook: bool = False,
        in_place_codebook_optimizer: Optional[Callable] = None,
        manual_in_place_optimizer_update: bool = False,
        affine_param: bool = False,
        affine_param_batch_decay: float = 0.99,
        affine_param_codebook_decay: float = 0.9,
        sync_update_v: float = 0.0,
        return_zeros_for_masked_padding: bool = True
    ):
        super().__init__()
        
        self.dim = dim
        self.heads = heads
        self.separate_codebook_per_head = separate_codebook_per_head
        
        codebook_dim = default(codebook_dim, dim)
        codebook_input_dim = codebook_dim * heads
        
        requires_projection = codebook_input_dim != dim
        
        self.project_in = Sequential(
            nn.Linear(dim, codebook_input_dim),
            nn.LayerNorm(codebook_input_dim) if layernorm_after_project_in else None
        ) if requires_projection else identity
        
        self.project_out = nn.Linear(codebook_input_dim, dim) if requires_projection else identity
        
        self.has_projections = requires_projection
        self.eps = eps
        
        # Commitment loss
        self.has_commitment_loss = commitment_weight > 0.0
        self.commitment_weight = commitment_weight
        self.commitment_use_cross_entropy_loss = commitment_use_cross_entropy_loss
        
        # Learnable codebook
        self.learnable_codebook = learnable_codebook
        
        # Orthogonal regularization (not implemented)
        self.has_codebook_orthogonal_loss = orthogonal_reg_weight > 0.0
        if self.has_codebook_orthogonal_loss:
            raise NotImplementedError("Orthogonal regularization not implemented yet")
        
        # Codebook diversity loss (not implemented)
        self.has_codebook_diversity_loss = codebook_diversity_loss_weight > 0.0
        if self.has_codebook_diversity_loss:
            raise NotImplementedError("Codebook diversity loss not implemented yet")
        
        # Gradient tricks
        assert not (straight_through and rotation_trick)
        self.rotation_trick = rotation_trick
        self.straight_through = straight_through
        
        # EMA vs learnable
        assert not (ema_update and learnable_codebook), \
            'learnable codebook not compatible with EMA update'
        
        # Sync update
        assert 0 <= sync_update_v <= 1.0
        assert not (sync_update_v > 0.0 and not learnable_codebook), \
            'learnable codebook must be turned on'
        self.sync_update_v = sync_update_v
        
        # Choose codebook class
        codebook_class = EuclideanCodebook if not use_cosine_sim else CosineSimCodebook
        
        # Codebook parameters
        codebook_kwargs = dict(
            dim=codebook_dim,
            num_codebooks=heads if separate_codebook_per_head else 1,
            codebook_size=codebook_size,
            kmeans_init=kmeans_init,
            kmeans_iters=kmeans_iters,
            decay=decay,
            eps=eps,
            threshold_ema_dead_code=threshold_ema_dead_code,
            learnable_codebook=learnable_codebook,
            sample_codebook_temp=sample_codebook_temp,
            ema_update=ema_update,
            manual_ema_update=manual_ema_update
        )
        
        if affine_param:
            raise NotImplementedError("Affine parameters not implemented yet")
        
        self.use_cosine_sim = use_cosine_sim
        self._codebook = codebook_class(**codebook_kwargs)
        
        # Store parameters
        self.codebook_size = codebook_size
        self.accept_image_fmap = accept_image_fmap
        self.channel_last = channel_last
        self.return_zeros_for_masked_padding = return_zeros_for_masked_padding
        self.freeze_codebook = freeze_codebook
    
    @property
    def codebook(self):
        """Get the codebook embeddings."""
        codebook = self._codebook.embed
        
        if self.separate_codebook_per_head:
            return codebook
        
        # Remove the first dimension if single codebook
        return codebook[0] if codebook.shape[0] == 1 else codebook
    
    def set_codebook(self, codes):
        """Set the codebook embeddings via a method instead of property setter."""
        if not self.separate_codebook_per_head and codes.ndim == 2:
            codes = mx.expand_dims(codes, axis=0)
        
        # Convert codes to MLX array if needed
        if not isinstance(codes, mx.array):
            codes = mx.array(codes)
        
        # Directly assign to the embed attribute of the internal codebook
        # This should work because embed is not a property
        self._codebook.embed = codes
    
    def get_codes_from_indices(self, indices):
        """Get code vectors from indices."""
        # Get the full codebook including the codebook dimension
        embed = self._codebook.embed  # Shape: (num_codebooks, codebook_size, dim)
        
        if self.separate_codebook_per_head and self.heads > 1:
            # Multi-head case: indices shape is (batch, seq, heads)
            batch_size, seq_len, num_heads = indices.shape
            codes_list = []
            
            for h in range(num_heads):
                head_indices = indices[:, :, h]  # (batch_size, seq_len)
                head_codes = embed[h][head_indices]  # (batch_size, seq_len, head_dim)
                codes_list.append(head_codes)
            
            codes = mx.concatenate(codes_list, axis=-1)  # (batch_size, seq_len, heads * head_dim)
        else:
            # Single codebook case: indices shape is (batch, seq)
            codes = embed[0][indices]  # (batch_size, seq_len, dim)
        
        if not self.channel_last:
            # Rearrange to channel-first: (batch_size, dim, seq_len)
            codes = mx.transpose(codes, (0, 2, 1))
        
        return codes
    
    def get_output_from_indices(self, indices):
        """Get final output from indices (includes projection)."""
        codes = self.get_codes_from_indices(indices)
        return self.project_out(codes)
    
    def maybe_split_heads_from_input(self, x):
        """Split input for multi-head processing."""
        if self.heads == 1:
            return x
        
        batch_size, seq_len, dim = x.shape
        head_dim = dim // self.heads
        
        if self.separate_codebook_per_head:
            # Reshape to (heads, batch_size, seq_len, head_dim)
            x = x.reshape(batch_size, seq_len, self.heads, head_dim)
            x = mx.transpose(x, (2, 0, 1, 3))
        else:
            # Keep as single batch with concatenated heads
            x = mx.expand_dims(x, axis=0)  # (1, batch_size, seq_len, dim)
        
        return x
    
    def expire_codes_(self, x):
        """Expire dead codes in the codebook."""
        x = self._codebook.transform_input(x)
        x = self.maybe_split_heads_from_input(x)
        self._codebook.expire_codes_(x)
    
    def __call__(
        self,
        x,
        indices: Optional[mx.array] = None,
        mask: Optional[mx.array] = None,
        lens: Optional[mx.array] = None,
        sample_codebook_temp: Optional[float] = None,
        freeze_codebook: Optional[bool] = None,
        return_loss_breakdown: bool = False,
        codebook_transform_fn: Optional[Callable] = None,
        ema_update_weight: Optional[mx.array] = None,
        accum_ema_update: bool = False
    ):
        """
        Forward pass through vector quantization.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, dim) or (batch_size, dim, seq_len)
            indices: If provided, use these indices instead of computing them
            mask: Optional mask for variable length sequences
            lens: Optional sequence lengths (alternative to mask)
            sample_codebook_temp: Temperature for sampling
            freeze_codebook: Whether to freeze codebook updates
            return_loss_breakdown: Whether to return detailed loss breakdown
            codebook_transform_fn: Optional transform function for codebook
            ema_update_weight: Optional weight for EMA updates
            accum_ema_update: Whether to accumulate EMA updates
            
        Returns:
            Tuple of (quantized, indices, commit_loss) or detailed breakdown if requested
        """
        orig_input = x
        
        # Handle masking
        assert not (exists(mask) and exists(lens))
        if exists(lens):
            mask = lens_to_mask(lens, x.shape[1])
        
        # Handle single vector input
        only_one = x.ndim == 2
        if only_one:
            assert not exists(mask)
            x = mx.expand_dims(x, axis=1)  # (batch_size, 1, dim)
        
        shape = x.shape
        freeze_codebook = default(freeze_codebook, self.freeze_codebook)
        
        # Handle image feature maps
        if self.accept_image_fmap:
            assert not exists(mask)
            height, width = x.shape[-2:]
            x = x.reshape(x.shape[0], height * width, x.shape[1])  # (batch, h*w, channels)
        
        # Handle channel-first format
        need_transpose = not self.channel_last and not self.accept_image_fmap
        if need_transpose:
            x = mx.transpose(x, (0, 2, 1))  # (batch_size, seq_len, dim)
        
        # Project input
        x = self.project_in(x)
        
        # Split heads
        x = self.maybe_split_heads_from_input(x)
        
        # Transform input (L2 norm for cosine sim)
        x = self._codebook.transform_input(x)
        
        # Codebook forward
        codebook_forward_kwargs = dict(
            sample_codebook_temp=sample_codebook_temp,
            mask=mask,
            freeze_codebook=freeze_codebook,
            codebook_transform_fn=codebook_transform_fn,
            ema_update_weight=ema_update_weight,
            accum_ema_update=accum_ema_update
        )
        
        # Get quantized representation
        if exists(indices):
            # Use provided indices
            quantized = self.get_codes_from_indices(indices)
            embed_ind = indices
            distances = None
        else:
            # Compute quantization
            quantized, embed_ind, distances = self._codebook(x, **codebook_forward_kwargs)
        
        # Compute commitment loss
        commit_loss = mx.array([0.0])  # Match PyTorch shape [1]
        
        if self.training and self.has_commitment_loss and not exists(indices):
            if self.commitment_use_cross_entropy_loss:
                # Cross-entropy commitment loss (not implemented)
                raise NotImplementedError("Cross-entropy commitment loss not implemented yet")
            else:
                # MSE commitment loss
                if exists(mask):
                    # Apply mask to loss computation
                    loss_mask = mask
                    if x.ndim == 4:  # Multi-head case
                        num_heads = x.shape[0]
                        loss_mask = mx.broadcast_to(
                            mask[None, :, :, None], 
                            (num_heads, mask.shape[0], mask.shape[1], x.shape[-1])
                        )
                    
                    mse_loss = (quantized - mx.stop_gradient(x)) ** 2
                    mse_loss = mx.sum(mse_loss * loss_mask[..., None]) / mx.sum(loss_mask)
                else:
                    mse_loss = mx.mean((quantized - mx.stop_gradient(x)) ** 2)
                
                commit_loss = mx.array([self.commitment_weight * mse_loss])  # Ensure shape [1]
        
        # Apply gradient tricks
        if self.training and not exists(indices):
            if self.rotation_trick:
                quantized = rotate_to(x, quantized)
            elif not self.straight_through:
                # Standard straight-through estimator
                quantized = x + mx.stop_gradient(quantized - x)
            
            if self.sync_update_v > 0.0:
                # Synchronous update rule
                quantized = quantized + self.sync_update_v * (quantized - mx.stop_gradient(quantized))
        
        # Reshape quantized back to input format
        if self.separate_codebook_per_head and self.heads > 1:
            # Multi-head case: (heads, batch, seq, head_dim) -> (batch, seq, heads * head_dim)
            quantized = mx.transpose(quantized, (1, 2, 0, 3))
            quantized = quantized.reshape(quantized.shape[0], quantized.shape[1], -1)
            
            # Also reshape indices
            embed_ind = mx.transpose(embed_ind, (1, 2, 0))  # (batch, seq, heads)
        else:
            # Single codebook case: remove the codebook dimension
            quantized = quantized[0]  # (batch, seq, dim)
            embed_ind = embed_ind[0]  # (batch, seq)
        
        # Project output
        quantized = self.project_out(quantized)
        
        # Handle masking in output
        if exists(mask) and self.return_zeros_for_masked_padding:
            quantized = quantized * mask[..., None]
        
        # Restore original format
        if need_transpose:
            quantized = mx.transpose(quantized, (0, 2, 1))
        
        if self.accept_image_fmap:
            quantized = quantized.reshape(shape[0], shape[1], height, width)
        
        if only_one:
            quantized = quantized[:, 0]  # Remove the sequence dimension
            if embed_ind.ndim > 1:
                embed_ind = embed_ind[:, 0]
        
        if return_loss_breakdown:
            # Return detailed loss breakdown (not fully implemented)
            return quantized, embed_ind, commit_loss, {}
        
        return quantized, embed_ind, commit_loss
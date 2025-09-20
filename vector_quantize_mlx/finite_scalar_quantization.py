"""
Finite Scalar Quantization (FSQ) implementation with MLX optimizations.
Based on the lucidrains/vector-quantize-pytorch implementation.
"""

import mlx.core as mx
import mlx.nn as nn
from typing import Optional, List, Tuple, Union
import math

from .utils import exists, default, identity


def round_ste(z):
    """Round with straight-through estimator."""
    return z + mx.stop_gradient(mx.round(z) - z)

def floor_ste(z):
    """Floor with straight-through estimator.""" 
    return z + mx.stop_gradient(mx.floor(z) - z)


class FSQ(nn.Module):
    """
    Finite Scalar Quantization (FSQ) module.
    
    FSQ quantizes each dimension of the input independently to a finite set of levels.
    This is simpler than VQ as it doesn't require a codebook or training dynamics.
    """
    
    def __init__(
        self,
        levels: Union[List[int], Tuple[int, ...]],
        dim: Optional[int] = None,
        num_codebooks: int = 1,
        keep_num_codebooks_dim: Optional[bool] = None,
        scale: Optional[float] = None,
        allowed_dtypes: Tuple = (mx.float32,),  # MLX doesn't have as many dtypes
        channel_first: bool = False,
        projection_has_bias: bool = True,
        return_indices: bool = True,
        force_quantization_f32: bool = True,
        preserve_symmetry: bool = False,
        noise_dropout: float = 0.0,
    ):
        super().__init__()
        
        if isinstance(levels, tuple):
            levels = list(levels)
        
        self._levels = mx.array(levels, dtype=mx.int32)
        
        # Compute basis using cumulative product like lucidrains
        basis_list = [1] + levels[:-1]
        self._basis = mx.array([math.prod(basis_list[:i+1]) for i in range(len(basis_list))], dtype=mx.int32)
        
        self.scale = scale
        self.preserve_symmetry = preserve_symmetry
        self.noise_dropout = noise_dropout
        
        codebook_dim = len(levels)
        self.codebook_dim = codebook_dim
        
        effective_codebook_dim = codebook_dim * num_codebooks
        self.num_codebooks = num_codebooks
        self.effective_codebook_dim = effective_codebook_dim
        
        keep_num_codebooks_dim = default(keep_num_codebooks_dim, num_codebooks > 1)
        assert not (num_codebooks > 1 and not keep_num_codebooks_dim)
        self.keep_num_codebooks_dim = keep_num_codebooks_dim
        
        self.dim = default(dim, len(levels) * num_codebooks)
        self.channel_first = channel_first
        
        has_projections = self.dim != effective_codebook_dim
        self.project_in = nn.Linear(self.dim, effective_codebook_dim, bias=projection_has_bias) if has_projections else identity
        self.project_out = nn.Linear(effective_codebook_dim, self.dim, bias=projection_has_bias) if has_projections else identity
        self.has_projections = has_projections
        
        self.codebook_size = int(mx.prod(self._levels).item())
        
        # Build implicit codebook if return_indices is True (like lucidrains)
        if return_indices:
            implicit_codebook = self._indices_to_codes(mx.arange(self.codebook_size))
            self.implicit_codebook = implicit_codebook
        
        self.return_indices = return_indices
        self.force_quantization_f32 = force_quantization_f32
    
    
    def bound(self, z, eps=1e-3):
        """Bound `z`, an array of shape (..., d). Matches lucidrains implementation."""
        half_l = (self._levels.astype(mx.float32) - 1) * (1 + eps) / 2
        offset = mx.where(self._levels % 2 == 0, 0.5, 0.0)
        shift = mx.arctanh(offset / half_l)
        bounded_z = mx.tanh(z + shift) * half_l - offset
        half_width = self._levels.astype(mx.float32) // 2
        return round_ste(bounded_z) / half_width
    
    def symmetry_preserving_bound(self, z):
        """QL(x) = 2 / (L - 1) * [(L - 1) * (tanh(x) + 1) / 2 + 0.5] - 1"""
        levels_minus_1 = (self._levels.astype(mx.float32) - 1)
        scale = 2.0 / levels_minus_1
        bracket = (levels_minus_1 * (mx.tanh(z) + 1) / 2.0) + 0.5
        bracket = floor_ste(bracket)
        return scale * bracket - 1.0
    
    def quantize(self, z):
        """Quantize the input tensor. Matches lucidrains implementation."""
        bound_fn = self.symmetry_preserving_bound if self.preserve_symmetry else self.bound
        bounded_z = bound_fn(z)
        
        # Handle noise dropout during training
        if self.training and self.noise_dropout > 0.0:
            offset_mask = mx.random.bernoulli(self.noise_dropout, bounded_z.shape)
            offset = mx.random.uniform(-0.5, 0.5, bounded_z.shape)
            bounded_z = mx.where(offset_mask, bounded_z + offset, bounded_z)
        
        return bounded_z
    
    def _scale_and_shift(self, zhat_normalized):
        """Scale and shift quantized values to indices range."""
        if self.preserve_symmetry:
            return (zhat_normalized + 1.0) / (2.0 / (self._levels.astype(mx.float32) - 1))
        
        half_width = self._levels.astype(mx.float32) // 2
        return (zhat_normalized * half_width) + half_width
    
    def _scale_and_shift_inverse(self, zhat):
        """Inverse of scale and shift - convert indices to quantized values."""
        if self.preserve_symmetry:
            return zhat * (2.0 / (self._levels.astype(mx.float32) - 1)) - 1.0
        
        half_width = self._levels.astype(mx.float32) // 2
        return (zhat - half_width) / half_width
    
    def indices_to_level_indices(self, indices):
        """Converts indices to indices at each level, perhaps needed for a transformer with factorized embeddings"""
        # Add dimension for broadcasting
        indices = mx.expand_dims(indices, axis=-1)
        codes_non_centered = (indices // self._basis) % self._levels
        return codes_non_centered
    
    def _indices_to_codes(self, indices):
        """Convert flat indices to code vectors. Matches lucidrains implementation."""
        level_indices = self.indices_to_level_indices(indices)
        codes = self._scale_and_shift_inverse(level_indices)
        return codes
    
    def codes_to_indices(self, zhat):
        """Converts a `code` to an index in the codebook. Matches lucidrains implementation."""
        assert zhat.shape[-1] == self.codebook_dim
        zhat = self._scale_and_shift(zhat)
        return mx.round(mx.sum(zhat * self._basis.astype(mx.float32), axis=-1)).astype(mx.int32)
    
    def __call__(self, z, return_indices=None):
        """
        Forward pass through FSQ.
        
        Args:
            z: Input tensor of shape (..., dim)
            return_indices: Whether to return indices (overrides self.return_indices)
            
        Returns:
            If return_indices is True: (quantized, indices)
            Otherwise: quantized
        """
        return_indices = default(return_indices, self.return_indices)
        
        # Handle channel-first format
        if self.channel_first:
            z = mx.transpose(z, (0, 2, 1))  # (batch, channels, seq) -> (batch, seq, channels)
        
        # Project input
        z = self.project_in(z)
        
        # Reshape for multi-codebook case
        if self.num_codebooks > 1:
            z = z.reshape(*z.shape[:-1], self.num_codebooks, self.codebook_dim)
        
        # Add noise dropout during training
        if self.training and self.noise_dropout > 0:
            noise = mx.random.normal(z.shape) * self.noise_dropout
            z = z + noise
        
        # Quantize
        quantized = self.quantize(z)
        
        # Compute indices if needed
        indices = None
        if return_indices:
            if self.num_codebooks > 1:
                # Handle multi-codebook case
                indices_list = []
                for cb_idx in range(self.num_codebooks):
                    cb_codes = quantized[..., cb_idx, :]
                    cb_indices = self.codes_to_indices(cb_codes)
                    indices_list.append(cb_indices)
                indices = mx.stack(indices_list, axis=-1)
            else:
                indices = self.codes_to_indices(quantized)
        
        # Reshape back if multi-codebook
        if self.num_codebooks > 1 and not self.keep_num_codebooks_dim:
            quantized = quantized.reshape(*quantized.shape[:-2], -1)
        
        # Project output
        quantized = self.project_out(quantized)
        
        # Handle channel-first format
        if self.channel_first:
            quantized = mx.transpose(quantized, (0, 2, 1))  # Back to (batch, channels, seq)
        
        if return_indices:
            return quantized, indices
        else:
            return quantized
    
    def get_codes_from_indices(self, indices):
        """Get code vectors from indices."""
        if self.num_codebooks > 1 and indices.ndim > 1 and indices.shape[-1] == self.num_codebooks:
            # Multi-codebook case
            codes_list = []
            for cb_idx in range(self.num_codebooks):
                cb_indices = indices[..., cb_idx]
                cb_codes = self._indices_to_codes(cb_indices)
                codes_list.append(cb_codes)
            codes = mx.stack(codes_list, axis=-2)  # (..., num_codebooks, codebook_dim)
            
            if not self.keep_num_codebooks_dim:
                codes = codes.reshape(*codes.shape[:-2], -1)
        else:
            # Single codebook case
            codes = self._indices_to_codes(indices)
        
        # Project output
        codes = self.project_out(codes)
        
        return codes
    
    @property  
    def levels(self):
        """Get the quantization levels."""
        return self._levels.tolist()
    
    @property
    def codebook(self):
        """Get the implicit codebook."""
        if self.num_codebooks == 1:
            return self.implicit_codebook
        else:
            # For multi-codebook, return repeated codebook
            return mx.broadcast_to(
                self.implicit_codebook[None, ...], 
                (self.num_codebooks, *self.implicit_codebook.shape)
            )


class GroupedResidualFSQ(nn.Module):
    """Grouped Residual FSQ for hierarchical quantization."""
    
    def __init__(
        self,
        *,
        dim,
        levels: List[int],
        num_quantizers,
        groups = 1,
        **kwargs
    ):
        super().__init__()
        
        self.num_quantizers = num_quantizers
        self.groups = groups
        self.dim = dim
        
        assert (dim % groups) == 0
        dim_per_group = dim // groups
        
        self.quantizers = []
        for _ in range(num_quantizers):
            quantizer = FSQ(
                levels=levels,
                dim=dim_per_group,
                **kwargs
            )
            self.quantizers.append(quantizer)
    
    def __call__(self, x, return_all_codes=False):
        """
        Forward pass through grouped residual FSQ.
        
        Args:
            x: Input tensor
            return_all_codes: Whether to return codes from all quantizers
            
        Returns:
            (quantized, indices, commit_loss) or with all_codes if return_all_codes=True
        """
        batch_size, seq_len, dim = x.shape
        
        # Split into groups
        if self.groups > 1:
            x = x.reshape(batch_size, seq_len, self.groups, -1)
        
        quantized = mx.zeros_like(x)
        all_indices = []
        all_codes = [] if return_all_codes else None
        
        residual = x
        
        for quantizer in self.quantizers:
            if self.groups > 1:
                # Process each group separately
                group_quantized = []
                group_indices = []
                
                for g in range(self.groups):
                    group_residual = residual[:, :, g, :]
                    group_q, group_idx = quantizer(group_residual, return_indices=True)
                    group_quantized.append(group_q)
                    group_indices.append(group_idx)
                
                q = mx.stack(group_quantized, axis=2)
                indices = mx.stack(group_indices, axis=2)
            else:
                q, indices = quantizer(residual, return_indices=True)
            
            quantized = quantized + q
            residual = residual - q
            
            all_indices.append(indices)
            if return_all_codes:
                all_codes.append(q)
        
        # Reshape back
        if self.groups > 1:
            quantized = quantized.reshape(batch_size, seq_len, dim)
            all_indices = [idx.reshape(batch_size, seq_len, -1) for idx in all_indices]
        
        # Stack indices
        indices = mx.stack(all_indices, axis=-1)  # (..., num_quantizers)
        
        # Commitment loss (simple MSE between input and quantized)
        commit_loss = mx.mean((x - quantized) ** 2)
        
        if return_all_codes:
            if self.groups > 1:
                all_codes = [code.reshape(batch_size, seq_len, dim) for code in all_codes]
            all_codes = mx.stack(all_codes)
            return quantized, indices, commit_loss, all_codes
        
        return quantized, indices, commit_loss


class ResidualFSQ(nn.Module):
    """Residual FSQ for hierarchical quantization (simplified version of GroupedResidualFSQ)."""
    
    def __init__(
        self,
        *,
        dim,
        levels: List[int], 
        num_quantizers,
        **kwargs
    ):
        super().__init__()
        
        self.grouped_residual_fsq = GroupedResidualFSQ(
            dim=dim,
            levels=levels,
            num_quantizers=num_quantizers,
            groups=1,
            **kwargs
        )
    
    def __call__(self, x, return_all_codes=False):
        return self.grouped_residual_fsq(x, return_all_codes=return_all_codes)
"""
Tests for the core VectorQuantize functionality.
"""

import mlx.core as mx
import pytest
import sys
import os

# Add the parent directory to path to import vector_quantize_mlx
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vector_quantize_mlx import VectorQuantize


class TestVectorQuantize:
    """Test cases for VectorQuantize module."""
    
    def test_basic_initialization(self):
        """Test basic VectorQuantize initialization."""
        vq = VectorQuantize(
            dim=256,
            codebook_size=512,
            decay=0.8,
            commitment_weight=1.0
        )
        
        assert vq.dim == 256
        assert vq.codebook_size == 512
        assert vq._codebook.decay == 0.8
        assert vq.commitment_weight == 1.0
    
    def test_forward_pass_basic(self):
        """Test basic forward pass functionality."""
        vq = VectorQuantize(
            dim=64,
            codebook_size=128,
            decay=0.8,
            commitment_weight=1.0
        )
        
        # Test input
        x = mx.random.normal((2, 10, 64))  # (batch, seq, dim)
        
        # Forward pass
        quantized, indices, commit_loss = vq(x)
        
        # Check shapes
        assert quantized.shape == x.shape
        assert indices.shape == (2, 10)
        assert commit_loss.shape == ()
        
        # Check types
        assert isinstance(quantized, mx.array)
        assert isinstance(indices, mx.array)
        assert isinstance(commit_loss, mx.array)
    
    def test_single_vector_input(self):
        """Test with single vector input (2D)."""
        vq = VectorQuantize(
            dim=32,
            codebook_size=64
        )
        
        # Single vector input
        x = mx.random.normal((4, 32))  # (batch, dim)
        
        quantized, indices, commit_loss = vq(x)
        
        # Should maintain batch dimension but remove sequence dimension
        assert quantized.shape == (4, 32)
        assert indices.shape == (4,)
    
    def test_cosine_similarity(self):
        """Test cosine similarity codebook."""
        vq = VectorQuantize(
            dim=64,
            codebook_size=128,
            use_cosine_sim=True
        )
        
        x = mx.random.normal((2, 8, 64))
        quantized, indices, commit_loss = vq(x)
        
        assert quantized.shape == x.shape
        assert indices.shape == (2, 8)
    
    def test_multi_head(self):
        """Test multi-head configuration."""
        vq = VectorQuantize(
            dim=128,
            codebook_size=256,
            heads=4,
            separate_codebook_per_head=True
        )
        
        x = mx.random.normal((2, 6, 128))
        quantized, indices, commit_loss = vq(x)
        
        assert quantized.shape == x.shape
        assert indices.shape == (2, 6, 4)  # One index per head
    
    def test_channel_first_format(self):
        """Test channel-first input format."""
        vq = VectorQuantize(
            dim=64,
            codebook_size=128,
            channel_last=False
        )
        
        # Channel-first input: (batch, dim, seq)
        x = mx.random.normal((2, 64, 10))
        quantized, indices, commit_loss = vq(x)
        
        # Output should also be channel-first
        assert quantized.shape == x.shape
        assert indices.shape == (2, 10)
    
    def test_image_feature_map(self):
        """Test with image feature maps."""
        vq = VectorQuantize(
            dim=64,
            codebook_size=256,
            accept_image_fmap=True,
            channel_last=False
        )
        
        # Image feature map: (batch, channels, height, width)
        x = mx.random.normal((2, 64, 8, 8))
        quantized, indices, commit_loss = vq(x)
        
        assert quantized.shape == x.shape
        assert indices.shape == (2, 64)  # Flattened spatial dimensions
    
    def test_masking(self):
        """Test variable length sequence masking."""
        vq = VectorQuantize(
            dim=32,
            codebook_size=64
        )
        
        x = mx.random.normal((2, 10, 32))
        # Create mask: first sequence has length 8, second has length 6
        mask = mx.array([
            [True] * 8 + [False] * 2,
            [True] * 6 + [False] * 4
        ])
        
        quantized, indices, commit_loss = vq(x, mask=mask)
        
        assert quantized.shape == x.shape
        assert indices.shape == (2, 10)
        
        # Masked positions should be zeros
        assert mx.allclose(quantized[0, 8:], 0.0)
        assert mx.allclose(quantized[1, 6:], 0.0)
    
    def test_lens_masking(self):
        """Test masking with sequence lengths."""
        vq = VectorQuantize(
            dim=32,
            codebook_size=64
        )
        
        x = mx.random.normal((2, 10, 32))
        lens = mx.array([8, 6])  # Sequence lengths
        
        quantized, indices, commit_loss = vq(x, lens=lens)
        
        assert quantized.shape == x.shape
        assert indices.shape == (2, 10)
    
    def test_codebook_properties(self):
        """Test codebook property access."""
        vq = VectorQuantize(
            dim=64,
            codebook_size=128
        )
        
        # Access codebook
        codebook = vq.codebook
        assert codebook.shape == (128, 64)  # (codebook_size, dim)
        
        # Test codebook setter
        new_codebook = mx.random.normal((128, 64))
        vq.set_codebook(new_codebook)
        
        assert mx.allclose(vq.codebook, new_codebook)
    
    def test_get_codes_from_indices(self):
        """Test getting codes from indices."""
        vq = VectorQuantize(
            dim=32,
            codebook_size=64
        )
        
        # Generate some indices
        indices = mx.random.randint(0, 64, (2, 8))
        
        # Get codes
        codes = vq.get_codes_from_indices(indices)
        
        assert codes.shape == (2, 8, 32)
    
    def test_no_commitment_loss(self):
        """Test with commitment weight = 0."""
        vq = VectorQuantize(
            dim=32,
            codebook_size=64,
            commitment_weight=0.0
        )
        
        x = mx.random.normal((2, 8, 32))
        quantized, indices, commit_loss = vq(x)
        
        # Should have no commitment loss
        assert commit_loss.item() == 0.0
    
    def test_frozen_codebook(self):
        """Test with frozen codebook."""
        vq = VectorQuantize(
            dim=32,
            codebook_size=64,
            freeze_codebook=True
        )
        
        x = mx.random.normal((2, 8, 32))
        quantized, indices, commit_loss = vq(x)
        
        assert quantized.shape == x.shape
        assert indices.shape == (2, 8)
    
    def test_rotation_trick(self):
        """Test rotation trick gradient propagation."""
        vq = VectorQuantize(
            dim=32,
            codebook_size=64,
            rotation_trick=True
        )
        
        x = mx.random.normal((2, 8, 32))
        quantized, indices, commit_loss = vq(x)
        
        assert quantized.shape == x.shape
        assert indices.shape == (2, 8)
    
    def test_learnable_codebook(self):
        """Test learnable codebook mode."""
        vq = VectorQuantize(
            dim=32,
            codebook_size=64,
            learnable_codebook=True,
            ema_update=False
        )
        
        x = mx.random.normal((2, 8, 32))
        quantized, indices, commit_loss = vq(x)
        
        assert quantized.shape == x.shape
        assert indices.shape == (2, 8)


def test_basic_functionality():
    """Quick test to verify basic functionality works."""
    print("Testing basic VectorQuantize functionality...")
    
    vq = VectorQuantize(
        dim=64,
        codebook_size=128,
        decay=0.8,
        commitment_weight=1.0
    )
    
    x = mx.random.normal((4, 16, 64))
    quantized, indices, commit_loss = vq(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Quantized shape: {quantized.shape}")
    print(f"Indices shape: {indices.shape}")
    print(f"Commitment loss: {commit_loss.item():.4f}")
    
    # Verify shapes are correct
    assert quantized.shape == x.shape
    assert indices.shape == (4, 16)
    assert commit_loss.item() >= 0
    
    print("✓ Basic functionality test passed!")


if __name__ == "__main__":
    test_basic_functionality()
    print("\nRunning all tests...")
    
    # Create test instance and run tests
    test_instance = TestVectorQuantize()
    test_methods = [method for method in dir(test_instance) if method.startswith('test_')]
    
    passed = 0
    failed = 0
    
    for test_method in test_methods:
        try:
            print(f"Running {test_method}...")
            getattr(test_instance, test_method)()
            print(f"✓ {test_method} passed")
            passed += 1
        except Exception as e:
            print(f"✗ {test_method} failed: {e}")
            failed += 1
    
    print(f"\nTest Results: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All tests passed!")
    else:
        print("❌ Some tests failed")
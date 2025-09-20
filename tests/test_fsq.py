"""
Tests for Finite Scalar Quantization (FSQ) functionality.
"""

import mlx.core as mx
import sys
import os

# Add the parent directory to path to import vector_quantize_mlx
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vector_quantize_mlx import FSQ, ResidualFSQ


class TestFSQ:
    """Test cases for FSQ module."""
    
    def test_basic_initialization(self):
        """Test basic FSQ initialization."""
        levels = [8, 5, 5, 5]
        fsq = FSQ(levels=levels, dim=64)
        
        assert fsq.levels == levels
        assert fsq.dim == 64
        assert fsq.codebook_size == 8 * 5 * 5 * 5  # Product of levels
    
    def test_forward_pass_basic(self):
        """Test basic forward pass."""
        levels = [8, 8, 8]
        fsq = FSQ(levels=levels, dim=32)
        
        x = mx.random.normal((4, 16, 32))
        quantized, indices = fsq(x)
        
        assert quantized.shape == x.shape
        assert indices.shape == (4, 16)
    
    def test_forward_without_indices(self):
        """Test forward pass without returning indices."""
        levels = [4, 4, 4, 4]
        fsq = FSQ(levels=levels, dim=24, return_indices=False)
        
        x = mx.random.normal((2, 8, 24))
        quantized = fsq(x)
        
        assert quantized.shape == x.shape
        assert isinstance(quantized, mx.array)
    
    def test_projection_layers(self):
        """Test with projection layers."""
        levels = [8, 8]  # 2D quantization
        fsq = FSQ(levels=levels, dim=64)  # But 64D input
        
        x = mx.random.normal((3, 12, 64))
        quantized, indices = fsq(x)
        
        assert quantized.shape == x.shape  # Should project back to original dim
        assert indices.shape == (3, 12)
    
    def test_multi_codebook(self):
        """Test multi-codebook FSQ."""
        levels = [4, 4, 4]
        fsq = FSQ(levels=levels, dim=24, num_codebooks=3)
        
        x = mx.random.normal((2, 8, 24))
        quantized, indices = fsq(x)
        
        assert quantized.shape == x.shape
        assert indices.shape == (2, 8, 3)  # One index per codebook
    
    def test_channel_first(self):
        """Test channel-first format."""
        levels = [8, 8]
        fsq = FSQ(levels=levels, dim=16, channel_first=True)
        
        # Channel-first: (batch, dim, seq)
        x = mx.random.normal((2, 16, 10))
        quantized, indices = fsq(x)
        
        assert quantized.shape == x.shape
        assert indices.shape == (2, 10)
    
    def test_symmetric_levels(self):
        """Test symmetric quantization levels."""
        levels = [8, 8, 8]
        fsq = FSQ(levels=levels, dim=32, preserve_symmetry=True)
        
        x = mx.random.normal((2, 6, 32))
        quantized, indices = fsq(x)
        
        assert quantized.shape == x.shape
        assert indices.shape == (2, 6)
    
    def test_scaling(self):
        """Test with custom scaling."""
        levels = [4, 4, 4]
        scale = 2.0
        fsq = FSQ(levels=levels, dim=24, scale=scale)
        
        x = mx.random.normal((2, 8, 24))
        quantized, indices = fsq(x)
        
        assert quantized.shape == x.shape
        # Quantized values should be scaled
        assert mx.max(mx.abs(quantized)) <= scale * max(levels)
    
    def test_get_codes_from_indices(self):
        """Test reconstruction from indices."""
        levels = [8, 8, 8]
        fsq = FSQ(levels=levels, dim=32)
        
        # Generate some indices
        indices = mx.random.randint(0, 8*8*8, (2, 6))
        
        # Get codes from indices
        codes = fsq.get_codes_from_indices(indices)
        
        assert codes.shape == (2, 6, 32)
    
    def test_round_trip_consistency(self):
        """Test that encoding and decoding are consistent."""
        levels = [4, 4, 4, 4]
        fsq = FSQ(levels=levels, dim=16)
        
        x = mx.random.normal((1, 4, 16)) * 0.5  # Small values for better quantization
        
        # Forward pass
        quantized, indices = fsq(x)
        
        # Reconstruct from indices
        reconstructed = fsq.get_codes_from_indices(indices)
        
        # Should be very close (accounting for projection layers)
        assert mx.allclose(quantized, reconstructed, atol=1e-5)
    
    def test_implicit_codebook(self):
        """Test implicit codebook generation."""
        levels = [3, 3]  # Small for easy verification
        fsq = FSQ(levels=levels, dim=8)
        
        # Check codebook size
        assert fsq.codebook_size == 9  # 3 * 3
        
        # Check implicit codebook shape
        assert fsq.implicit_codebook.shape == (9, 2)  # (codebook_size, len(levels))


class TestResidualFSQ:
    """Test cases for ResidualFSQ."""
    
    def test_basic_residual_fsq(self):
        """Test basic ResidualFSQ functionality."""
        levels = [8, 8, 8]
        rfsq = ResidualFSQ(
            dim=64,
            levels=levels,
            num_quantizers=4
        )
        
        x = mx.random.normal((2, 8, 64))
        quantized, indices, commit_loss = rfsq(x)
        
        assert quantized.shape == x.shape
        assert indices.shape == (2, 8, 4)  # num_quantizers in last dim
        assert commit_loss.shape == ()
    
    def test_residual_fsq_with_all_codes(self):
        """Test ResidualFSQ returning all codes."""
        levels = [4, 4, 4, 4]
        rfsq = ResidualFSQ(
            dim=32,
            levels=levels,
            num_quantizers=3
        )
        
        x = mx.random.normal((2, 6, 32))
        quantized, indices, commit_loss, all_codes = rfsq(x, return_all_codes=True)
        
        assert quantized.shape == x.shape
        assert indices.shape == (2, 6, 3)
        assert all_codes.shape == (3, 2, 6, 32)  # (num_quantizers, batch, seq, dim)


def test_basic_fsq_functionality():
    """Quick test to verify FSQ works."""
    print("Testing basic FSQ functionality...")
    
    levels = [8, 8, 8, 8]
    fsq = FSQ(levels=levels, dim=64)
    
    x = mx.random.normal((4, 12, 64))
    quantized, indices = fsq(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Quantized shape: {quantized.shape}")
    print(f"Indices shape: {indices.shape}")
    print(f"Codebook size: {fsq.codebook_size}")
    print(f"Levels: {fsq.levels}")
    
    # Verify shapes
    assert quantized.shape == x.shape
    assert indices.shape == (4, 12)
    
    print("✓ Basic FSQ test passed!")


def test_residual_fsq_functionality():
    """Quick test to verify ResidualFSQ works."""
    print("Testing ResidualFSQ functionality...")
    
    levels = [4, 4, 4]
    rfsq = ResidualFSQ(
        dim=32,
        levels=levels,
        num_quantizers=3
    )
    
    x = mx.random.normal((2, 8, 32))
    quantized, indices, commit_loss = rfsq(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Quantized shape: {quantized.shape}")
    print(f"Indices shape: {indices.shape}")
    print(f"Commitment loss: {commit_loss.item():.4f}")
    
    # Verify shapes
    assert quantized.shape == x.shape
    assert indices.shape == (2, 8, 3)
    assert commit_loss.item() >= 0
    
    print("✓ ResidualFSQ test passed!")


if __name__ == "__main__":
    # Quick functionality tests
    test_basic_fsq_functionality()
    test_residual_fsq_functionality()
    
    print("\nRunning comprehensive FSQ tests...")
    
    # Run all FSQ tests
    test_instance = TestFSQ()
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
    
    # Run ResidualFSQ tests
    print("\nRunning ResidualFSQ tests...")
    test_instance_rfsq = TestResidualFSQ()
    test_methods_rfsq = [method for method in dir(test_instance_rfsq) if method.startswith('test_')]
    
    for test_method in test_methods_rfsq:
        try:
            print(f"Running {test_method}...")
            getattr(test_instance_rfsq, test_method)()
            print(f"✓ {test_method} passed")
            passed += 1
        except Exception as e:
            print(f"✗ {test_method} failed: {e}")
            failed += 1
    
    print(f"\nTest Results: {passed} passed, {failed} failed")
    
    if failed == 0:
        print("🎉 All FSQ tests passed!")
    else:
        print("❌ Some FSQ tests failed")
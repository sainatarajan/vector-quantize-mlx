#!/usr/bin/env python3
"""
Quick installation and functionality test for vector-quantize-mlx.
Run this after installing to verify everything works.
"""

def test_library():
    """Test basic library functionality."""
    print("🚀 Testing vector-quantize-mlx installation...")
    
    try:
        # Test imports
        print("📦 Testing imports...")
        from vector_quantize_mlx import VectorQuantize, FSQ
        import mlx.core as mx
        import mlx.nn as nn
        print("✅ All imports successful!")
        
        # Test VectorQuantize
        print("🧮 Testing VectorQuantize...")
        vq = VectorQuantize(
            dim=64,
            codebook_size=128,
            decay=0.8,
            commitment_weight=1.0
        )
        
        x = mx.random.normal((4, 16, 64))
        quantized, indices, commit_loss = vq(x)
        
        assert quantized.shape == x.shape, f"Shape mismatch: {quantized.shape} != {x.shape}"
        assert indices.shape == (4, 16), f"Indices shape mismatch: {indices.shape} != (4, 16)"
        assert commit_loss.item() >= 0, f"Commitment loss should be non-negative: {commit_loss.item()}"
        
        print(f"  ✅ VQ test passed - Input: {x.shape}, Output: {quantized.shape}")
        
        # Test FSQ
        print("📐 Testing FSQ...")
        fsq = FSQ(levels=[8, 8, 8, 8], dim=64)
        
        quantized_fsq, indices_fsq = fsq(x)
        
        assert quantized_fsq.shape == x.shape, f"FSQ shape mismatch: {quantized_fsq.shape} != {x.shape}"
        assert indices_fsq.shape == (4, 16), f"FSQ indices shape mismatch: {indices_fsq.shape} != (4, 16)"
        
        print(f"  ✅ FSQ test passed - Input: {x.shape}, Output: {quantized_fsq.shape}")
        
        # Test different configurations
        print("🔧 Testing different configurations...")
        
        # Cosine similarity VQ
        vq_cosine = VectorQuantize(dim=32, codebook_size=64, use_cosine_sim=True)
        x_small = mx.random.normal((2, 8, 32))
        q_cosine, idx_cosine, loss_cosine = vq_cosine(x_small)
        print("  ✅ Cosine similarity VQ works")
        
        # Multi-head VQ
        vq_multihead = VectorQuantize(
            dim=64, 
            codebook_size=64, 
            heads=4, 
            separate_codebook_per_head=True
        )
        x_multi = mx.random.normal((2, 8, 64))
        q_multi, idx_multi, loss_multi = vq_multihead(x_multi)
        assert idx_multi.shape == (2, 8, 4), f"Multi-head indices shape: {idx_multi.shape}"
        print("  ✅ Multi-head VQ works")
        
        # Channel-first format
        vq_channel_first = VectorQuantize(dim=32, codebook_size=64, channel_last=False)
        x_cf = mx.random.normal((2, 32, 8))  # (batch, dim, seq)
        q_cf, idx_cf, loss_cf = vq_channel_first(x_cf)
        assert q_cf.shape == x_cf.shape, f"Channel-first shape: {q_cf.shape} != {x_cf.shape}"
        print("  ✅ Channel-first format works")
        
        print("\n🎉 All tests passed! vector-quantize-mlx is working correctly.")
        print("\n📖 Quick usage examples:")
        print("```python")
        print("from vector_quantize_mlx import VectorQuantize, FSQ")
        print("import mlx.core as mx")
        print("")
        print("# Basic VQ")
        print("vq = VectorQuantize(dim=256, codebook_size=512)")
        print("x = mx.random.normal((1, 1024, 256))")
        print("quantized, indices, loss = vq(x)")
        print("")
        print("# FSQ")
        print("fsq = FSQ(levels=[8, 5, 5, 5], dim=256)")
        print("quantized, indices = fsq(x)")
        print("```")
        
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure MLX and vector-quantize-mlx are installed:")
        print("  pip install mlx vector-quantize-mlx")
        return False
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_library()
    exit(0 if success else 1)
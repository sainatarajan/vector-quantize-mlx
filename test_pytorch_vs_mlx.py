#!/usr/bin/env python3
"""
Comparison test between lucidrains' PyTorch implementation and our MLX implementation.
This script verifies that both implementations produce equivalent outputs.
"""

import numpy as np
import time
from typing import Tuple, Dict, Any
import argparse
import random


def seed_everything(seed: int = 42):
    """Set seeds for all random number generators for reproducible results."""
    random.seed(seed)
    np.random.seed(seed)
    
    # Set PyTorch seed if available
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    
    # Set MLX seed if available
    try:
        import mlx.core as mx
        mx.random.seed(seed)
    except ImportError:
        pass
    
    print(f"🌱 Seeded all RNGs with seed: {seed}")


def test_pytorch_implementation():
    """Test the original PyTorch implementation."""
    # try:
    #     import torch
    #     from vector_quantize_pytorch import VectorQuantize as VQ_PyTorch
    #     from vector_quantize_pytorch import FSQ as FSQ_PyTorch
        
    #     print("✅ PyTorch implementation available")
    #     return True, torch, VQ_PyTorch, FSQ_PyTorch
    # except ImportError as e:
    #     print(f"❌ PyTorch implementation not available: {e}")
    #     print("Install with: pip install vector-quantize-pytorch torch")
    #     return False, None, None, None

    import torch
    from vector_quantize_pytorch import VectorQuantize as VQ_PyTorch
    from vector_quantize_pytorch import FSQ as FSQ_PyTorch
    
    print("✅ PyTorch implementation available")
    return True, torch, VQ_PyTorch, FSQ_PyTorch


def test_mlx_implementation():
    """Test our MLX implementation."""
    try:
        import mlx.core as mx
        from vector_quantize_mlx import VectorQuantize as VQ_MLX
        from vector_quantize_mlx import FSQ as FSQ_MLX
        
        print("✅ MLX implementation available")
        return True, mx, VQ_MLX, FSQ_MLX
    except ImportError as e:
        print(f"❌ MLX implementation not available: {e}")
        print("Make sure you're in the vector-quantize-mlx directory")
        return False, None, None, None


def convert_torch_to_mlx(torch_tensor, mx):
    """Convert PyTorch tensor to MLX array."""
    return mx.array(torch_tensor.detach().cpu().numpy())


def convert_mlx_to_torch(mlx_array, torch):
    """Convert MLX array to PyTorch tensor."""
    return torch.from_numpy(np.array(mlx_array)).float()


def compare_arrays(arr1, arr2, name: str, rtol: float = 1e-4, atol: float = 1e-5) -> bool:
    """Compare two arrays with tolerance."""
    if isinstance(arr1, np.ndarray):
        diff = np.allclose(arr1, arr2, rtol=rtol, atol=atol)
        max_diff = np.max(np.abs(arr1 - arr2))
    else:
        # Convert to numpy for comparison
        arr1_np = np.array(arr1) if hasattr(arr1, '__array__') else arr1.detach().cpu().numpy()
        arr2_np = np.array(arr2) if hasattr(arr2, '__array__') else arr2.detach().cpu().numpy()
        diff = np.allclose(arr1_np, arr2_np, rtol=rtol, atol=atol)
        max_diff = np.max(np.abs(arr1_np - arr2_np))
    
    status = "✅" if diff else "❌"
    print(f"  {status} {name}: max_diff={max_diff:.6f}, close={diff}")
    return diff


def test_vector_quantize_basic(torch, mx, VQ_PyTorch, VQ_MLX):
    """Test basic VectorQuantize functionality using exact lucidrains example."""
    print("\n🧮 Testing Basic VectorQuantize (Lucidrains Example)")
    print("="*50)
    
    print("Using exact code from lucidrains documentation:")
    print("```python")
    print("vq = VectorQuantize(")
    print("    dim = 256,")
    print("    codebook_size = 512,")
    print("    decay = 0.8,")
    print("    commitment_weight = 1.")
    print(")")
    print("x = torch.randn(1, 1024, 256)")
    print("quantized, indices, commit_loss = vq(x)")
    print("```")
    print()
    
    # PYTORCH VERSION - Exact lucidrains code
    print("🔥 PyTorch (lucidrains) version:")
    torch.manual_seed(42)  # For reproducibility
    
    vq_torch = VQ_PyTorch(
        dim = 256,
        codebook_size = 512,     # codebook size
        decay = 0.8,             # the exponential moving average decay, lower means the dictionary will change faster
        commitment_weight = 1.   # the weight on the commitment loss
    )
    
    # Set to eval mode to disable EMA updates during testing
    vq_torch.eval()
    
    x_torch = torch.randn(1, 1024, 256)
    
    with torch.no_grad():
        quantized_torch, indices_torch, commit_loss_torch = vq_torch(x_torch)
    
    print(f"  Input shape: {x_torch.shape}")
    print(f"  Quantized shape: {quantized_torch.shape}")
    print(f"  Indices shape: {indices_torch.shape}")
    print(f"  Commit loss shape: {commit_loss_torch.shape}")
    print(f"  Commit loss value: {commit_loss_torch.item():.6f}")
    
    # MLX VERSION - Same parameters, adapted syntax
    print("\n🚀 MLX version:")
    
    vq_mlx = VQ_MLX(
        dim = 256,
        codebook_size = 512,     # codebook size
        decay = 0.8,             # the exponential moving average decay, lower means the dictionary will change faster
        commitment_weight = 1.,  # the weight on the commitment loss
        ema_update = False,      # Correctly disable EMA updates
        learnable_codebook = False # Match PyTorch's default non-learnable codebook
    )
    
    # Set to eval mode to match PyTorch behavior
    vq_mlx.eval()
    
    # Copy codebook from PyTorch to MLX for exact comparison
    torch_codebook = vq_torch.codebook.detach().cpu().numpy()
    vq_mlx.set_codebook(mx.array(torch_codebook))
    
    # Convert input to MLX
    x_mlx = convert_torch_to_mlx(x_torch, mx)
    
    quantized_mlx, indices_mlx, commit_loss_mlx = vq_mlx(x_mlx)
    
    print(f"  Input shape: {x_mlx.shape}")
    print(f"  Quantized shape: {quantized_mlx.shape}")
    print(f"  Indices shape: {indices_mlx.shape}")
    print(f"  Commit loss shape: {commit_loss_mlx.shape}")
    print(f"  Commit loss value: {commit_loss_mlx.item():.6f}")
    
    # COMPARISON
    print("\n📊 Comparison Results:")
    
    # Convert to numpy for comparison
    quantized_torch_np = quantized_torch.detach().cpu().numpy()
    indices_torch_np = indices_torch.detach().cpu().numpy()
    commit_loss_torch_np = commit_loss_torch.detach().cpu().numpy()
    
    quantized_mlx_np = np.array(quantized_mlx)
    indices_mlx_np = np.array(indices_mlx)
    commit_loss_mlx_np = np.array(commit_loss_mlx)
    
    # Compare shapes
    shapes_match = (
        quantized_torch.shape == tuple(quantized_mlx.shape) and
        indices_torch.shape == tuple(indices_mlx.shape) and
        commit_loss_torch.shape == tuple(commit_loss_mlx.shape)
    )
    
    print(f"  ✅ Shapes match: {shapes_match}")
    
    # Compare values (indices should be identical with same codebook)
    results = {}
    results['quantized'] = compare_arrays(quantized_torch_np, quantized_mlx_np, "Quantized output", rtol=1e-4, atol=1e-5)
    results['indices'] = compare_arrays(indices_torch_np, indices_mlx_np, "Indices", rtol=0, atol=0)  # Should be exact
    results['commit_loss'] = compare_arrays(commit_loss_torch_np, commit_loss_mlx_np, "Commitment loss", rtol=1e-4, atol=1e-5)
    
    # Additional statistics
    print(f"\n📈 Statistics:")
    print(f"  Unique indices (PyTorch): {len(np.unique(indices_torch_np))}")
    print(f"  Unique indices (MLX): {len(np.unique(indices_mlx_np))}")
    print(f"  Codebook utilization: {len(np.unique(indices_torch_np))/512*100:.1f}%")
    
    all_passed = shapes_match and all(results.values())
    
    if all_passed:
        print("\n🎉 SUCCESS: MLX implementation produces identical results to lucidrains PyTorch version!")
    else:
        print("\n❌ DIFFERENCES DETECTED: Check implementation for issues")
    
    return all_passed


def test_vector_quantize_cosine(torch, mx, VQ_PyTorch, VQ_MLX):
    """Test VectorQuantize with cosine similarity."""
    print("\n🌟 Testing VectorQuantize with Cosine Similarity")
    print("="*50)
    
    dim = 32
    codebook_size = 64
    
    # Create models
    torch.manual_seed(42)
    vq_torch = VQ_PyTorch(
        dim=dim,
        codebook_size=codebook_size,
        use_cosine_sim=True,
        decay=0.8,
        rotation_trick=False,
        learnable_codebook=False
    )
    vq_torch.eval()
    
    vq_mlx = VQ_MLX(
        dim=dim,
        codebook_size=codebook_size,
        use_cosine_sim=True,
        decay=0.8,
        rotation_trick=False,
        learnable_codebook=False
    )
    
    # Copy codebook
    torch_codebook = vq_torch.codebook.detach().cpu().numpy()
    vq_mlx.set_codebook(mx.array(torch_codebook))
    
    # Test input
    torch_input = torch.randn(2, 8, dim)
    mlx_input = convert_torch_to_mlx(torch_input, mx)
    
    # Forward pass
    with torch.no_grad():
        torch_quantized, torch_indices, torch_loss = vq_torch(torch_input)
    
    mlx_quantized, mlx_indices, mlx_loss = vq_mlx(mlx_input)
    
    # Compare
    results = {}
    results['quantized'] = compare_arrays(
        torch_quantized.detach().cpu().numpy(), 
        np.array(mlx_quantized), 
        "Cosine quantized output"
    )
    results['indices'] = compare_arrays(
        torch_indices.detach().cpu().numpy(), 
        np.array(mlx_indices), 
        "Cosine indices", 
        rtol=0, atol=0
    )
    
    return all(results.values())


def test_fsq_basic(torch, mx, FSQ_PyTorch, FSQ_MLX):
    """Test basic FSQ functionality."""
    print("\n📐 Testing Basic FSQ")
    print("="*50)
    
    levels = [8, 5, 5, 5]
    dim = 64
    
    # Create models
    torch.manual_seed(42)
    fsq_torch = FSQ_PyTorch(levels=levels, dim=dim)
    fsq_mlx = FSQ_MLX(levels=levels, dim=dim)
    
    # Copy weights from PyTorch to MLX for fair comparison
    if fsq_torch.has_projections and fsq_mlx.has_projections:
        # Copy project_in weights
        torch_proj_in_weight = fsq_torch.project_in.weight.detach().cpu().numpy()
        torch_proj_in_bias = fsq_torch.project_in.bias.detach().cpu().numpy()
        
        fsq_mlx.project_in.weight = mx.array(torch_proj_in_weight)
        fsq_mlx.project_in.bias = mx.array(torch_proj_in_bias)
        
        # Copy project_out weights  
        torch_proj_out_weight = fsq_torch.project_out.weight.detach().cpu().numpy()
        torch_proj_out_bias = fsq_torch.project_out.bias.detach().cpu().numpy()
        
        fsq_mlx.project_out.weight = mx.array(torch_proj_out_weight)
        fsq_mlx.project_out.bias = mx.array(torch_proj_out_bias)
    
    # Test input
    torch_input = torch.randn(3, 12, dim) * 0.5  # Smaller values for better quantization
    mlx_input = convert_torch_to_mlx(torch_input, mx)
    
    print(f"FSQ levels: {levels}")
    print(f"Input shape: {torch_input.shape}")
    print(f"Codebook size: {fsq_torch.codebook_size}")
    
    # Forward pass
    torch_quantized, torch_indices = fsq_torch(torch_input)
    mlx_quantized, mlx_indices = fsq_mlx(mlx_input)
    
    # Compare
    results = {}
    results['quantized'] = compare_arrays(
        torch_quantized.detach().cpu().numpy(), 
        np.array(mlx_quantized), 
        "FSQ quantized output",
        rtol=1e-3, atol=1e-4
    )
    results['indices'] = compare_arrays(
        torch_indices.detach().cpu().numpy(), 
        np.array(mlx_indices), 
        "FSQ indices", 
        rtol=0, atol=0
    )
    
    return all(results.values())


def test_fsq_with_projection(torch, mx, FSQ_PyTorch, FSQ_MLX):
    """Test FSQ with projection layers."""
    print("\n🔧 Testing FSQ with Projections")
    print("="*50)
    
    levels = [4, 4, 4]  # 3D quantization
    dim = 64  # But 64D input requires projection
    
    # Create models
    torch.manual_seed(42)
    fsq_torch = FSQ_PyTorch(levels=levels, dim=dim)
    fsq_mlx = FSQ_MLX(levels=levels, dim=dim)
    
    # Copy projection weights for exact comparison
    if fsq_torch.has_projections and fsq_mlx.has_projections:
        print("  Copying projection weights for fair comparison...")
        
        # Debug: print shapes before copying
        print(f"  PyTorch project_in weight shape: {fsq_torch.project_in.weight.shape}")
        print(f"  MLX project_in weight shape: {fsq_mlx.project_in.weight.shape}")
        
        # Copy project_in weights and biases (both PyTorch and MLX use [out, in] format)
        torch_in_weight = fsq_torch.project_in.weight.detach().cpu().numpy()  # [out, in]
        print(f"  Setting project_in weight: {torch_in_weight.shape}")
        
        # MLX also expects [out, in] format, so no transpose needed
        fsq_mlx.project_in.weight = mx.array(torch_in_weight)
        if fsq_torch.project_in.bias is not None:
            fsq_mlx.project_in.bias = mx.array(fsq_torch.project_in.bias.detach().cpu().numpy())
        
        # Copy project_out weights and biases  
        torch_out_weight = fsq_torch.project_out.weight.detach().cpu().numpy()  # [out, in]
        print(f"  Setting project_out weight: {torch_out_weight.shape}")
        
        fsq_mlx.project_out.weight = mx.array(torch_out_weight)
        if fsq_torch.project_out.bias is not None:
            fsq_mlx.project_out.bias = mx.array(fsq_torch.project_out.bias.detach().cpu().numpy())
        
        print(f"  Copied weights successfully!")
    
    # Test input
    torch_input = torch.randn(2, 6, dim) * 0.3
    mlx_input = convert_torch_to_mlx(torch_input, mx)
    
    # Forward pass
    torch_quantized, torch_indices = fsq_torch(torch_input)
    mlx_quantized, mlx_indices = fsq_mlx(mlx_input)
    
    # Check shapes are consistent
    print(f"PyTorch output shape: {torch_quantized.shape}")
    print(f"MLX output shape: {mlx_quantized.shape}")
    print(f"PyTorch indices shape: {torch_indices.shape}")
    print(f"MLX indices shape: {mlx_indices.shape}")
    
    shapes_match = (torch_quantized.shape == tuple(mlx_quantized.shape) and 
                   torch_indices.shape == tuple(mlx_indices.shape))
    
    print(f"✅ Shapes match: {shapes_match}")
    
    # Compare numerical results, not just shapes
    results = {}
    results['quantized'] = compare_arrays(
        torch_quantized.detach().cpu().numpy(),
        np.array(mlx_quantized),
        "FSQ projected quantized output",
        rtol=1e-3, atol=1e-4
    )
    results['indices'] = compare_arrays(
        torch_indices.detach().cpu().numpy(),
        np.array(mlx_indices),
        "FSQ projected indices",
        rtol=0, atol=0
    )
    
    return shapes_match and all(results.values())


def benchmark_performance(torch, mx, VQ_PyTorch, VQ_MLX):
    """Benchmark performance comparison with proper statistical rigor."""
    print("\n⚡ Performance Benchmark")
    print("="*50)
    
    dim = 256
    codebook_size = 512
    batch_size = 8
    seq_len = 1024
    num_runs = 50  # Increase number of runs for stability
    
    # --- Device Handling for PyTorch ---
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"PyTorch running on: {device.upper()}")
    print(f"MLX running on: Apple Silicon")
    
    # Create models
    torch.manual_seed(42)
    vq_torch = VQ_PyTorch(dim=dim, codebook_size=codebook_size, rotation_trick=False)
    vq_torch = vq_torch.to(device)
    vq_torch.eval()
    
    vq_mlx = VQ_MLX(dim=dim, codebook_size=codebook_size, rotation_trick=False)
    vq_mlx.eval()
    
    # Test data
    torch_input = torch.randn(batch_size, seq_len, dim).to(device)
    mlx_input = convert_torch_to_mlx(torch_input.cpu(), mx)
    
    print(f"Input shape: {torch_input.shape}")
    print(f"Codebook size: {codebook_size}")
    print(f"Number of benchmark runs: {num_runs}")
    
    # Warmup (more thorough)
    print("Warming up...")
    with torch.no_grad():
        for _ in range(5):
            _ = vq_torch(torch_input)
            if device == 'cuda':
                torch.cuda.synchronize()
    
    for _ in range(5):
        quantized, indices, loss = vq_mlx(mlx_input)
        mx.eval(quantized, indices, loss)
    
    # Benchmark PyTorch
    print("Benchmarking PyTorch...")
    torch_times = []
    for _ in range(num_runs):
        start_time = time.time()
        with torch.no_grad():
            _ = vq_torch(torch_input)
        # For CUDA, synchronize to get accurate timing
        if device == 'cuda':
            torch.cuda.synchronize()
        torch_times.append(time.time() - start_time)
    
    # Benchmark MLX
    print("Benchmarking MLX...")
    mlx_times = []
    for _ in range(num_runs):
        start_time = time.time()
        quantized, indices, loss = vq_mlx(mlx_input)
        # Ensure computation is complete
        mx.eval(quantized, indices, loss)
        mlx_times.append(time.time() - start_time)
    
    # Calculate statistics
    torch_avg = np.mean(torch_times) * 1000
    torch_std = np.std(torch_times) * 1000  # Calculate standard deviation
    mlx_avg = np.mean(mlx_times) * 1000
    mlx_std = np.std(mlx_times) * 1000
    
    # --- Updated Reporting ---
    print(f"\n📊 Benchmark Results:")
    print(f"PyTorch average time: {torch_avg:.2f}ms (std: {torch_std:.2f}ms)")
    print(f"MLX average time: {mlx_avg:.2f}ms (std: {mlx_std:.2f}ms)")
    
    if mlx_avg > 0:
        speedup = torch_avg / mlx_avg
        print(f"Speedup: {speedup:.2f}x")
        
        # Additional statistics
        torch_min, torch_max = min(torch_times) * 1000, max(torch_times) * 1000
        mlx_min, mlx_max = min(mlx_times) * 1000, max(mlx_times) * 1000
        
        print(f"\nDetailed Statistics:")
        print(f"PyTorch - Min: {torch_min:.2f}ms, Max: {torch_max:.2f}ms")
        print(f"MLX - Min: {mlx_min:.2f}ms, Max: {mlx_max:.2f}ms")
        
        if speedup > 1.0:
            print(f"✅ MLX is {speedup:.2f}x faster than PyTorch")
        elif speedup < 1.0:
            print(f"⚠️  PyTorch is {1/speedup:.2f}x faster than MLX")
        else:
            print("⚖️  Performance is roughly equivalent")
    
    # No return value - this is a reporting function, not a pass/fail test


def main():
    """Main comparison test using exact lucidrains example code."""
    parser = argparse.ArgumentParser(description="Compare lucidrains PyTorch vs MLX implementations")
    parser.add_argument("--skip-pytorch", action="store_true", help="Skip PyTorch tests if not available")
    parser.add_argument("--verbose", action="store_true", help="Verbose output")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible results")
    args = parser.parse_args()
    
    print("🔬 Vector Quantize: Lucidrains PyTorch vs MLX Comparison")
    print("="*70)
    print("This script compares the MLX implementation against the original")
    print("lucidrains/vector-quantize-pytorch using the exact example code.")
    print()
    
    # Set seeds for reproducible results
    seed_everything(args.seed)
    
    # Test availability
    pytorch_available, torch, VQ_PyTorch, FSQ_PyTorch = test_pytorch_implementation()
    mlx_available, mx, VQ_MLX, FSQ_MLX = test_mlx_implementation()
    
    if not mlx_available:
        print("❌ MLX implementation is required but not available")
        return False
    
    if not pytorch_available:
        if args.skip_pytorch:
            print("⚠️  Skipping PyTorch comparison (not available)")
            print("    To run full comparison, install:")
            print("    pip install vector-quantize-pytorch torch")
            return True
        else:
            print("❌ PyTorch implementation required for comparison")
            print()
            print("📦 Install the original lucidrains implementation:")
            print("   pip install vector-quantize-pytorch torch")
            print()
            print("Or run with --skip-pytorch to test MLX implementation only")
            return False
    
    # Run primary test using exact lucidrains example
    print("🎯 PRIMARY TEST: Using exact lucidrains documentation example")
    print("="*60)

    # test_vector_quantize_basic(torch, mx, VQ_PyTorch, VQ_MLX)
    
    try:
        primary_test_passed = test_vector_quantize_basic(torch, mx, VQ_PyTorch, VQ_MLX)
        
        if primary_test_passed:
            print("\n🎉 PRIMARY TEST PASSED!")
            print("✨ MLX implementation produces identical results to lucidrains PyTorch version")
            # exit()
        else:
            print("\n❌ PRIMARY TEST FAILED!")
            print("⚠️  MLX implementation differs from lucidrains version")
        
        # Run additional tests if primary test passes
        if primary_test_passed and not args.skip_pytorch:
            print("\n🔬 Running additional validation tests...")
            test_results = {}
            
            test_results['cosine_vq'] = test_vector_quantize_cosine(torch, mx, VQ_PyTorch, VQ_MLX)
            test_results['basic_fsq'] = test_fsq_basic(torch, mx, FSQ_PyTorch, FSQ_MLX)
            test_results['fsq_projection'] = test_fsq_with_projection(torch, mx, FSQ_PyTorch, FSQ_MLX)
            
            # Run benchmark (no return value, just reporting)
            benchmark_performance(torch, mx, VQ_PyTorch, VQ_MLX)
            
            # Summary of additional tests
            print("\n📊 Additional Test Results:")
            print("="*40)
            
            for test_name, passed in test_results.items():
                status = "✅ PASS" if passed else "❌ FAIL"
                print(f"{status} {test_name}")
            
            all_additional_passed = all(test_results.values())
            
            if all_additional_passed:
                print("\n✨ All additional tests also passed!")
            else:
                print("\n⚠️  Some additional tests had issues, but primary test passed")
        
        return primary_test_passed
        
    except Exception as e:
        print(f"❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    import sys
    
    # Add current directory to path for imports
    sys.path.insert(0, '.')
    
    success = main()
    sys.exit(0 if success else 1)
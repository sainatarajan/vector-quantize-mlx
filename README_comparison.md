# PyTorch vs MLX Comparison Guide

This document explains how to run comparison tests between the original lucidrains PyTorch implementation and our MLX implementation.

## 🎯 Primary Comparison Test

The `test_pytorch_vs_mlx.py` script uses the **exact code from lucidrains documentation** to verify our MLX implementation produces identical results.

### Original lucidrains code:
```python
import torch
from vector_quantize_pytorch import VectorQuantize

vq = VectorQuantize(
    dim = 256,
    codebook_size = 512,     # codebook size
    decay = 0.8,             # the exponential moving average decay
    commitment_weight = 1.   # the weight on the commitment loss
)

x = torch.randn(1, 1024, 256)
quantized, indices, commit_loss = vq(x) # (1, 1024, 256), (1, 1024), (1)
```

### Our MLX equivalent:
```python
import mlx.core as mx
from vector_quantize_mlx import VectorQuantize

vq = VectorQuantize(
    dim = 256,
    codebook_size = 512,     # codebook size
    decay = 0.8,             # the exponential moving average decay
    commitment_weight = 1.   # the weight on the commitment loss
)

x = mx.random.normal((1, 1024, 256))
quantized, indices, commit_loss = vq(x) # (1, 1024, 256), (1, 1024), (1)
```

## 🚀 Running the Comparison

### Option 1: With PyTorch installed (Full Comparison)
```bash
# Install the original lucidrains implementation
pip install vector-quantize-pytorch torch

# Run the comparison
python test_pytorch_vs_mlx.py
```

This will:
- ✅ Run the exact lucidrains example code in PyTorch
- ✅ Run the equivalent code in MLX with same parameters
- ✅ Copy the PyTorch codebook to MLX for exact comparison
- ✅ Compare outputs (quantized, indices, commit_loss)
- ✅ Verify they are numerically identical

### Option 2: MLX only (Skip PyTorch)
```bash
# Test MLX implementation without PyTorch comparison
python test_pytorch_vs_mlx.py --skip-pytorch
```

This will verify the MLX implementation works correctly but skip the direct comparison.

## 📊 Expected Results

When both implementations are available, you should see output like:

```
🎯 PRIMARY TEST: Using exact lucidrains documentation example
============================================================

Using exact code from lucidrains documentation:
```python
vq = VectorQuantize(
    dim = 256,
    codebook_size = 512,
    decay = 0.8,
    commitment_weight = 1.
)
x = torch.randn(1, 1024, 256)
quantized, indices, commit_loss = vq(x)
```

🔥 PyTorch (lucidrains) version:
  Input shape: torch.Size([1, 1024, 256])
  Quantized shape: torch.Size([1, 1024, 256])
  Indices shape: torch.Size([1, 1024])
  Commit loss shape: torch.Size([])
  Commit loss value: 0.487234

🚀 MLX version:
  Input shape: (1, 1024, 256)
  Quantized shape: (1, 1024, 256)
  Indices shape: (1, 1024)
  Commit loss shape: ()
  Commit loss value: 0.487234

📊 Comparison Results:
  ✅ Shapes match: True
  ✅ Quantized output: max_diff=0.000000, close=True
  ✅ Indices: max_diff=0.000000, close=True
  ✅ Commitment loss: max_diff=0.000000, close=True

📈 Statistics:
  Unique indices (PyTorch): 342
  Unique indices (MLX): 342
  Codebook utilization: 66.8%

🎉 SUCCESS: MLX implementation produces identical results to lucidrains PyTorch version!
```

## 🔧 What the Test Validates

1. **API Compatibility**: Same function signatures and parameter names
2. **Numerical Equivalence**: Identical outputs given same inputs and codebook
3. **Shape Consistency**: All tensor shapes match exactly
4. **Behavioral Equivalence**: Same codebook utilization and statistics

## 🎨 Additional Tests

The script also includes tests for:
- Cosine similarity codebooks
- FSQ (Finite Scalar Quantization)
- Performance benchmarking
- Advanced features

## 📝 Notes

- The test uses `eval()` mode and disables EMA updates for deterministic comparison
- Codebooks are copied from PyTorch to MLX to ensure identical starting conditions
- Random seeds are set for reproducible results
- The comparison validates that the MLX implementation is a true drop-in replacement

## 🎯 Success Criteria

The test passes when:
- ✅ All shapes match exactly
- ✅ Quantized outputs are numerically identical (within floating-point precision)
- ✅ Indices are exactly identical
- ✅ Commitment losses match
- ✅ Codebook utilization statistics are the same

This validates that researchers can confidently switch from the PyTorch version to our MLX version and get identical results! 🚀
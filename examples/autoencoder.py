"""
Fashion-MNIST VQ-VAE Example using vector-quantize-mlx.

This example demonstrates how to use the VectorQuantize module to build
a Vector Quantized Variational Autoencoder (VQ-VAE) for Fashion-MNIST.
"""

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from typing import Tuple
import time

try:
    from vector_quantize_mlx import VectorQuantize
except ImportError:
    import sys
    import os
    sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from vector_quantize_mlx import VectorQuantize


class Encoder(nn.Module):
    """Simple CNN encoder for Fashion-MNIST."""
    
    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, latent_dim, kernel_size=3, stride=1, padding=1)
        
    def __call__(self, x):
        x = nn.relu(self.conv1(x))       # (1, 28, 28) -> (32, 14, 14)
        x = nn.relu(self.conv2(x))       # (32, 14, 14) -> (64, 7, 7)
        x = self.conv3(x)                # (64, 7, 7) -> (latent_dim, 7, 7)
        return x


class Decoder(nn.Module):
    """Simple CNN decoder for Fashion-MNIST."""
    
    def __init__(self, latent_dim: int = 64):
        super().__init__()
        self.conv1 = nn.ConvTranspose2d(latent_dim, 64, kernel_size=3, stride=1, padding=1)
        self.conv2 = nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1)
        self.conv3 = nn.ConvTranspose2d(32, 1, kernel_size=4, stride=2, padding=1)
        
    def __call__(self, x):
        x = nn.relu(self.conv1(x))       # (latent_dim, 7, 7) -> (64, 7, 7)
        x = nn.relu(self.conv2(x))       # (64, 7, 7) -> (32, 14, 14)
        x = nn.sigmoid(self.conv3(x))    # (32, 14, 14) -> (1, 28, 28)
        return x


class VQVAE(nn.Module):
    """Vector Quantized Variational Autoencoder."""
    
    def __init__(
        self, 
        latent_dim: int = 64,
        codebook_size: int = 512,
        commitment_weight: float = 0.25
    ):
        super().__init__()
        
        self.encoder = Encoder(latent_dim)
        self.decoder = Decoder(latent_dim)
        
        # Vector quantization layer
        self.vq = VectorQuantize(
            dim=latent_dim,
            codebook_size=codebook_size,
            decay=0.8,
            commitment_weight=commitment_weight,
            accept_image_fmap=True,  # Handle 2D feature maps
            channel_last=False       # MLX uses channel-first format
        )
        
    def encode(self, x):
        """Encode input to latent space."""
        return self.encoder(x)
        
    def decode(self, z):
        """Decode latent codes to output."""
        return self.decoder(z)
        
    def __call__(self, x):
        """Forward pass through VQ-VAE."""
        # Encode
        z_e = self.encode(x)
        
        # Vector quantize
        z_q, indices, vq_loss = self.vq(z_e)
        
        # Decode
        x_recon = self.decode(z_q)
        
        return x_recon, vq_loss, indices


def generate_synthetic_data(batch_size: int = 32, num_batches: int = 100) -> list:
    """Generate synthetic Fashion-MNIST-like data for testing."""
    print("Generating synthetic Fashion-MNIST data...")
    
    data = []
    for _ in range(num_batches):
        # Create random 28x28 images with some structure
        batch = []
        for _ in range(batch_size):
            # Create a random image with some patterns
            img = mx.random.normal((28, 28)) * 0.3
            
            # Add some structured patterns
            center_x, center_y = 14, 14
            radius = mx.random.uniform(5, 12)
            
            y, x = mx.meshgrid(mx.arange(28), mx.arange(28), indexing='ij')
            distance = mx.sqrt((x - center_x)**2 + (y - center_y)**2)
            circle_mask = distance < radius
            
            img = mx.where(circle_mask, img + 0.5, img)
            img = mx.clip(img, 0, 1)
            
            batch.append(img)
        
        data.append(mx.stack(batch)[:, None, :, :])  # Add channel dimension
    
    return data


def train_vqvae():
    """Train the VQ-VAE on synthetic data."""
    print("Initializing VQ-VAE...")
    
    # Model parameters
    latent_dim = 64
    codebook_size = 256
    commitment_weight = 0.25
    learning_rate = 1e-3
    num_epochs = 5
    
    # Create model
    model = VQVAE(
        latent_dim=latent_dim,
        codebook_size=codebook_size,
        commitment_weight=commitment_weight
    )
    
    # Optimizer
    optimizer = optim.Adam(learning_rate=learning_rate)
    
    # Generate synthetic data
    train_data = generate_synthetic_data(batch_size=8, num_batches=50)
    
    print(f"Starting training for {num_epochs} epochs...")
    print(f"Model parameters: latent_dim={latent_dim}, codebook_size={codebook_size}")
    
    # Training loop
    for epoch in range(num_epochs):
        epoch_recon_loss = 0.0
        epoch_vq_loss = 0.0
        num_batches = len(train_data)
        
        start_time = time.time()
        
        for batch_idx, batch in enumerate(train_data):
            def loss_fn(model):
                x_recon, vq_loss, indices = model(batch)
                
                # Reconstruction loss (MSE)
                recon_loss = mx.mean((batch - x_recon) ** 2)
                
                # Total loss
                total_loss = recon_loss + vq_loss
                
                return total_loss, (recon_loss, vq_loss, x_recon, indices)
            
            # Compute gradients
            def loss_fn_simple(model):
                x_recon, vq_loss, indices = model(batch)
                recon_loss = mx.mean((batch - x_recon) ** 2)
                total_loss = recon_loss + vq_loss
                return total_loss
            
            loss_and_grad_fn = nn.value_and_grad(loss_fn_simple)
            total_loss, grads = loss_and_grad_fn(model)
            
            # Compute auxiliary values for logging
            with mx.no_grad():
                x_recon, vq_loss, indices = model(batch)
                recon_loss = mx.mean((batch - x_recon) ** 2)
            
            # Update parameters
            optimizer.update(model, grads)
            mx.eval(model.parameters())
            
            # Accumulate losses
            epoch_recon_loss += recon_loss.item()
            epoch_vq_loss += vq_loss.item()
            
            # Print progress
            if batch_idx % 10 == 0:
                print(f"  Batch {batch_idx}/{num_batches}: "
                      f"Recon={recon_loss.item():.4f}, VQ={vq_loss.item():.4f}")
        
        # Epoch summary
        avg_recon_loss = epoch_recon_loss / num_batches
        avg_vq_loss = epoch_vq_loss / num_batches
        epoch_time = time.time() - start_time
        
        print(f"Epoch {epoch+1}/{num_epochs} completed in {epoch_time:.2f}s")
        print(f"  Average Reconstruction Loss: {avg_recon_loss:.4f}")
        print(f"  Average VQ Loss: {avg_vq_loss:.4f}")
        print()
    
    # Test reconstruction on a sample
    print("Testing reconstruction...")
    test_batch = train_data[0][:4]  # Take first 4 samples
    
    with mx.no_grad():
        x_recon, vq_loss, indices = model(test_batch)
        test_recon_loss = mx.mean((test_batch - x_recon) ** 2)
        
        print(f"Test Reconstruction Loss: {test_recon_loss.item():.4f}")
        print(f"Test VQ Loss: {vq_loss.item():.4f}")
        
        # Print some statistics
        print(f"Input range: [{test_batch.min().item():.3f}, {test_batch.max().item():.3f}]")
        print(f"Reconstruction range: [{x_recon.min().item():.3f}, {x_recon.max().item():.3f}]")
        print(f"Unique codebook indices used: {len(mx.unique(indices))}")
    
    print("Training completed successfully!")
    
    return model


def benchmark_performance():
    """Benchmark the performance of VQ-VAE operations."""
    print("\n" + "="*50)
    print("PERFORMANCE BENCHMARK")
    print("="*50)
    
    # Test different batch sizes
    batch_sizes = [1, 4, 8, 16]
    latent_dim = 64
    codebook_size = 512
    
    for batch_size in batch_sizes:
        print(f"\nBatch size: {batch_size}")
        
        # Create model
        model = VQVAE(latent_dim=latent_dim, codebook_size=codebook_size)
        
        # Create test data
        test_input = mx.random.normal((batch_size, 1, 28, 28))
        
        # Warmup
        for _ in range(3):
            _ = model(test_input)
            mx.eval(_)
        
        # Benchmark forward pass
        num_runs = 10
        start_time = time.time()
        
        for _ in range(num_runs):
            x_recon, vq_loss, indices = model(test_input)
            mx.eval(x_recon, vq_loss, indices)
        
        avg_time = (time.time() - start_time) / num_runs
        throughput = batch_size / avg_time
        
        print(f"  Forward pass: {avg_time*1000:.2f}ms ({throughput:.1f} samples/sec)")
        
        # Memory usage (approximate)
        def estimate_memory_mb():
            total_params = sum(p.size for p in model.parameters())
            activation_size = batch_size * 28 * 28 * 4  # Input
            activation_size += batch_size * latent_dim * 7 * 7 * 4  # Latent
            activation_size += codebook_size * latent_dim * 4  # Codebook
            return (total_params * 4 + activation_size) / (1024 * 1024)
        
        print(f"  Estimated memory: {estimate_memory_mb():.1f} MB")


if __name__ == "__main__":
    print("Vector Quantize MLX - Fashion-MNIST Example")
    print("=" * 50)
    
    try:
        # Train the model
        model = train_vqvae()
        
        # Run performance benchmark
        benchmark_performance()
        
    except Exception as e:
        print(f"Error during execution: {e}")
        import traceback
        traceback.print_exc()
    
    print("\nExample completed!")
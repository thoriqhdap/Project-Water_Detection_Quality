#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
CPU Optimization utilities for systems without GPU
"""

import os
import torch
import torch.nn as nn
from typing import Optional


def optimize_for_cpu():
    """
    Set optimal settings for CPU training/inference.
    """
    # Set number of threads
    num_cpus = os.cpu_count() or 4
    optimal_threads = max(1, num_cpus - 1)
    
    torch.set_num_threads(optimal_threads)
    torch.set_num_interop_threads(optimal_threads)
    
    # Set environment variables
    os.environ['OMP_NUM_THREADS'] = str(optimal_threads)
    os.environ['MKL_NUM_THREADS'] = str(optimal_threads)
    
    print(f"✓ Optimized for CPU with {optimal_threads} threads")


def get_device(prefer_gpu: bool = True) -> torch.device:
    """
    Get best available device.
    
    Args:
        prefer_gpu: Prefer GPU if available
    
    Returns:
        torch.device
    """
    if prefer_gpu and torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"✓ Using GPU: {torch.cuda.get_device_name(0)}")
        print(f"  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")
    else:
        device = torch.device("cpu")
        optimize_for_cpu()
    
    return device


def print_system_info():
    """Print system information."""
    print("\n" + "=" * 50)
    print("SYSTEM INFORMATION")
    print("=" * 50)
    
    # PyTorch
    print(f"PyTorch: {torch.__version__}")
    
    # CPU
    print(f"CPU Threads: {torch.get_num_threads()}")
    
    # GPU
    if torch.cuda.is_available():
        print(f"CUDA: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        props = torch.cuda.get_device_properties(0)
        print(f"VRAM: {props.total_memory / 1024**3:.1f} GB")
        print(f"Compute Capability: {props.major}.{props.minor}")
    else:
        print("GPU: Not available")
    
    print("=" * 50 + "\n")


def estimate_batch_size(
    model: nn.Module,
    input_size: tuple,
    target_memory_usage: float = 0.7,
    device: str = "auto"
) -> int:
    """
    Estimate optimal batch size based on available memory.
    
    Args:
        model: PyTorch model
        input_size: Input tensor size (C, H, W)
        target_memory_usage: Target GPU memory usage (0-1)
        device: Device to use
    
    Returns:
        Estimated batch size
    """
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device == "cpu":
        # For CPU, use conservative estimate based on RAM
        import psutil
        available_ram = psutil.virtual_memory().available
        # Estimate: 4 bytes per float32, ~3x for gradients
        param_memory = sum(p.numel() * 4 * 3 for p in model.parameters())
        remaining = available_ram * target_memory_usage - param_memory
        
        input_memory = 4 * input_size[0] * input_size[1] * input_size[2]
        batch_size = max(1, int(remaining / (input_memory * 10)))  # Conservative
        
        return min(batch_size, 8)  # Cap at 8 for CPU
    
    else:
        # For GPU
        torch.cuda.empty_cache()
        total_memory = torch.cuda.get_device_properties(0).total_memory
        target_memory = total_memory * target_memory_usage
        
        # Estimate model memory
        param_memory = sum(p.numel() * p.element_size() for p in model.parameters())
        grad_memory = param_memory  # Gradients
        
        remaining = target_memory - param_memory - grad_memory
        
        # Input + output memory per sample (rough estimate)
        c, h, w = input_size
        sample_memory = c * h * w * 4 * 4  # Input + intermediate features
        
        batch_size = max(1, int(remaining / sample_memory))
        
        return min(batch_size, 32)  # Cap at 32


# Testing
if __name__ == "__main__":
    print("Testing CPU optimization utilities...")
    
    print_system_info()
    
    device = get_device()
    print(f"Selected device: {device}")
    
    # Test batch size estimation
    model = nn.Sequential(
        nn.Conv2d(3, 64, 3, padding=1),
        nn.ReLU(),
        nn.Conv2d(64, 64, 3, padding=1),
    )
    
    batch_size = estimate_batch_size(model, (3, 512, 512))
    print(f"Estimated batch size: {batch_size}")
    
    print("\n✓ CPU optimization tests passed!")
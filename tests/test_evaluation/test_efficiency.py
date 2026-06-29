"""Unit tests for efficiency benchmarking.
"""

import torch
import torch.nn as nn
import pytest
from src.evaluation.efficiency import count_flops, count_params, measure_latency, measure_memory

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.fc = nn.Linear(8, 2)
        
    def forward(self, image=None, dct_features=None):
        x = self.conv(image)
        x = x.mean(dim=(2, 3))
        return self.fc(x)

def test_flops_returns_nonzero():
    model = SimpleModel()
    input_shape = (1, 3, 32, 32)
    flops = count_flops(model, input_shape)
    assert flops > 0

def test_params_count():
    model = SimpleModel()
    # conv: (3*3*3*8) + 8 = 224
    # fc: (8*2) + 2 = 18
    # total: 242
    params = count_params(model)
    assert params == 242

def test_latency_returns_three_keys():
    model = SimpleModel()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    results = measure_latency(model, (1, 3, 32, 32), device=device, warmup=2, iters=5)
    
    assert "mean_ms" in results
    assert "std_ms" in results
    assert "p95_ms" in results
    assert results["mean_ms"] > 0

def test_memory_returns_two_keys():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
        
    model = SimpleModel()
    results = measure_memory(model, (1, 3, 32, 32))
    
    assert "peak_mb" in results
    assert "allocated_mb" in results

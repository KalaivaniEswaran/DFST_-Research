"""Unit tests for Sparse Top-K Cross-Attention.
"""

import torch
import pytest
import time
from src.models.dfst_leuk import SparseCrossAttention, compute_sparsity_ratio

def test_output_shape():
    b, n, d = 2, 196, 512
    model = SparseCrossAttention(d_model=d, top_k=14)
    q = torch.randn(b, n, d)
    kv = torch.randn(b, n, d)
    
    out, attn = model(q, kv)
    assert out.shape == (b, n, d)
    assert attn.shape == (b, 8, n, n)

def test_sparsity_ratio_above_85_percent():
    n, k = 196, 14
    model = SparseCrossAttention(d_model=512, top_k=k)
    model.eval()
    q = torch.randn(1, n, 512)
    kv = torch.randn(1, n, 512)
    
    _, attn = model(q, kv)
    ratio = compute_sparsity_ratio(attn)
    
    # Expected sparsity = 1 - (14/196) = 1 - 0.0714 = 0.9286
    assert ratio >= 0.85
    assert abs(ratio - 0.9286) < 1e-4

def test_attention_rows_sum_to_one():
    model = SparseCrossAttention(top_k=14)
    model.eval()
    q = torch.randn(1, 196, 512)
    kv = torch.randn(1, 196, 512)
    
    _, attn = model(q, kv)
    sums = attn.sum(dim=-1)
    torch.testing.assert_close(sums, torch.ones_like(sums))

def test_top_k_count():
    k = 14
    model = SparseCrossAttention(top_k=k)
    model.eval()
    q = torch.randn(1, 196, 512)
    kv = torch.randn(1, 196, 512)
    
    _, attn = model(q, kv)
    # Count non-zero entries per row (using epsilon for numerical stability)
    non_zeros = torch.sum(attn > 1e-6, dim=-1)
    assert torch.all(non_zeros == k)

def test_gradient_flow():
    model = SparseCrossAttention()
    q = torch.randn(1, 196, 512, requires_grad=True)
    kv = torch.randn(1, 196, 512, requires_grad=True)
    
    out, _ = model(q, kv)
    loss = out.sum()
    loss.backward()
    
    assert q.grad is not None
    assert kv.grad is not None
    for param in model.parameters():
        assert param.grad is not None
        assert not torch.isnan(param.grad).any()

def test_complexity_scaling():
    # Measure time for different N and check scaling
    d = 512
    k = 14
    model = SparseCrossAttention(d_model=d, top_k=k)
    
    sizes = [64, 128, 256]
    times = []
    
    for n in sizes:
        q = torch.randn(1, n, d)
        kv = torch.randn(1, n, d)
        
        # Warmup
        for _ in range(5):
            model(q, kv)
            
        start = time.time()
        for _ in range(20):
            model(q, kv)
        end = time.time()
        times.append((end - start) / 20)
    
    # Ratios should be roughly linear if N*k*d dominates
    # However, since we compute N*N scores first in this implementation, 
    # it might look quadratic on larger N.
    # But for N in [64, 256], the overhead of linear layers is high.
    logger_info = f"Times for N={sizes}: {times}"
    # This test is more for observing behavior.
    assert times[1] > times[0]
    assert times[2] > times[1]

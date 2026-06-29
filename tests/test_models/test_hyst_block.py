"""Unit tests for the HyST block.
"""

import torch
import pytest
from src.models.dfst_leuk import HySTBlock

def test_block_forward_shape():
    b, n, d = 2, 196, 512
    model = HySTBlock(d_model=d)
    s = torch.randn(b, n, d)
    f = torch.randn(b, n, d)
    
    s_out, f_out = model(s, f)
    assert s_out.shape == (b, n, d)
    assert f_out.shape == (b, n, d)

def test_residual_pathway_preserves_dim():
    model = HySTBlock(d_model=512)
    s = torch.zeros(1, 196, 512)
    f = torch.zeros(1, 196, 512)
    
    s_out, f_out = model(s, f)
    assert s_out.shape == (1, 196, 512)
    assert f_out.shape == (1, 196, 512)

def test_no_information_leakage():
    # If freq is zero, spatial should still pass through residual pathways
    model = HySTBlock(d_model=512)
    s = torch.randn(1, 196, 512)
    f = torch.zeros(1, 196, 512)
    
    s_out, f_out = model(s, f)
    # spatial output should be non-zero and influenced by spatial input
    assert torch.norm(s_out) > 0
    assert not torch.allclose(s_out, s) # should have changed due to self-attn and MLP

def test_parameter_count_within_expected_range():
    model = HySTBlock(d_model=512)
    params = sum(p.numel() for p in model.parameters())
    # Expected: 
    # 2 MultiheadAttn: 2 * 4 * (D*D) = 8 * D^2
    # 2 SparseCrossAttn: 2 * 4 * (D*D) = 8 * D^2
    # 2 MLP: 2 * 2 * (D * 4D) = 16 * D^2
    # Total roughly 32 * D^2 = 32 * 262144 = 8.3M
    assert 5_000_000 < params < 15_000_000

def test_amp_compatible():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available for AMP test")
        
    model = HySTBlock().cuda()
    s = torch.randn(1, 196, 512).cuda()
    f = torch.randn(1, 196, 512).cuda()
    
    with torch.cuda.amp.autocast():
        s_out, f_out = model(s, f)
        
    assert s_out.dtype in [torch.float16, torch.bfloat16]
    assert f_out.dtype in [torch.float16, torch.bfloat16]

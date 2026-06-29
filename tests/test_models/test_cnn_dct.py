"""Unit tests for the CNN-DCT only baseline.
"""

import torch
import pytest
from src.models.baselines.cnn_dct import CNNDCTOnly

def test_cnn_dct_forward_shape():
    b, n, k = 4, 196, 35
    model = CNNDCTOnly(num_classes=2)
    dct = torch.randn(b, n, k)
    
    out = model(dct)
    assert out.shape == (4, 2)
    assert not torch.isnan(out).any()

def test_param_count_under_2M():
    model = CNNDCTOnly()
    params = sum(p.numel() for p in model.parameters())
    # Expected: 
    # Conv1: 32*1*3*3 = 288
    # Conv2: 64*32*3*3 = 18.4k
    # Conv3: 128*64*3*3 = 73.7k
    # Linear: 128*2 = 256
    # Total is well under 1M.
    assert params < 2_000_000
    print(f"CNN-DCT Parameters: {params}")

def test_log_prob_sums_to_one():
    model = CNNDCTOnly()
    dct = torch.randn(1, 196, 35)
    out = model(dct)
    probs = torch.exp(out)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(1))

"""Unit tests for DCT feature extraction.
"""

import torch
import numpy as np
from scipy.fft import dctn, idctn
import pytest
from loguru import logger
from src.data.dct_features import (
    zigzag_indices, 
    compute_dct_features, 
    DCT_TOP_K
)

def test_dct_orthonormality():
    # Verify that dctn with norm='ortho' is its own inverse for a random block
    block = np.random.randn(16, 16)
    dct_block = dctn(block, norm='ortho')
    idct_block = idctn(dct_block, norm='ortho')
    np.testing.assert_array_almost_equal(block, idct_block)

def test_zigzag_first_indices_are_lowfreq():
    # User's spec: indices[:5] == [(0,0),(0,1),(1,0),(2,0),(1,1)]
    # Standard zigzag order:
    # 0: (0,0)
    # 1: (0,1), (1,0)
    # 2: (2,0), (1,1), (0,2)
    # Total: (0,0), (0,1), (1,0), (2,0), (1,1), (0,2)...
    indices = zigzag_indices(16)
    expected_5 = [(0,0), (0,1), (1,0), (2,0), (1,1)]
    assert indices[:5] == expected_5

def test_top_k_shape():
    # input (1, 196, 16*16*3) -> output (1, 196, 35)
    patches = torch.randn(1, 196, 16*16*3)
    features = compute_dct_features(patches, top_k=35)
    assert features.shape == (1, 196, 35)

def test_log_scale_finite():
    # Ensure no NaN/Inf even with zero or large values
    patches = torch.zeros(1, 1, 16*16*3)
    features = compute_dct_features(patches)
    assert torch.all(torch.isfinite(features))
    assert torch.all(features == 0)
    
    patches = torch.randn(1, 1, 16*16*3) * 1e6
    features = compute_dct_features(patches)
    assert torch.all(torch.isfinite(features))

def test_dct_stain_robustness():
    """Proves that log-DCT magnitude is more invariant than raw pixels to color shifts."""
    # 1. Create a base patch
    base_patch = torch.rand(1, 1, 16, 16, 3) * 0.5 + 0.2
    
    # 2. Apply a multiplicative color shift (e.g., gain on Red channel)
    shifted_patch = base_patch.clone()
    shifted_patch[..., 0] *= 1.2 # 20% shift on Red
    
    # 3. Compute features
    base_feat = compute_dct_features(base_patch)
    shifted_feat = compute_dct_features(shifted_patch)
    
    # 4. Measure relative deltas
    pixel_delta = torch.norm(base_patch - shifted_patch) / torch.norm(base_patch)
    feat_delta = torch.norm(base_feat - shifted_feat) / torch.norm(base_feat)
    
    # DCT features (especially in log-magnitude space) should be more stable
    # This is a heuristic test, but should hold for low-freq components
    logger.info(f"Pixel Delta: {pixel_delta:.4f}, DCT Feature Delta: {feat_delta:.4f}")
    assert feat_delta < pixel_delta

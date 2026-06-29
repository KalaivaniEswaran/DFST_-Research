"""Unit tests for patch extraction logic.
"""

import torch
import pytest
from src.data.patch_extraction import (
    extract_patches, 
    patches_to_image, 
    PATCH_SIZE, 
    NUM_PATCHES, 
    PATCH_DIM
)

def test_extract_patches_shape():
    # input (3, 224, 224) -> output (196, 768)
    img = torch.randn(3, 224, 224)
    patches = extract_patches(img)
    assert patches.shape == (NUM_PATCHES, PATCH_DIM)
    assert patches.shape == (196, 768)

def test_patches_to_image_roundtrip():
    # extract -> reconstruct -> close
    img = torch.randn(3, 224, 224)
    patches = extract_patches(img)
    reconstructed = patches_to_image(patches)
    
    assert reconstructed.shape == img.shape
    torch.testing.assert_close(reconstructed, img, atol=1e-5, rtol=1e-5)

def test_batched_extraction():
    # input (4, 3, 224, 224) -> output (4, 196, 768)
    batch = torch.randn(4, 3, 224, 224)
    patches = extract_patches(batch)
    assert patches.shape == (4, NUM_PATCHES, PATCH_DIM)

def test_einops_dimensions_match_spec():
    # Explicitly assert N == 196
    assert NUM_PATCHES == 196
    
    # Test with different patch size
    img = torch.randn(3, 224, 224)
    p_size = 32
    patches = extract_patches(img, patch_size=p_size)
    expected_n = (224 // p_size) ** 2
    assert patches.shape[0] == expected_n
    assert patches.shape[1] == p_size * p_size * 3

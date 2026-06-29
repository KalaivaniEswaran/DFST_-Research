"""Unit tests for spatial and frequency embedding streams.
"""

import torch
import pytest
from src.models.dfst_leuk import SpatialPatchEmbed, FrequencyPatchEmbed
from src.utils.constants import NUM_PATCHES, DCT_TOPK, D_MODEL

def test_spatial_output_shape():
    batch_size = 4
    model = SpatialPatchEmbed()
    x = torch.randn(batch_size, 3, 224, 224)
    out = model(x)
    assert out.shape == (batch_size, NUM_PATCHES, D_MODEL)

def test_frequency_output_shape():
    batch_size = 4
    model = FrequencyPatchEmbed()
    x = torch.randn(batch_size, NUM_PATCHES, DCT_TOPK)
    out = model(x)
    assert out.shape == (batch_size, NUM_PATCHES, D_MODEL)

def test_pos_embed_is_trainable():
    spatial = SpatialPatchEmbed()
    freq = FrequencyPatchEmbed()
    
    assert spatial.pos_embed.requires_grad is True
    assert freq.pos_embed.requires_grad is True
    assert spatial.pos_embed.shape == (1, NUM_PATCHES, D_MODEL)

def test_no_nan_inf():
    batch_size = 2
    spatial = SpatialPatchEmbed()
    freq = FrequencyPatchEmbed()
    
    x_s = torch.randn(batch_size, 3, 224, 224)
    x_f = torch.randn(batch_size, NUM_PATCHES, DCT_TOPK)
    
    out_s = spatial(x_s)
    out_f = freq(x_f)
    
    assert not torch.isnan(out_s).any()
    assert not torch.isinf(out_s).any()
    assert not torch.isnan(out_f).any()
    assert not torch.isinf(out_f).any()

def test_forward_pass_under_amp():
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available for AMP test")
        
    batch_size = 2
    spatial = SpatialPatchEmbed().cuda()
    freq = FrequencyPatchEmbed().cuda()
    
    x_s = torch.randn(batch_size, 3, 224, 224).cuda()
    x_f = torch.randn(batch_size, NUM_PATCHES, DCT_TOPK).cuda()
    
    with torch.cuda.amp.autocast():
        out_s = spatial(x_s)
        out_f = freq(x_f)
        
    assert out_s.dtype == torch.float16 or out_s.dtype == torch.bfloat16
    assert out_f.dtype == torch.float16 or out_f.dtype == torch.bfloat16

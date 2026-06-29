"""Unit tests for timm baselines.
"""

import torch
import pytest
from src.models.baselines.timm_baselines import build_timm_baseline, BASELINE_MODELS

@pytest.mark.parametrize("model_id, timm_name", BASELINE_MODELS.items())
def test_baseline_forward_shape(model_id, timm_name):
    # Use pretrained=False for fast testing
    model = build_timm_baseline(timm_name, pretrained=False)
    img = torch.randn(2, 3, 224, 224)
    
    out = model(img)
    assert out.shape == (2, 2)
    assert not torch.isnan(out).any()

@pytest.mark.parametrize("model_id, timm_name", BASELINE_MODELS.items())
def test_baseline_log_prob_sums_to_one(model_id, timm_name):
    model = build_timm_baseline(timm_name, pretrained=False)
    img = torch.randn(1, 3, 224, 224)
    
    out = model(img)
    probs = torch.exp(out)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(1))

def test_param_counts_approx():
    # Targets for num_classes=2
    targets = {
        "resnet50": 23.5e6,
        "vit_base_patch16_224": 86.2e6,
        "deit_small_patch16_224": 22.1e6,
        "efficientnet_b4": 17.6e6,
        "swin_tiny_patch4_window7_224": 27.5e6
    }
    
    for timm_name, target in targets.items():
        model = build_timm_baseline(timm_name, pretrained=False)
        params = sum(p.numel() for p in model.parameters())
        # Check within 5% tolerance as different timm versions might vary slightly
        diff = abs(params - target) / target
        assert diff < 0.05, f"{timm_name} params {params} too far from target {target}"

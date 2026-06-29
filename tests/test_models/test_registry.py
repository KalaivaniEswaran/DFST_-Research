"""Unit tests for the model registry.
"""

import pytest
from omegaconf import OmegaConf
from src.models.registry import build_model, needs_dct, needs_image

@pytest.fixture
def mock_cfg():
    return OmegaConf.create({
        "data": {"num_classes": 2},
        "model": {
            "name": "dfst_leuk",
            "d_model": 512,
            "num_heads": 8,
            "num_hyst_blocks": 6,
            "mlp_ratio": 4.0,
            "sparse_k": 14,
            "attn_dropout": 0.1,
            "pretrained": False
        }
    })

def test_registry_constructs_each_model(mock_cfg):
    models = [
        'dfst_leuk',
        'resnet50',
        'vit_base_patch16_224',
        'deit_small_patch16_224',
        'efficientnet_b4',
        'swin_tiny_patch4_window7_224',
        'cnn_dct',
        'dual_stream_cnn'
    ]
    
    for name in models:
        model = build_model(name, mock_cfg)
        assert model is not None
        assert isinstance(model, (pytest.importorskip("torch").nn.Module))

def test_needs_dct_correct():
    assert needs_dct('dfst_leuk') is True
    assert needs_dct('cnn_dct') is True
    assert needs_dct('dual_stream_cnn') is True
    assert needs_dct('resnet50') is False
    assert needs_dct('vit_base_patch16_224') is False

def test_needs_image_correct():
    assert needs_image('dfst_leuk') is True
    assert needs_image('resnet50') is True
    assert needs_image('cnn_dct') is False
    assert needs_image('dual_stream_cnn') is True

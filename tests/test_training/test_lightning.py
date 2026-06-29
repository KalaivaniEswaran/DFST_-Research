"""Unit tests for the Lightning module.
"""

import torch
import pytest
from omegaconf import OmegaConf
from src.training.lightning_module import DFSTLeukModule
from src.models.dfst_leuk import DFSTLeuk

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
            "attn_dropout": 0.1
        },
        "training": {
            "epochs": 10,
            "lr": 1e-4,
            "weight_decay": 0.05,
            "label_smoothing": 0.1
        }
    })

def test_module_training_step(mock_cfg):
    model = DFSTLeuk()
    module = DFSTLeukModule(model, mock_cfg)
    
    batch = {
        'image': torch.randn(2, 3, 224, 224),
        'dct': torch.randn(2, 196, 35),
        'label': torch.tensor([[0.9, 0.1], [0.1, 0.9]]) # soft labels
    }
    
    loss = module.training_step(batch, 0)
    assert loss > 0
    assert torch.isfinite(loss)

def test_module_validation_step(mock_cfg):
    model = DFSTLeuk()
    module = DFSTLeukModule(model, mock_cfg)
    
    batch = {
        'image': torch.randn(2, 3, 224, 224),
        'dct': torch.randn(2, 196, 35),
        'label': torch.tensor([0, 1]) # hard labels
    }
    
    module.validation_step(batch, 0)
    # Check if metrics are updated
    assert module.val_acc.compute() >= 0

def test_configure_optimizers(mock_cfg):
    model = DFSTLeuk()
    module = DFSTLeukModule(model, mock_cfg)
    
    config = module.configure_optimizers()
    assert 'optimizer' in config
    assert 'lr_scheduler' in config
    assert isinstance(config['optimizer'], torch.optim.AdamW)

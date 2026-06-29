"""Unit tests for optimizer and scheduler logic.
"""

import torch
import torch.nn as nn
import pytest
from omegaconf import OmegaConf
from src.training.optimizer import build_optimizer, build_scheduler

class MockModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 16, 3)
        self.norm = nn.LayerNorm(16)
        self.fc = nn.Linear(16, 2)

def test_no_weight_decay_on_bias_and_norm():
    model = MockModel()
    cfg = OmegaConf.create({"training": {"lr": 1e-4, "weight_decay": 0.05}})
    optimizer = build_optimizer(model, cfg)
    
    # Check weight decay for each parameter group
    # group 0 is decay, group 1 is no_decay
    decay_params = {p for p in optimizer.param_groups[0]['params']}
    no_decay_params = {p for p in optimizer.param_groups[1]['params']}
    
    # Bias and Norm weights/biases should be in no_decay
    assert model.conv.weight in decay_params
    assert model.conv.bias in no_decay_params
    assert model.norm.weight in no_decay_params
    assert model.norm.bias in no_decay_params
    assert model.fc.weight in decay_params
    assert model.fc.bias in no_decay_params
    
    assert optimizer.param_groups[0]['weight_decay'] == 0.05
    assert optimizer.param_groups[1]['weight_decay'] == 0.0

def test_lr_warmup_then_cosine_shape():
    model = MockModel()
    cfg = OmegaConf.create({
        "training": {
            "epochs": 10,
            "warmup_epochs": 2,
            "lr": 1e-3
        }
    })
    optimizer = build_optimizer(model, cfg)
    steps_per_epoch = 10
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch)
    
    lrs = []
    # Total steps = 100. Warmup = 20 steps.
    for _ in range(100):
        lrs.append(optimizer.param_groups[0]['lr'])
        scheduler.step()
        
    # 1. Warmup check: first 20 steps should be increasing
    assert all(lrs[i] < lrs[i+1] for i in range(19))
    
    # 2. Peak check: step 20 should be near max LR
    assert abs(lrs[20] - 1e-3) < 1e-5
    
    # 3. Cosine check: remaining steps should be decreasing
    assert all(lrs[i] > lrs[i+1] for i in range(21, 99))
    
    # 4. Final check: should end near eta_min=1e-6
    assert lrs[-1] < 1e-5

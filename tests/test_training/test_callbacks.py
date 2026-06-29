"""Unit tests for custom training callbacks.
"""

import os
import torch
import torch.nn as nn
import pytest
from unittest.mock import MagicMock
from src.training.callbacks import EMA, EarlyStoppingCustom, ModelCheckpointCustom

class MockModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.param = nn.Parameter(torch.ones(1))

class MockModule:
    def __init__(self):
        self.model = MockModel()

def test_ema_decay_correctly_tracks_weighted_average():
    module = MockModule()
    ema = EMA(decay=0.9)
    
    # Init
    ema.on_train_start(None, module)
    assert torch.equal(ema.shadow['param'], torch.ones(1))
    
    # Update: param becomes 2.0
    module.model.param.data.fill_(2.0)
    ema.on_train_batch_end(None, module, None, None, 0)
    
    # shadow = 0.9 * 1.0 + 0.1 * 2.0 = 1.1
    assert torch.allclose(ema.shadow['param'], torch.tensor([1.1]))
    
    # Check swap
    ema.on_validation_start(None, module)
    assert torch.allclose(module.model.param, torch.tensor([1.1]))
    
    # Check restore
    ema.on_validation_end(None, module)
    assert torch.allclose(module.model.param, torch.tensor([2.0]))

def test_early_stop_triggers_after_patience():
    trainer = MagicMock()
    trainer.callback_metrics = {'val/f1': torch.tensor(0.5)}
    trainer.should_stop = False
    
    es = EarlyStoppingCustom(monitor='val/f1', patience=2, mode='max')
    
    # No improvement
    es.on_validation_end(trainer, None) # wait=1 (first time it sets best_score=0.5, wait=0)
    assert trainer.should_stop is False
    
    trainer.callback_metrics = {'val/f1': torch.tensor(0.4)}
    es.on_validation_end(trainer, None) # wait=1
    assert trainer.should_stop is False
    
    es.on_validation_end(trainer, None) # wait=2
    assert trainer.should_stop is True

def test_checkpoint_files_written(tmp_path):
    # Setup paths
    run_name = "test_run"
    checkpoint_dir = tmp_path / "outputs" / "checkpoints" / run_name
    
    module = MockModule()
    trainer = MagicMock()
    trainer.callback_metrics = {'val/f1': torch.tensor(0.8)}
    
    checkpoint = ModelCheckpointCustom(run_name=run_name)
    # Override base_dir for testing
    checkpoint.base_dir = str(checkpoint_dir)
    os.makedirs(checkpoint.base_dir, exist_ok=True)
    
    checkpoint.on_validation_end(trainer, module)
    
    assert os.path.exists(os.path.join(checkpoint.base_dir, "best.pt"))
    assert os.path.exists(os.path.join(checkpoint.base_dir, "last.pt"))

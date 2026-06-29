"""Smoke tests for the full training pipeline.
"""

import torch
import pytest
from omegaconf import OmegaConf
from src.training.train import main
from unittest.mock import patch, MagicMock

@pytest.fixture
def mock_cfg():
    return OmegaConf.create({
        "seed": 42,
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
            "run_name": "test",
            "epochs": 2,
            "batch_size": 2,
            "num_workers": 0,
            "lr": 1e-4,
            "weight_decay": 0.05,
            "warmup_epochs": 1,
            "early_stop_patience": 5,
            "mixed_precision": False,
            "ema_decay": 0.999
        },
        "data": {
            "image_size": 224,
            "num_classes": 2,
            "manifest_path": "data/metadata/c_nmc_manifest_split.csv",
            "snam_manifest_path": "data/metadata/snam_manifest.csv"
        }
    })

@patch("src.training.train.LeukDataModule")
@patch("src.training.train.SummaryWriter")
@patch("src.training.train.logger")
def test_train_one_epoch_smoke(mock_logger, mock_writer, mock_dm_class, mock_cfg):
    # Setup mock dataloader
    mock_dm = mock_dm_class.return_value
    mock_loader = MagicMock()
    mock_loader.__len__.return_value = 1
    def get_iter():
        return iter([{
            'image': torch.randn(2, 3, 224, 224),
            'dct': torch.randn(2, 196, 35),
            'label': torch.tensor([0, 1])
        }])
    mock_loader.__iter__.side_effect = get_iter
    mock_dm.train_dataloader.return_value = mock_loader
    mock_dm.val_dataloader.return_value = mock_loader
    
    # Run main
    # We bypass hydra.main decorator by calling the function directly
    # But main is decorated. We can call main.undecorated or similar?
    # Hydra's @hydra.main can be bypassed in tests by passing the config directly if we use the underlying function.
    from src.training.train import main as train_func
    # hydra.main returns a function that takes no args if called from CLI,
    # but we can call the decorated function's __wrapped__ if needed.
    train_func.__wrapped__(mock_cfg)
    
    assert mock_logger.info.called

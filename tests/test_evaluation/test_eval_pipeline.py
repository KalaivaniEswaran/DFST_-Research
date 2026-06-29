"""Unit tests for the evaluation pipeline.
"""

import os
import torch
import pytest
from omegaconf import OmegaConf
from evaluate import main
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
            "mixed_precision": False,
            "batch_size": 2,
            "num_workers": 0,
            "run_name": "test"
        },
        "data": {
            "image_size": 224,
            "num_classes": 2,
            "manifest_path": "data/metadata/c_nmc_manifest_split.csv",
            "snam_manifest_path": "data/metadata/snam_manifest.csv"
        }
    })

@patch("evaluate.build_model")
@patch("evaluate.LeukDataModule")
@patch("evaluate.torch.load")
@patch("evaluate.plt.savefig")
def test_evaluate_smoke(mock_savefig, mock_load, mock_dm_class, mock_build_model, mock_cfg, tmp_path):
    # Setup paths to use tmp_path
    mock_cfg.training.run_name = "test_run"
    eval_dir = tmp_path / "outputs" / "eval" / "dfst_leuk_seed42"
    eval_dir.mkdir(parents=True, exist_ok=True)
    
    # We need to mock os.path.exists for the checkpoint path specifically
    with patch("evaluate.os.path.exists", return_value=True):
        mock_load.return_value = {} # Mock state dict
    
    mock_model = MagicMock()
    # Ensure it returns a real tensor when called
    mock_model.return_value = torch.tensor([[-0.1, -2.3], [-2.3, -0.1]])
    mock_model.to.return_value = mock_model
    mock_build_model.return_value = mock_model
    
    mock_dm = mock_dm_class.return_value
    mock_loader = MagicMock()
    mock_loader.__iter__.return_value = iter([{
        'image': torch.randn(2, 3, 224, 224),
        'dct': torch.randn(2, 196, 35),
        'label': torch.tensor([0, 1])
    }])
    mock_dm.test_dataloader.return_value = mock_loader
    
    # Run
    # Bypass hydra.main
    from evaluate import main as eval_func
    eval_func.__wrapped__(mock_cfg)
    
    assert mock_savefig.called

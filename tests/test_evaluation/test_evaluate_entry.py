"""Integration tests for the evaluation entrypoint.
"""

import torch
import pytest
from omegaconf import OmegaConf
from src.evaluation.evaluate import main as eval_main
from unittest.mock import patch, MagicMock

@pytest.fixture
def mock_cfg():
    return OmegaConf.create({
        "seed": 42,
        "model": {
            "name": "dfst_leuk",
            "d_model": 512,
            "num_heads": 8,
            "num_hyst_blocks": 1, # Small for speed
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

@patch("src.evaluation.evaluate.build_model")
@patch("src.evaluation.evaluate.LeukDataModule")
@patch("src.evaluation.evaluate.torch.load")
@patch("src.evaluation.evaluate.count_flops")
@patch("src.evaluation.evaluate.measure_latency")
@patch("src.evaluation.evaluate.measure_memory")
def test_evaluate_dfst_leuk_smoke(mock_mem, mock_lat, mock_flops, mock_load, mock_dm_class, mock_build_model, mock_cfg, tmp_path):
    # Setup mocks
    mock_load.return_value = {} # Mock state dict
    
    mock_model = MagicMock()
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
    
    mock_flops.return_value = 1000
    mock_lat.return_value = {"mean_ms": 15, "std_ms": 1, "p95_ms": 17}
    mock_mem.return_value = {"peak_mb": 100, "allocated_mb": 50}
    
    # Bypass hydra.main and mock Path.exists for the checkpoint specifically
    from pathlib import Path
    with patch.object(Path, "exists", autospec=True) as mock_exists:
        def side_effect(p):
            return True if "best.pt" in str(p) else False
        mock_exists.side_effect = side_effect
        
        with patch("src.evaluation.evaluate.pd.DataFrame.to_csv"):
            eval_main.__wrapped__(mock_cfg)
    
    assert mock_model.called

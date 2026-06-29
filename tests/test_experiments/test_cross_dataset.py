"""Unit tests for cross-dataset generalization experiment.
"""

import pytest
import torch
import pandas as pd
from omegaconf import OmegaConf
from src.experiments.cross_dataset import run_experiment
from unittest.mock import patch, MagicMock

@patch("src.experiments.cross_dataset.LeukDataModule")
@patch("src.experiments.cross_dataset.build_model")
@patch("src.experiments.cross_dataset.evaluate")
@patch("src.experiments.cross_dataset.fine_tune")
@patch("src.experiments.cross_dataset.plt.savefig")
def test_cross_dataset_smoke(mock_savefig, mock_ft, mock_eval, mock_build, mock_dm_class):
    # Setup mocks
    mock_eval.return_value = {"accuracy": 0.9, "f1_macro": 0.89, "roc_auc": 0.95}
    
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_build.return_value = mock_model
    
    mock_dm = mock_dm_class.return_value
    mock_ds = MagicMock()
    mock_ds.labels = [0] * 50 + [1] * 50
    mock_dm.test_ds = mock_ds
    
    cfg = OmegaConf.create({
        "seed": 42,
        "ft_epochs": 1, # Fast for smoke test
        "model": {"name": "dfst_leuk"},
        "training": {"batch_size": 2},
        "data": {
            "image_size": 224, "num_classes": 2,
            "manifest_path": "fake.csv", "snam_manifest_path": "fake.csv"
        }
    })
    
    with patch("src.experiments.cross_dataset.Path.mkdir"):
        with patch("src.experiments.cross_dataset.pd.DataFrame.to_csv") as mock_csv:
            run_experiment(cfg)
            assert mock_csv.called
            
    assert mock_eval.call_count == 4 # 2 models * (zero-shot + 10-shot)
    assert mock_ft.call_count == 2
    assert mock_savefig.called

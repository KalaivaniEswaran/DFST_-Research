"""Unit tests for Dataset and DataLoader functionality.
"""

import os
import torch
import pytest
from omegaconf import OmegaConf
from src.data.datasets import CNMCTrainDataset, SNAMTestDataset, build_dataloaders

@pytest.fixture
def mock_cfg():
    return OmegaConf.create({
        "num_workers": 0,
        "training": {
            "batch_size": 4
        }
    })

def test_cnmc_train_shapes():
    manifest = "data/metadata/c_nmc_manifest_split.csv"
    if not os.path.exists(manifest):
        pytest.skip("Manifest not found")
        
    ds = CNMCTrainDataset(manifest, split="train")
    sample = ds[0]
    
    assert "image" in sample
    assert "dct" in sample
    assert "label" in sample
    assert sample["image"].shape == (3, 450, 450) or sample["image"].shape == (3, 224, 224) # depends on raw size
    # Check shape contract
    assert sample["dct"].shape == (196, 35)
    assert isinstance(sample["label"], torch.Tensor)

def test_label_consistency():
    # C-NMC: 0=Normal, 1=ALL
    cnmc_manifest = "data/metadata/c_nmc_manifest_split.csv"
    if os.path.exists(cnmc_manifest):
        ds = CNMCTrainDataset(cnmc_manifest, split="train")
        # Check a few samples
        for i in range(min(10, len(ds))):
            assert ds[i]["label"] in [0, 1]

def test_snam_init_assertion():
    snam_manifest = "data/metadata/snam_manifest.csv"
    if os.path.exists(snam_manifest):
        with pytest.raises(AssertionError):
            SNAMTestDataset(snam_manifest, split="train")

def test_dataloader_iteration(mock_cfg):
    cnmc_manifest = "data/metadata/c_nmc_manifest_split.csv"
    snam_manifest = "data/metadata/snam_manifest.csv"
    
    if not (os.path.exists(cnmc_manifest) and os.path.exists(snam_manifest)):
        pytest.skip("Manifests not found")
        
    loaders = build_dataloaders(mock_cfg)
    
    for name, loader in loaders.items():
        batch = next(iter(loader))
        assert "image" in batch
        assert "dct" in batch
        assert "label" in batch
        assert batch["image"].shape[0] == 4
        assert batch["label"].dtype == torch.long

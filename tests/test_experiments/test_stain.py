"""Unit tests for stain robustness experiment.
"""

import pytest
import pandas as pd
from omegaconf import OmegaConf
from src.experiments.stain_robustness import main
from unittest.mock import patch, MagicMock

@patch("src.experiments.stain_robustness.LeukDataModule")
@patch("src.experiments.stain_robustness.build_model")
@patch("src.experiments.stain_robustness.run_robustness_eval")
@patch("src.experiments.stain_robustness.plt.savefig")
def test_robustness_smoke(mock_savefig, mock_eval, mock_build, mock_dm_class):
    # Setup mocks
    # Return 0.98 for clean, 0.97 for perturbed for DFST-Leuk
    # Return 0.95 for clean, 0.90 for perturbed for others
    def side_effect(model, loader, device, cfg):
        if cfg.model.name == "dfst_leuk":
            # Check if loader is the clean one (dm.test_dataloader())
            # In our main(), we call clean then 8 perturbed.
            # We can use a counter.
            if not hasattr(side_effect, 'count_leuk'): side_effect.count_leuk = 0
            side_effect.count_leuk += 1
            return 0.98 if side_effect.count_leuk == 1 else 0.97
        else:
            if not hasattr(side_effect, 'count_other'): side_effect.count_other = 0
            side_effect.count_other += 1
            # Clean is 1st, 10th, 19th call? No, per model.
            # Inside the loop: clean_acc, then for pt in perturbations (8 total).
            # So 1 clean + 8 perturbed = 9 calls per model.
            return 0.95 if (side_effect.count_other % 9) == 1 else 0.90
            
    mock_eval.side_effect = side_effect
    
    mock_model = MagicMock()
    mock_model.to.return_value = mock_model
    mock_build.return_value = mock_model
    
    mock_dm = mock_dm_class.return_value
    mock_ds = MagicMock()
    mock_ds.transform = None
    mock_ds.images_dict = {}
    mock_ds.manifest = pd.DataFrame()
    mock_dm.test_ds = mock_ds
    
    cfg = OmegaConf.create({
        "seed": 42,
        "model": {"name": "dfst_leuk"},
        "training": {"batch_size": 2},
        "data": {
            "image_size": 224, "num_classes": 2,
            "manifest_path": "fake.csv", "snam_manifest_path": "fake.csv"
        }
    })
    
    with patch("src.experiments.stain_robustness.Path.mkdir"):
        saved_dfs = []
        def mock_to_csv(self, *args, **kwargs):
            saved_dfs.append(self)
            
        with patch("src.experiments.stain_robustness.pd.DataFrame.to_csv", autospec=True, side_effect=mock_to_csv):
            main()
            assert len(saved_dfs) > 0
            df = saved_dfs[0]
            
            leuk_drops = df[df["model"] == "dfst_leuk"]["drop"]
            assert (leuk_drops < 0.02).all()
            
    assert mock_savefig.called

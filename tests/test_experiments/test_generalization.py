"""Unit tests for cross-dataset generalization logic.
"""

import pytest
import pandas as pd
import numpy as np
from src.experiments.generalization import main
from unittest.mock import patch, MagicMock

@patch("src.experiments.generalization.evaluate_model_on_split")
@patch("src.experiments.generalization.plt.savefig")
def test_generalization_gain_calculation(mock_savefig, mock_eval):
    # Mock accuracies
    # DFST-Leuk: Source=0.9, Target=0.85
    # ResNet50:  Source=0.8, Target=0.7
    # Gain: Source=0.1, Target=0.15
    def side_effect(model, dm, split, device, cfg):
        if cfg.model.name == "dfst_leuk":
            return 0.9 if split == "source" else 0.85
        else:
            return 0.8 if split == "source" else 0.7
            
    mock_eval.side_effect = side_effect
    
    with patch("src.experiments.generalization.Path.mkdir"):
        saved_dfs = []
        def mock_to_csv(self, *args, **kwargs):
            saved_dfs.append(self)
            
        with patch("src.experiments.generalization.pd.DataFrame.to_csv", autospec=True, side_effect=mock_to_csv):
            main()
            
            # Check if CSV was saved
            assert len(saved_dfs) > 0
            df_saved = saved_dfs[0]
            
            dual = df_saved[df_saved["model"] == "dfst_leuk"].iloc[0]
            spatial = df_saved[df_saved["model"] == "resnet50"].iloc[0]
            
            # Target gain (0.15) > Source gain (0.1) -> Transfer is clean
            assert (dual["target_acc"] - spatial["target_acc"]) >= 0
            
    assert mock_savefig.called

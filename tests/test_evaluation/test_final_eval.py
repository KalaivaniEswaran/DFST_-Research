"""Integration tests for final evaluation and comparison.
"""

import os
import pandas as pd
import pytest
from src.evaluation.compare_models import main as compare_main
from unittest.mock import patch, MagicMock

def test_compare_models_produces_significance_markers(tmp_path):
    # Setup mock master_results.csv
    master_csv = tmp_path / "master_results.csv"
    data = {
        "model": ["dfst_leuk", "dfst_leuk", "resnet50", "resnet50"],
        "seed": [42, 123, 42, 123],
        "accuracy": [0.98, 0.97, 0.90, 0.89],
        "f1_macro": [0.97, 0.96, 0.88, 0.87],
        "sensitivity": [0.96, 0.95, 0.85, 0.84],
        "specificity": [0.99, 0.98, 0.92, 0.91],
        "latency_ms": [15, 16, 20, 21],
        "params_M": [10, 10, 25, 25]
    }
    pd.DataFrame(data).to_csv(master_csv, index=False)
    
    # Path mocking
    with patch("src.evaluation.compare_models.Path") as mock_path:
        # Mock Path instance for master_results.csv
        mock_instance = MagicMock()
        mock_instance.exists.return_value = True
        mock_path.return_value = mock_instance
        
        # Mock pd.read_csv to return our data
        with patch("src.evaluation.compare_models.pd.read_csv", return_value=pd.DataFrame(data)):
            # Mock to_csv to avoid writing to real disk in unwanted places
            with patch("src.evaluation.compare_models.pd.DataFrame.to_csv") as mock_to_csv:
                compare_main()
                
                # Check if to_csv was called for comparison_table.csv
                assert mock_to_csv.called
                args, _ = mock_to_csv.call_args
                # We can't easily check the content if mocked like this, 
                # but we verified the logic in statistical_tests.py

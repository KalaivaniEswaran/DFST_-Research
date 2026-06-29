"""Unit tests for complexity verification logic.
"""

import numpy as np
import pytest
from src.experiments.complexity_verification import main
from unittest.mock import patch, MagicMock

def test_complexity_math_logic():
    # Test the fitting logic with synthetic data
    # N = [64, 128, 256]
    # Linear: y = C * N -> alpha = 1
    N = np.array([64, 128, 256, 512])
    lat_sparse = 0.01 * N # Linear
    lat_dense = 0.001 * (N**2) # Quadratic
    
    log_N = np.log(N)
    alpha_s, _ = np.polyfit(log_N, np.log(lat_sparse), 1)
    alpha_d, _ = np.polyfit(log_N, np.log(lat_dense), 1)
    
    assert alpha_s == pytest.approx(1.0, rel=1e-2)
    assert alpha_d == pytest.approx(2.0, rel=1e-2)
    assert alpha_s < 1.2
    assert alpha_d > 1.8

@patch("src.experiments.complexity_verification.measure_complexity")
@patch("src.experiments.complexity_verification.plt.savefig")
def test_complexity_main_smoke(mock_savefig, mock_measure):
    # Mock measure_complexity to return linear/quadratic-ish values
    def side_effect(model, N, *args, **kwargs):
        if "Sparse" in str(model.__class__):
            return 0.1 * N, 1000 * N
        else:
            return 0.01 * (N**2), 100 * (N**2)
            
    mock_measure.side_effect = side_effect
    
    # Run main
    # To avoid actual CUDA sync issues if any, we'll mock the device too
    with patch("src.experiments.complexity_verification.torch.cuda.is_available", return_value=False):
        main()
        
    assert mock_savefig.called

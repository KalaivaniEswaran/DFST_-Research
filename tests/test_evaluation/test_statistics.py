"""Unit tests for statistical validation functions.
"""

import numpy as np
import pytest
from src.evaluation.statistical_tests import (
    paired_ttest, bootstrap_ci, bonferroni_correct, significance_marker
)

def test_paired_ttest_significant_when_proposed_strictly_better():
    # Proposed is consistently better across 5 seeds
    scores_proposed = [0.95, 0.96, 0.94, 0.97, 0.95]
    scores_baseline = [0.90, 0.91, 0.89, 0.92, 0.90]
    
    t_stat, p_val = paired_ttest(scores_proposed, scores_baseline)
    
    assert t_stat > 0
    assert p_val < 0.05
    assert significance_marker(p_val) in ['*', '**', '***']

def test_bootstrap_ci_contains_point_estimate():
    y_true = np.array([0, 0, 1, 1] * 25) # 100 samples
    y_score = np.array([0, 0, 1, 1] * 25) # Perfect model
    
    def acc_fn(t, p): return np.mean(t == p)
    
    lower, upper = bootstrap_ci(y_true, y_score, acc_fn, n_resamples=100)
    
    # Perfect model should have CI around 1.0
    assert 0.9 <= lower <= 1.0
    assert 0.9 <= upper <= 1.0

def test_bonferroni_inflates_p_values_by_n():
    p_raw = [0.01, 0.05]
    n = 10
    p_adj = bonferroni_correct(p_raw, n)
    
    assert p_adj[0] == pytest.approx(0.1)
    assert p_adj[1] == pytest.approx(0.5)
    
    # Should clip to 1.0
    p_adj_large = bonferroni_correct([0.5], 10)
    assert p_adj_large[0] == 1.0

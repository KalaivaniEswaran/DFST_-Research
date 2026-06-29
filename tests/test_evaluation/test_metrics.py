"""Unit tests for evaluation metrics.
"""

import numpy as np
import pytest
from src.evaluation.metrics import (
    accuracy, f1_macro, roc_auc, sensitivity, 
    specificity, cohen_kappa, confusion, compute_all
)

def test_all_metrics_on_known_input():
    # 0: Normal, 1: ALL
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_score = np.array([[0.9, 0.1], [0.2, 0.8], [0.7, 0.3], [0.1, 0.9]])
    
    metrics = compute_all(y_true, y_pred, y_score)
    
    # 2 correct, 2 wrong -> 0.5 accuracy
    assert metrics["accuracy"] == 0.5
    assert metrics["f1_macro"] == 0.5
    assert "roc_auc" in metrics
    assert 0 <= metrics["roc_auc"] <= 1.0

def test_confusion_diagonal_is_correct():
    y_true = np.array([0, 1, 2, 0, 1, 2])
    y_pred = np.array([0, 1, 2, 0, 1, 2])
    cm = confusion(y_true, y_pred)
    
    assert np.all(cm == np.diag([2, 2, 2]))

def test_sensitivity_specificity_binary():
    # TN=1, FP=0, FN=0, TP=1
    y_true = np.array([0, 1])
    y_pred = np.array([0, 1])
    
    assert sensitivity(y_true, y_pred) == 1.0
    assert specificity(y_true, y_pred) == 1.0
    
    # TN=1, FP=1, FN=1, TP=1 (Binary balanced)
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    assert sensitivity(y_true, y_pred) == 0.5
    assert specificity(y_true, y_pred) == 0.5

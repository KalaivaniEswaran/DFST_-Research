"""Unit tests for loss functions.
"""

import torch
import pytest
from src.training.losses import SoftTargetNLLLoss

def test_loss_finite_and_positive():
    criterion = SoftTargetNLLLoss(smoothing=0.0)
    # B=2, C=2
    log_probs = torch.log(torch.tensor([[0.8, 0.2], [0.1, 0.9]]))
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    
    loss = criterion(log_probs, targets)
    assert loss > 0
    assert torch.isfinite(loss)

def test_label_smoothing_reduces_max_class_target_below_one():
    # Smoothing = 0.1 on 2 classes
    # target 1.0 -> (1 - 0.1) = 0.9
    criterion = SoftTargetNLLLoss(smoothing=0.1, num_classes=2)
    log_probs = torch.randn(1, 2).log_softmax(dim=-1)
    targets = torch.tensor([0]) # index form
    
    # We can't easily check the internal true_dist without modifying code,
    # but we can check the loss value.
    # For index 0, log_prob = [log(0.9), log(0.1)], loss should be -log(0.9)
    log_probs_fixed = torch.tensor([[0.9, 0.1]]).log()
    loss = criterion(log_probs_fixed, targets)
    # loss = -(0.9 * log(0.9) + 0.1 * log(0.1))
    expected = -(0.9 * torch.log(torch.tensor(0.9)) + 0.1 * torch.log(torch.tensor(0.1)))
    torch.testing.assert_close(loss, expected)

def test_mixup_compatibility():
    criterion = SoftTargetNLLLoss()
    # Mixed targets from MixUp (lambda=0.7)
    # Class 0 and Class 1 mixed
    targets = torch.tensor([[0.7, 0.3], [0.4, 0.6]])
    log_probs = torch.randn(2, 2).log_softmax(dim=-1)
    
    loss = criterion(log_probs, targets)
    assert loss > 0
    assert torch.isfinite(loss)

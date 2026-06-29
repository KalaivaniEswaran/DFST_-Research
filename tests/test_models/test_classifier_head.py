"""Unit tests for the classifier head.
"""

import torch
import pytest
from src.models.dfst_leuk import ClassifierHead

def test_output_shape():
    b, n, d = 4, 196, 512
    num_classes = 2
    model = ClassifierHead(d_model=d, num_classes=num_classes)
    s = torch.randn(b, n, d)
    f = torch.randn(b, n, d)
    
    out = model(s, f)
    assert out.shape == (b, num_classes)

def test_output_is_log_prob():
    model = ClassifierHead()
    s = torch.randn(1, 196, 512)
    f = torch.randn(1, 196, 512)
    
    out = model(s, f)
    # exp(log_softmax) should sum to 1
    probs = torch.exp(out)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(1))

def test_zero_gradient_on_input_when_frozen():
    model = ClassifierHead()
    # Freeze model
    for p in model.parameters():
        p.requires_grad = False
        
    s = torch.randn(1, 196, 512, requires_grad=True)
    f = torch.randn(1, 196, 512, requires_grad=True)
    
    out = model(s, f)
    out.sum().backward()
    
    # Gradients should still flow to inputs even if model params are frozen
    assert s.grad is not None
    assert f.grad is not None

def test_dropout_active_in_training_mode_only():
    model = ClassifierHead(dropout=0.5)
    s = torch.randn(1, 196, 512)
    f = torch.randn(1, 196, 512)
    
    # In eval mode, output should be deterministic
    model.eval()
    out1 = model(s, f)
    out2 = model(s, f)
    torch.testing.assert_close(out1, out2)
    
    # In training mode, dropout should cause variations (unless seeds are fixed)
    # We test by checking if dropout layer is training
    assert model.drop.training is False
    model.train()
    assert model.drop.training is True

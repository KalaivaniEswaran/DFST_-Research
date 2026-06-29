"""Unit tests for explainability modules.
"""

import torch
import torch.nn as nn
import pytest
import numpy as np
from src.evaluation.explainability import GradCAM, generate_spectral_saliency, overlay_heatmap

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, 3, padding=1)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(8, 2)
        
    def forward(self, image=None, dct_features=None):
        if image is not None:
            x = self.conv(image)
            x = self.gap(x).flatten(1)
            return self.fc(x)
        if dct_features is not None:
            return self.fc(dct_features.mean(dim=1).unsqueeze(-1).expand(-1, 8))

def test_gradcam_output_shape():
    model = SimpleModel()
    cam_gen = GradCAM(model, model.conv)
    
    input_batch = {'image': torch.randn(1, 3, 32, 32)}
    heatmap = cam_gen.generate(input_batch, class_idx=1)
    
    # SimpleModel conv output is 32x32 due to padding=1
    assert heatmap.shape == (32, 32)
    assert np.min(heatmap) >= 0
    assert np.max(heatmap) <= 1.0

def test_spectral_saliency_output_shape():
    # Mock a model that uses both streams
    class DualModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(196*35, 2)
        def forward(self, image=None, dct_features=None):
            return self.fc(dct_features.flatten(1))
            
    model = DualModel()
    input_batch = {'dct_features': torch.randn(1, 196, 35)}
    saliency = generate_spectral_saliency(model, input_batch, class_idx=0)
    
    assert saliency.shape == (14, 14)
    assert np.min(saliency) >= 0

def test_overlay_heatmap_dims():
    img = np.zeros((224, 224, 3), dtype=np.uint8)
    heatmap = np.random.rand(14, 14)
    
    overlayed = overlay_heatmap(img, heatmap)
    assert overlayed.shape == (224, 224, 3)
    assert overlayed.dtype == np.uint8

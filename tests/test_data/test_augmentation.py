"""Unit tests for augmentation and MixUp logic.
"""

import torch
import numpy as np
import pytest
from src.data.augmentation import (
    build_train_transform, 
    build_eval_transform, 
    MixUpCollator,
    IMAGENET_MEAN,
    IMAGENET_STD
)

@pytest.fixture
def mock_img():
    return np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)

def test_train_transform_output_shape(mock_img):
    tf = build_train_transform(image_size=224)
    out = tf(image=mock_img)["image"]
    assert out.shape == (3, 224, 224)
    assert isinstance(out, torch.Tensor)

def test_eval_transform_deterministic(mock_img):
    tf = build_eval_transform(image_size=224)
    out1 = tf(image=mock_img)["image"]
    out2 = tf(image=mock_img)["image"]
    torch.testing.assert_close(out1, out2)

def test_train_transform_random(mock_img):
    # This might flakes if random doesn't change much, but usually it does
    tf = build_train_transform(image_size=224)
    # Using different seeds
    torch.manual_seed(42)
    out1 = tf(image=mock_img)["image"]
    torch.manual_seed(43)
    out2 = tf(image=mock_img)["image"]
    
    # We expect some difference due to random crop/rotation
    assert not torch.allclose(out1, out2)

def test_mixup_lambda_range():
    collator = MixUpCollator(alpha=0.2, num_classes=2)
    batch = [
        {"image": torch.randn(3, 224, 224), "label": 0, "image_id": "1"},
        {"image": torch.randn(3, 224, 224), "label": 1, "image_id": "2"}
    ]
    out = collator(batch)
    lam = out["mixup_lam"].item()
    assert 0 <= lam <= 1

def test_mixup_label_shape():
    collator = MixUpCollator(alpha=0.2, num_classes=2)
    batch = [
        {"image": torch.randn(3, 224, 224), "label": 0, "image_id": "1"},
        {"image": torch.randn(3, 224, 224), "label": 1, "image_id": "2"}
    ]
    out = collator(batch)
    assert out["label"].shape == (2, 2)
    # Check that labels sum to 1
    assert torch.allclose(out["label"].sum(dim=1), torch.ones(2))

def test_normalize_range_after(mock_img):
    tf = build_eval_transform(image_size=224)
    out = tf(image=mock_img)["image"]
    
    # After normalization, mean should be roughly 0 and std roughly 1 
    # (depending on the image, but for random noise it's approximately true)
    # Better: check that values are not in [0,1]
    assert out.min() < 0 or out.max() > 1

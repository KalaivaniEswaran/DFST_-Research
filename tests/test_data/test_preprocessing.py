"""Unit tests for preprocessing pipeline.
"""

import os
import numpy as np
import cv2
import pytest
from src.data.preprocessing import (
    resize_image, 
    enhance_contrast_clahe, 
    quality_control_pass, 
    segment_cells,
    full_image_pipeline
)

@pytest.fixture
def mock_image():
    # Create a 450x450 RGB image with some structure
    img = np.zeros((450, 450, 3), dtype=np.uint8)
    cv2.circle(img, (225, 225), 50, (200, 150, 150), -1) # "Cell"
    cv2.circle(img, (225, 225), 20, (100, 50, 50), -1)   # "Nucleus"
    return img

def test_resize_shape(mock_image):
    resized = resize_image(mock_image, size=224)
    assert resized.shape == (224, 224, 3)

def test_clahe_increases_local_contrast():
    # Flat image with minor gradient
    flat = np.full((224, 224, 3), 128, dtype=np.uint8)
    flat[100:120, 100:120] = 130
    
    enhanced = enhance_contrast_clahe(flat)
    assert np.var(enhanced) > np.var(flat)

def test_qc_drops_blurry(mock_image):
    mask = np.ones((450, 450), dtype=np.uint8)
    # Sharp image should pass (depending on thresholds, but let's test the logic)
    # Blurry version
    blurry = cv2.GaussianBlur(mock_image, (51, 51), 30)
    passed = quality_control_pass(blurry, mask, seg_conf=0.9, min_blur=100.0)
    assert passed is False

def test_segmentation_confidence(mock_image):
    mask, conf = segment_cells(mock_image)
    assert 0 <= conf <= 1.0
    assert mask.shape == (450, 450)

def test_pipeline_idempotent(mock_image):
    ref_path = "Dataset/C-NMC_Leukemia/training_data/fold_0/all/UID_11_10_1_all.bmp"
    if not os.path.exists(ref_path):
        pytest.skip("Reference image not found for idempotency test")
        
    res1 = full_image_pipeline(mock_image, ref_path)
    res2 = full_image_pipeline(mock_image, ref_path)
    
    np.testing.assert_array_almost_equal(res1['image'], res2['image'])
    np.testing.assert_array_equal(res1['mask'], res2['mask'])
    assert res1['seg_conf'] == res2['seg_conf']

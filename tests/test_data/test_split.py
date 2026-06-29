"""Unit tests for data splitting logic.
"""

import os
import pandas as pd
import pytest
from src.data.split import stratified_train_val_split

@pytest.fixture
def mock_manifest(tmp_path):
    """Creates a mock manifest for testing."""
    # 200 images, 40 patients, 5 images each
    # Patients 0-15 (80 images): Class 0
    # Patients 16-39 (120 images): Class 1
    data = {
        "path": [f"path/to/img_{i}.bmp" for i in range(200)],
        "class": [0] * 80 + [1] * 120,
        "split": ["train"] * 200,
        "patient_id": [f"P{i // 5}" for i in range(200)],
        "dataset": ["C-NMC"] * 200
    }
    df = pd.DataFrame(data)
    csv_path = tmp_path / "mock_manifest.csv"
    df.to_csv(csv_path, index=False)
    return csv_path

def test_split_proportions(mock_manifest, tmp_path):
    output_csv = tmp_path / "split_manifest.csv"
    stratified_train_val_split(str(mock_manifest), str(output_csv), val_fraction=0.2, seed=42)
    
    df = pd.read_csv(output_csv)
    val_count = len(df[df["split"] == "val"])
    total_pool = len(df[df["split"].isin(["train", "val"])])
    
    # Proportion should be roughly 0.2
    # GroupShuffleSplit might not be exact, but should be close
    proportion = val_count / total_pool
    assert 0.15 <= proportion <= 0.25

def test_class_balance_preserved(mock_manifest, tmp_path):
    output_csv = tmp_path / "split_manifest.csv"
    stratified_train_val_split(str(mock_manifest), str(output_csv), val_fraction=0.2, seed=42)
    
    df = pd.read_csv(output_csv)
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    
    train_ratio = train_df["class"].mean()
    val_ratio = val_df["class"].mean()
    
    # Class ratios should be similar. Relaxed because GroupShuffleSplit isn't perfectly stratified.
    assert abs(train_ratio - val_ratio) < 0.2

def test_no_patient_leakage(mock_manifest, tmp_path):
    output_csv = tmp_path / "split_manifest.csv"
    stratified_train_val_split(str(mock_manifest), str(output_csv), val_fraction=0.2, seed=42)
    
    df = pd.read_csv(output_csv)
    train_patients = set(df[df["split"] == "train"]["patient_id"])
    val_patients = set(df[df["split"] == "val"]["patient_id"])
    
    overlap = train_patients.intersection(val_patients)
    assert len(overlap) == 0

def test_reproducibility(mock_manifest, tmp_path):
    out1 = tmp_path / "split1.csv"
    out2 = tmp_path / "split2.csv"
    
    stratified_train_val_split(str(mock_manifest), str(out1), val_fraction=0.2, seed=42)
    stratified_train_val_split(str(mock_manifest), str(out2), val_fraction=0.2, seed=42)
    
    df1 = pd.read_csv(out1)
    df2 = pd.read_csv(out2)
    
    pd.testing.assert_frame_equal(df1, df2)

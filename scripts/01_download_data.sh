#!/bin/bash
echo 'Running scripts/01_download_data.sh...'

# Build initial manifests
python src/data/build_manifest.py --dataset_dir "Dataset"

# Perform stratified/group split on C-NMC
python -m src.data.split \
    --input data/metadata/c_nmc_manifest.csv \
    --output data/metadata/c_nmc_manifest_split.csv \
    --val-fraction 0.2 --seed 42


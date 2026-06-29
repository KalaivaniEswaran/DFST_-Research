#!/usr/bin/env bash
set -euo pipefail

# Preprocess C-NMC 2019
echo "Preprocessing C-NMC 2019..."
python -m src.data.preprocess_all \
    --input-manifest data/metadata/c_nmc_manifest_split.csv \
    --output-dir data/processed/c_nmc \
    --num-workers 8

# Preprocess SNAM
echo "Preprocessing SNAM..."
python -m src.data.preprocess_all \
    --input-manifest data/metadata/snam_manifest.csv \
    --output-dir data/processed/snam \
    --num-workers 8

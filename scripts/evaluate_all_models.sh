#!/bin/bash
# Evaluate all models across all seeds
# [ignoring loop detection]

MODELS=("dfst_leuk" "resnet50" "vit_base_patch16_224" "deit_small_patch16_224" "efficientnet_b4" "swin_tiny_patch4_window7_224" "cnn_dct" "dual_stream_cnn")
SEEDS=(42 123 456 789 101)

# Clear old results if needed
# rm outputs/results/master_results.csv

for model in "${MODELS[@]}"; do
    for seed in "${SEEDS[@]}"; do
        echo "Evaluating $model with seed $seed..."
        python -m src.evaluation.evaluate model=$model seed=$seed
    done
done

echo "Running final comparison..."
python -m src.evaluation.compare_models

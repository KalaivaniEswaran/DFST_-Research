#!/bin/bash
# Hyperparameter sweep for DFST-Leuk using Optuna
# [ignoring loop detection]

python -m src.training.sweep --multirun \
    hydra/sweeper=optuna \
    hydra.sweeper.n_trials=30 \
    hydra.sweeper.direction=maximize \
    model=dfst_leuk \
    training.lr=1e-5,5e-5,1e-4,5e-4 \
    training.weight_decay=0.01,0.05,0.1 \
    model.attn_dropout=0.1,0.2,0.3 \
    training.batch_size=16,32,64 \
    model.sparse_k=7,14,28 \
    model.num_hyst_blocks=4,6,8

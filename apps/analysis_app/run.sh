#!/bin/bash
# This script runs the stage1 retrieval web app for the THINGS-EEG analysis.

# Checkpoint and data paths
CHECKPOINT_PATH="..."
TRAIN_CONFIG_PATH=""  # optional, auto-resolved from checkpoint dir when empty
IMAGE_SET_DIR="./data/things_eeg/image_set"
SPLIT="test"          # train | test
BATCH_SIZE=200
SEED=42
DEVICE="cuda:0"

# Default retrieval parameters
DEFAULT_TOP_K=10
DEFAULT_W_HIGH=1.0
DEFAULT_W_LOW=1.0

# Server settings
HOST="0.0.0.0"
PORT=6480
DEBUG=""              # set DEBUG="--debug" to enable

if [ -z "$TRAIN_CONFIG_PATH" ]; then
    python -m apps.analysis_app.stage1_retrieval_webapp \
        --checkpoint_path "$CHECKPOINT_PATH" \
        --image_set_dir "$IMAGE_SET_DIR" \
        --split "$SPLIT" \
        --batch_size "$BATCH_SIZE" \
        --seed "$SEED" \
        --device "$DEVICE" \
        --default_top_k "$DEFAULT_TOP_K" \
        --default_w_high "$DEFAULT_W_HIGH" \
        --default_w_low "$DEFAULT_W_LOW" \
        --host "$HOST" \
        --port "$PORT" \
        $DEBUG
else
    python -m apps.analysis_app.stage1_retrieval_webapp \
        --checkpoint_path "$CHECKPOINT_PATH" \
        --train_config_path "$TRAIN_CONFIG_PATH" \
        --image_set_dir "$IMAGE_SET_DIR" \
        --split "$SPLIT" \
        --batch_size "$BATCH_SIZE" \
        --seed "$SEED" \
        --device "$DEVICE" \
        --default_top_k "$DEFAULT_TOP_K" \
        --default_w_high "$DEFAULT_W_HIGH" \
        --default_w_low "$DEFAULT_W_LOW" \
        --host "$HOST" \
        --port "$PORT" \
        $DEBUG
fi

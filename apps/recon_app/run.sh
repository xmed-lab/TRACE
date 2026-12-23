#!/bin/bash

# Launch the Stage-2 reconstruction analysis webapp as a python module.

# HF_HOME and TRANSFORMERS_CACHE
export HF_HOME="./cache/huggingface"
export TRANSFORMERS_CACHE="./cache/huggingface/transformers"
# Export TORCH_HOME
export TORCH_HOME="./cache/torch"

# Default CLI args
RECON_CKPT="FILL"
ALIGNMENT_CKPT="FILL"
TOP_K="900"
TOP_P="0.95"
BATCH_SIZE="16"
CFG_SCALE="1.5"
DEVICE="cuda:0"
HOST="0.0.0.0"
PORT="6480"
DEBUG="false"

# Forward user args (optional)
python -m apps.recon_app.recon_webapp \
    --recon_checkpoint "$RECON_CKPT" \
    --alignment_checkpoint "$ALIGNMENT_CKPT" \
    --top_k "$TOP_K" \
    --top_p "$TOP_P" \
    --batch_size "$BATCH_SIZE" \
    --cfg_scale "$CFG_SCALE" \
    --device "$DEVICE" \
    --host "$HOST" \
    --port "$PORT" \
    --debug "$DEBUG"

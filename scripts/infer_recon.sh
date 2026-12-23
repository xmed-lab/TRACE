#!/bin/bash
# Performs inference on full TRACE reconstruction network

# HF_HOME and TRANSFORMERS_CACHE
export HF_HOME="./cache/huggingface"
export TRANSFORMERS_CACHE="./cache/huggingface/transformers"
# Export TORCH_HOME
export TORCH_HOME="./cache/torch"

### Please fill the following info manually to perform inference
### Please make sure experiment info matches training settings.

# checkpoint INFO
RECON_CKPT="..."
ALIGNMENT_CKPT="..."
# subject (default is 8)
SUB_ID=8
# Must match the Stage-1 checkpoint: ATM | EEGNet | EEGProject | TSConv |
# EEGTransformer | Linear | ProjectWidth | LaBraM. Width / LaBraM settings are
# read from the Stage-1 train_config.json next to ALIGNMENT_CKPT.
EEG_ENCODER_TYPE="${EEG_ENCODER_TYPE:-EEGProject}"
RUN_DIR="$(dirname "$(dirname "$RECON_CKPT")")"
OUTPUT_DIR="${RUN_DIR}/infer"

# set experiment mode
# (default is TRACE's configuration)
EXPERIMENT_MODE="sos-high_atten-x_adaln-low"

# Must match what was used during training.
NORMALIZE_EMB=true
CROSS_ATTN_NUM_HEADS=4

# Per-scale cross-attention mask (optional, must match training if set).
USE_CROSS_GUIDANCE_PER_SCALE=""

CROSS_ARGS=(
    --cross_attn_num_heads "$CROSS_ATTN_NUM_HEADS"
)
if [[ -n "$USE_CROSS_GUIDANCE_PER_SCALE" ]]; then
    CROSS_ARGS+=(--use_cross_guidance_per_scale "$USE_CROSS_GUIDANCE_PER_SCALE")
fi

python infer_recon.py \
    --recon_checkpoint "$RECON_CKPT" \
    --alignment_checkpoint "$ALIGNMENT_CKPT" \
    --eeg_encoder_type "$EEG_ENCODER_TYPE" \
    --projector linear \
    --feature_dim 512 \
    --normalize_emb "$NORMALIZE_EMB" \
    --experiment_mode "$EXPERIMENT_MODE" \
    --test_subject_ids "$SUB_ID" \
    --eeg_data_dir ./data/things_eeg/preprocessed_eeg \
    --selected_channels P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2 \
    --time_window 0 250 \
    --image_set_dir ./data/things_eeg/image_set \
    --vae_ckpt ./data/pretrain_weights/vae_ch160v4096z32.pth \
    --var_ckpt ./data/pretrain_weights/var_d16.pth \
    --var_depth 16 \
    --batch_size 16 \
    --cfg_scale 1.5 \
    --top_k 900 \
    --top_p 0.95 \
    --skip_eval false \
    --output_dir "$OUTPUT_DIR" \
    "${CROSS_ARGS[@]}" \
    --device cuda

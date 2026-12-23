#!/bin/bash

# HF_HOME and TRANSFORMERS_CACHE
export HF_HOME="./cache/huggingface"
export TRANSFORMERS_CACHE="./cache/huggingface/transformers"
# Export TORCH_HOME
export TORCH_HOME="./cache/torch"

# Stage 2: Train VAR-based EEG-to-image reconstruction for Things-EEG.
# Set ALIGNMENT_CKPT to your Stage-1 checkpoint before running.

# set path to stage 1 alignment checkpoint
ALIGNMENT_CKPT="..."
# subject (default is 8)
SUB_ID=8
# Must match the Stage-1 checkpoint: ATM | EEGNet | EEGProject | TSConv |
# EEGTransformer | Linear | ProjectWidth | LaBraM. Width / LaBraM settings are
# read from the Stage-1 train_config.json next to ALIGNMENT_CKPT.
EEG_ENCODER_TYPE="${EEG_ENCODER_TYPE:-EEGProject}"

# set experiment mode
# (default is TRACE's configuration)
EXPERIMENT_MODE="sos-high_atten-x_adaln-low"

# L2-normalise both high_emb and low_emb after to_var_proj.
# Set to false only if your Stage-1 checkpoint was trained without normalisation.
NORMALIZE_EMB=true

# EEG encoder dropout (applied before ExperimentModule, training only)
HIGH_DROPOUT=0.0
LOW_DROPOUT=0.0

# Cross-attention configuration
CROSS_ATTN_NUM_HEADS=4
# Drop-out for attention weights
CROSS_ATTN_DROP=0.0

# Per-scale cross-attention mask: JSON array, one bool per scale (10 scales for var_d16).
# Leave empty to apply cross-attn at every scale.
# (example: [0, 1, 0 ...])
# '0' means no guidance at that scale
# if empty, guidance is applied to all
# shape: (scale,)
USE_CROSS_GUIDANCE_PER_SCALE=""

CROSS_ARGS=(
    --cross_attn_num_heads "$CROSS_ATTN_NUM_HEADS"
    --cross_attn_drop "$CROSS_ATTN_DROP"
)
if [[ -n "$USE_CROSS_GUIDANCE_PER_SCALE" ]]; then
    CROSS_ARGS+=(--use_cross_guidance_per_scale "$USE_CROSS_GUIDANCE_PER_SCALE")
fi

# Output directory
OUTPUT_DIR="./results/things_eeg/recon/sub-$(printf '%02d' $SUB_ID)"

python train_recon.py \
    --alignment_checkpoint "$ALIGNMENT_CKPT" \
    --eeg_encoder_type "$EEG_ENCODER_TYPE" \
    --projector linear \
    --feature_dim 512 \
    --freeze_high_encoder false \
    --freeze_low_encoder false \
    --normalize_emb "$NORMALIZE_EMB" \
    --experiment_mode "$EXPERIMENT_MODE" \
    --high_dropout "$HIGH_DROPOUT" \
    --low_dropout "$LOW_DROPOUT" \
    --train_subject_ids $SUB_ID \
    --test_subject_ids $SUB_ID \
    --eeg_data_dir ./data/things_eeg/preprocessed_eeg \
    --selected_channels P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2 \
    --time_window 0 250 \
    --data_average \
    --image_set_dir ./data/things_eeg/image_set \
    --vae_ckpt ./data/pretrain_weights/vae_ch160v4096z32.pth \
    --var_ckpt ./data/pretrain_weights/var_d16.pth \
    --var_depth 16 \
    --epochs 250 \
    --save_interval 50\
    --batch_size 32 \
    --lr 2e-4 \
    --warmup_epochs 20 \
    --weight_decay 0.05 \
    --label_smoothing 0.1 \
    --grad_clip 1.0 \
    --output_dir "$OUTPUT_DIR" \
    "${CROSS_ARGS[@]}" \
    --device cuda

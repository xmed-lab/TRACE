#!/bin/bash
# Stage 2 diffusion baseline inference ("w/o VAR (Brain-HIVE/diffusion)" ablation).
# See docs/diffusion_baseline.md for dependencies.
#
#   RECON_CKPT=<run>/checkpoints/checkpoint_epoch_150.pth UNCLIP_CKPT=/path/to/unclip6_epoch0_step110000.ckpt \
#   SGM_ROOT=/path/to/MindEyeV2/src/generative_models bash scripts/infer_recon_diffusion.sh
set -euo pipefail

# HF_HOME and TRANSFORMERS_CACHE
export HF_HOME="./cache/huggingface"
export TRANSFORMERS_CACHE="./cache/huggingface/transformers"
# Export TORCH_HOME
export TORCH_HOME="./cache/torch"

# Path to the trained recon checkpoint (.pth). This single checkpoint now holds
# the full diffusion module (EEG encoders + projectors + prior), so the Stage-1
# alignment checkpoint is no longer needed for inference.
RECON_CKPT="${RECON_CKPT:?Set RECON_CKPT to a diffusion recon checkpoint}"

# Path to the MindEyeV2 SDXL-unCLIP DiffusionEngine checkpoint used by generate().
UNCLIP_CKPT="${UNCLIP_CKPT:?Set UNCLIP_CKPT to unclip6_epoch0_step110000.ckpt}"
: "${SGM_ROOT:?Set SGM_ROOT to the MindEyeV2 generative_models directory that contains sgm/}"
export SGM_ROOT

SUB_ID="${SUB_ID:-8}"
EEG_ENCODER_TYPE="${EEG_ENCODER_TYPE:-EEGProject}"
RUN_DIR="$(dirname "$(dirname "$RECON_CKPT")")"
OUTPUT_DIR="${RUN_DIR}/infer"

# Must match what was used during training.
NORMALIZE_EMB=true

# Inference parameters
CFG_SCALE=5.0          # classifier-free guidance scale for the SDXL-unCLIP decoder
PRIOR_COND_SCALE=1.0   # CFG scale for the diffusion prior reverse chain (MindEyeV2 uses ~1)
NUM_INFERENCE_STEPS=50 # sampler steps for the SDXL-unCLIP decoder (paper A.14)

python infer_recon_diffusion.py \
    --recon_checkpoint "$RECON_CKPT" \
    --unclip_ckpt_path "$UNCLIP_CKPT" \
    --eeg_encoder_type "$EEG_ENCODER_TYPE" \
    --projector linear \
    --feature_dim 512 \
    --normalize_emb "$NORMALIZE_EMB" \
    --test_subject_ids "$SUB_ID" \
    --eeg_data_dir ./data/things_eeg/preprocessed_eeg \
    --selected_channels P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2 \
    --time_window 0 250 \
    --image_set_dir ./data/things_eeg/image_set \
    --batch_size 4 \
    --cfg_scale "$CFG_SCALE" \
    --prior_cond_scale "$PRIOR_COND_SCALE" \
    --num_inference_steps "$NUM_INFERENCE_STEPS" \
    --skip_eval false \
    --output_dir "$OUTPUT_DIR" \
    --device cuda

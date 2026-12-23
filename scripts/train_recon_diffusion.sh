#!/bin/bash

# HF_HOME and TRANSFORMERS_CACHE
export HF_HOME="./cache/huggingface"
export TRANSFORMERS_CACHE="./cache/huggingface/transformers"
# Export TORCH_HOME
export TORCH_HOME="./cache/torch"

# Stage 2 diffusion baseline ("w/o VAR (Brain-HIVE/diffusion)" ablation).
# TRACE itself uses scripts/train_recon.sh. See docs/diffusion_baseline.md for
# the external dependencies (OpenCLIP ViT-bigG-14 weights, MindEyeV2 sgm).
#
#   ALIGNMENT_CKPT=/path/to/stage1/checkpoint_fixed_H60_L100.pth bash scripts/train_recon_diffusion.sh

ALIGNMENT_CKPT="${ALIGNMENT_CKPT:?Set ALIGNMENT_CKPT to the Stage-1 checkpoint}"
SUB_ID="${SUB_ID:-8}"
SEED="${SEED:-42}"
# Must match the Stage-1 checkpoint (any encoder supported by train.py).
EEG_ENCODER_TYPE="${EEG_ENCODER_TYPE:-EEGProject}"

# L2-normalise both high_emb and low_emb before concatenation.
# Set to false only if your Stage-1 checkpoint was trained without normalisation.
NORMALIZE_EMB=true

# Diffusion prior config
PRIOR_DEPTH=6          # transformer depth of EEGPriorNetwork
PRIOR_DIM_HEAD=52      # per-head dimension (num_heads = CLIP_EMB_DIM / PRIOR_DIM_HEAD = 32)
TIMESTEPS=1000         # DDPM diffusion steps
BETA_SCHEDULE=linear   # 'linear' or 'cosine'
COND_SCALE=7.5         # default CFG scale (used at inference, not training)
BRAIN_COND_DROP=0.1    # CFG brain-conditioning dropout probability during training
IMAGE_COND_DROP=0.1    # CFG image-conditioning dropout probability during training
MLP_N_BLOCKS=4         # number of residual MLP blocks in brain_proj

# Optional: local directory to cache OpenCLIP weights
# Leave empty to use default HF_HOME cache.
CLIP_CACHE_DIR=""

CLIP_ARGS=()
if [[ -n "$CLIP_CACHE_DIR" ]]; then
    CLIP_ARGS+=(--clip_cache_dir "$CLIP_CACHE_DIR")
fi

# ── Multi-GPU (DDP) launch config ────────────────────────────────────────────
# NUM_GPUS controls how many GPUs to use on this node:
#   - >1  : launch with torchrun for DistributedDataParallel training.
#   - 1   : single-GPU run (plain `python`), behaves exactly as before.
# Override on the command line, e.g.  NUM_GPUS=4 bash scripts/things_eeg/train_recon.sh
NUM_GPUS="${NUM_GPUS:-1}"
# Restrict which physical GPUs are visible (optional).
if [[ "$NUM_GPUS" -gt 1 ]]; then
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$(seq -s, 0 $((NUM_GPUS - 1)))}"
fi
# Rendezvous port for torchrun; change if it clashes with another run.
MASTER_PORT="${MASTER_PORT:-29500}"

# NOTE: --batch_size is the PER-GPU batch size under DDP. The effective global
# batch size is batch_size * NUM_GPUS, so adjust --lr accordingly if you change
# NUM_GPUS (the default lr below was tuned for an effective batch of ~128).

# Assemble the training arguments once, shared by both launch paths.
TRAIN_ARGS=(
    --alignment_checkpoint "$ALIGNMENT_CKPT"
    --eeg_encoder_type "$EEG_ENCODER_TYPE"
    --projector linear
    --feature_dim 512
    --freeze_high_encoder false
    --freeze_low_encoder false
    --normalize_emb "$NORMALIZE_EMB"
    --prior_depth "$PRIOR_DEPTH"
    --prior_dim_head "$PRIOR_DIM_HEAD"
    --timesteps "$TIMESTEPS"
    --beta_schedule "$BETA_SCHEDULE"
    --cond_scale "$COND_SCALE"
    --brain_cond_drop "$BRAIN_COND_DROP"
    --image_cond_drop "$IMAGE_COND_DROP"
    --mlp_n_blocks "$MLP_N_BLOCKS"
    --train_subject_ids $SUB_ID
    --test_subject_ids $SUB_ID
    --eeg_data_dir ./data/things_eeg/preprocessed_eeg
    --selected_channels P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2
    --time_window 0 250
    --data_average
    --image_set_dir ./data/things_eeg/image_set
    --epochs 250
    --batch_size 32
    --lr 2e-4
    --warmup_epochs 20
    --weight_decay 0.05
    --grad_clip 1.0
    --output_dir "./results/things_eeg/recon_diffusion/sub-$(printf '%02d' "$SUB_ID")"
    --seed "$SEED"
    "${CLIP_ARGS[@]}"
    --device cuda
)

if [[ "$NUM_GPUS" -gt 1 ]]; then
    echo ">>> Launching DDP training on $NUM_GPUS GPUs (CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES) <<<"
    torchrun \
        --standalone \
        --nnodes=1 \
        --nproc_per_node="$NUM_GPUS" \
        --master_port="$MASTER_PORT" \
        train_recon_diffusion.py \
        "${TRAIN_ARGS[@]}"
else
    echo ">>> Launching single-GPU training <<<"
    python train_recon_diffusion.py "${TRAIN_ARGS[@]}"
fi

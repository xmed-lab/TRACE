#!/bin/bash
set -euo pipefail
trap 'echo "Script Error"' ERR

# =============================================================================
# End-to-end TRACE training: Stage 1 alignment + Stage 2 reconstruction
# =============================================================================
#
# Edit the subject ids and seed below, then run:
#   bash ./scripts/train_it_all.sh
#
# NOTE: mostly AI generated :-), if you find bugs, please follow the README.md
#       and use our provided scripts separately for Stage 1 and Stage 2 training.
# =============================================================================

# -----------------------------
# User configuration
# -----------------------------

# Stage 1 is intra-subject (train and test on the same subject), as in the paper.

# Seed used for both Stage 1 and Stage 2
SEED=2025

# Subject configuration: keep TRAIN_SUBJECT_IDS and TEST_SUBJECT_IDS the same.
TRAIN_SUBJECT_IDS=(8)
TEST_SUBJECT_IDS=(8)

# Data paths
IMAGE_FEATURE_BASE_DIR="./data/things_eeg/image_feature"
HIGH_LEVEL_IMAGE_FEATURE_DIR="${IMAGE_FEATURE_BASE_DIR}/RN50"
LOW_LEVEL_IMAGE_FEATURE_DIR="${IMAGE_FEATURE_BASE_DIR}/RN50-LOW"
HIGH_LEVEL_AUG_IMAGE_FEATURE_DIR="${HIGH_LEVEL_IMAGE_FEATURE_DIR}/GaussianBlur-GaussianNoise-LowResolution-Mosaic"
LOW_LEVEL_AUG_IMAGE_FEATURE_DIR="${LOW_LEVEL_IMAGE_FEATURE_DIR}/GaborMaxResponse-GradientX-PatchShuffling-LBPTexture"
TEXT_FEATURE_DIR=""
EEG_DATA_DIR="./data/things_eeg/preprocessed_eeg"
IMAGE_SET_DIR="./data/things_eeg/image_set"

# Hardware / model config
DEVICE="cuda:0"
EEG_ENCODER_TYPE="EEGProject"
PROJECTOR="linear"
FEATURE_DIM=512

# Training hyper-parameters
BATCH_SIZE=1024
LEARNING_RATE=1e-4
NUM_EPOCHS=100
# Published intra-subject protocol: fixed branch-specific epochs.
TARGET_HIGH_EPOCH=60
TARGET_LOW_EPOCH=100
ALPHA=1.0

# EEG channels (posterior visual channels)
SELECTED_CHANNELS=(P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2)

# Augmentation / normalization options
NORMALIZE_EMB=true
HIGH_DROPOUT=0.0
LOW_DROPOUT=0.0
EXPERIMENT_MODE="sos-high_atten-x_adaln-low"
CROSS_ATTN_NUM_HEADS=4
CROSS_ATTN_DROP=0.0
USE_CROSS_GUIDANCE_PER_SCALE=""

# Output directories
STAGE1_OUTPUT_BASE_DIR="./results/things_eeg/subjects-intra-align"
RECON_OUTPUT_DIR="./results/things_eeg/recon/sub-$(printf '%02d' "${TEST_SUBJECT_IDS[0]}")"

# Stage 2 pretrained weights / training options
VAE_CKPT="./data/pretrain_weights/vae_ch160v4096z32.pth"
VAR_CKPT="./data/pretrain_weights/var_d16.pth"
VAR_DEPTH=16
EPOCHS=250
SAVE_INTERVAL=50
# The paper reports the Stage-2 checkpoint at epoch 150 (LR schedule horizon stays 250).
PAPER_RECON_EPOCH=150
RECON_BATCH_SIZE=32
RECON_LR=2e-4
WARMUP_EPOCHS=20
WEIGHT_DECAY=0.05
LABEL_SMOOTHING=0.1
GRAD_CLIP=1.0

# -----------------------------
# Helpers
# -----------------------------

join_by_dash() {
    local IFS='-'
    echo "$*"
}

if [[ "${#TEST_SUBJECT_IDS[@]}" -lt 1 ]]; then
    echo "TEST_SUBJECT_IDS must contain at least one subject id"
    exit 1
fi

if [[ "${TRAIN_SUBJECT_IDS[*]}" != "${TEST_SUBJECT_IDS[*]}" ]]; then
    echo "TRAIN_SUBJECT_IDS and TEST_SUBJECT_IDS must be identical (intra-subject protocol)"
    exit 1
fi
STAGE1_OUTPUT_BASE="$STAGE1_OUTPUT_BASE_DIR"

if (( PAPER_RECON_EPOCH > EPOCHS || PAPER_RECON_EPOCH % SAVE_INTERVAL != 0 )); then
    echo "PAPER_RECON_EPOCH=$PAPER_RECON_EPOCH must be <= EPOCHS and a multiple of SAVE_INTERVAL"
    exit 1
fi

TEST_SUBJECT_LABEL="sub-$(printf '%02d' "${TEST_SUBJECT_IDS[0]}")"
STAGE1_OUTPUT_DIR="${STAGE1_OUTPUT_BASE}/${TEST_SUBJECT_LABEL}"

# Every invocation gets its own run directories. Checkpoints are taken from
# these directories only, never from other runs in the same output tree.
RUN_TAG="$(date +%Y%m%d-%H%M%S)-seed-${SEED}"
STAGE1_RUN_DIR="${STAGE1_OUTPUT_DIR}/${RUN_TAG}"
RECON_RUN_DIR="${RECON_OUTPUT_DIR}/${RUN_TAG}"
if [[ -e "$STAGE1_RUN_DIR" || -e "$RECON_RUN_DIR" ]]; then
    echo "Run directory already exists: $STAGE1_RUN_DIR or $RECON_RUN_DIR"
    exit 1
fi

mkdir -p "$STAGE1_OUTPUT_DIR"
mkdir -p "$RECON_OUTPUT_DIR"

CROSS_ARGS=(
    --cross_attn_num_heads "$CROSS_ATTN_NUM_HEADS"
    --cross_attn_drop "$CROSS_ATTN_DROP"
)
if [[ -n "$USE_CROSS_GUIDANCE_PER_SCALE" ]]; then
    CROSS_ARGS+=(--use_cross_guidance_per_scale "$USE_CROSS_GUIDANCE_PER_SCALE")
fi

# -----------------------------
# Stage 1: alignment training
# -----------------------------

echo "[Stage 1] Training alignment model..."
python train.py \
    --batch_size "$BATCH_SIZE" \
    --learning_rate "$LEARNING_RATE" \
    --run_dir "$STAGE1_RUN_DIR" \
    --fixed_epoch_only \
    --eeg_encoder_type "$EEG_ENCODER_TYPE" \
    --train_subject_ids "${TRAIN_SUBJECT_IDS[@]}" \
    --test_subject_ids "${TEST_SUBJECT_IDS[@]}" \
    --softplus \
    --num_epochs "$NUM_EPOCHS" \
    --target_high_epoch "$TARGET_HIGH_EPOCH" \
    --target_low_epoch "$TARGET_LOW_EPOCH" \
    --high_level_image_feature_dir "$HIGH_LEVEL_IMAGE_FEATURE_DIR" \
    --low_level_image_feature_dir "$LOW_LEVEL_IMAGE_FEATURE_DIR" \
    --text_feature_dir "$TEXT_FEATURE_DIR" \
    --eeg_data_dir "$EEG_DATA_DIR" \
    --device "$DEVICE" \
    --output_dir "$STAGE1_OUTPUT_DIR" \
    --selected_channels "${SELECTED_CHANNELS[@]}" \
    --image_aug \
    --high_level_aug_image_feature_dirs "$HIGH_LEVEL_AUG_IMAGE_FEATURE_DIR" \
    --low_level_aug_image_feature_dirs "$LOW_LEVEL_AUG_IMAGE_FEATURE_DIR" \
    --eeg_aug \
    --eeg_aug_type "smooth" \
    --frozen_eeg_prior \
    --image_test_aug \
    --img_l2norm \
    --projector "$PROJECTOR" \
    --feature_dim "$FEATURE_DIM" \
    --data_average \
    --save_weights \
    --seed "$SEED" \
    --alpha "$ALPHA"

# -----------------------------
# Stage 1 checkpoint of this run (fixed epochs H${TARGET_HIGH_EPOCH}/L${TARGET_LOW_EPOCH})
# -----------------------------

ALIGNMENT_CKPT="${STAGE1_RUN_DIR}/checkpoint_fixed_H${TARGET_HIGH_EPOCH}_L${TARGET_LOW_EPOCH}.pth"

if [[ ! -f "$ALIGNMENT_CKPT" ]]; then
    echo "Stage 1 checkpoint not found: $ALIGNMENT_CKPT"
    exit 1
fi

echo "[Stage 1] Using checkpoint: $ALIGNMENT_CKPT"

# -----------------------------
# Stage 2: TRACE reconstruction
# -----------------------------

echo "[Stage 2] Training TRACE reconstruction..."
python train_recon.py \
    --alignment_checkpoint "$ALIGNMENT_CKPT" \
    --eeg_encoder_type "$EEG_ENCODER_TYPE" \
    --projector "$PROJECTOR" \
    --feature_dim "$FEATURE_DIM" \
    --freeze_high_encoder false \
    --freeze_low_encoder false \
    --normalize_emb "$NORMALIZE_EMB" \
    --experiment_mode "$EXPERIMENT_MODE" \
    --high_dropout "$HIGH_DROPOUT" \
    --low_dropout "$LOW_DROPOUT" \
    "${CROSS_ARGS[@]}" \
    --train_subject_ids "${TRAIN_SUBJECT_IDS[@]}" \
    --test_subject_ids "${TEST_SUBJECT_IDS[@]}" \
    --eeg_data_dir "$EEG_DATA_DIR" \
    --selected_channels "${SELECTED_CHANNELS[@]}" \
    --time_window 0 250 \
    --data_average \
    --image_set_dir "$IMAGE_SET_DIR" \
    --vae_ckpt "$VAE_CKPT" \
    --var_ckpt "$VAR_CKPT" \
    --var_depth "$VAR_DEPTH" \
    --epochs "$EPOCHS" \
    --save_interval "$SAVE_INTERVAL" \
    --batch_size "$RECON_BATCH_SIZE" \
    --lr "$RECON_LR" \
    --warmup_epochs "$WARMUP_EPOCHS" \
    --weight_decay "$WEIGHT_DECAY" \
    --label_smoothing "$LABEL_SMOOTHING" \
    --grad_clip "$GRAD_CLIP" \
    --run_dir "$RECON_RUN_DIR" \
    --device "$DEVICE" \
    --seed "$SEED"

RECON_CKPT="${RECON_RUN_DIR}/checkpoints/checkpoint_epoch_${PAPER_RECON_EPOCH}.pth"

if [[ ! -f "$RECON_CKPT" ]]; then
    echo "Stage 2 checkpoint not found: $RECON_CKPT"
    exit 1
fi

echo ""
echo -e "\033[32;1m[Paths for recon app / scripts/infer_recon.sh]\033[0m"
echo -e "\033[1mStage 1 alignment checkpoint:\033[0m              $ALIGNMENT_CKPT"
echo -e "\033[1mStage 2 recon checkpoint (epoch ${PAPER_RECON_EPOCH}, paper):\033[0m $RECON_CKPT"
echo ""
echo -e "\033[1mStage 2 recon checkpoints directory:\033[0m       $RECON_RUN_DIR/checkpoints"
echo "Checkpoints from other epochs are also saved there; the paper reports epoch ${PAPER_RECON_EPOCH}."

echo ""
echo "Done."

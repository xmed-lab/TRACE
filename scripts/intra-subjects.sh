#!/bin/bash
set -e
trap 'echo "Script Error"' ERR

# HF_HOME and TRANSFORMERS_CACHE
export HF_HOME="./cache/huggingface"
export TRANSFORMERS_CACHE="./cache/huggingface/transformers"
# Export TORCH_HOME
export TORCH_HOME="./cache/torch" 

# ============================================================================
# Data Path Configuration
# ============================================================================

# Base directory for image features
IMAGE_FEATURE_BASE_DIR="./data/things_eeg/image_feature"

# Image features configuration
HIGH_LEVEL_IMAGE_FEATURE_DIR="${IMAGE_FEATURE_BASE_DIR}/RN50"
LOW_LEVEL_IMAGE_FEATURE_DIR="${IMAGE_FEATURE_BASE_DIR}/RN50-LOW"
HIGH_LEVEL_AUG_IMAGE_FEATURE_DIR="${HIGH_LEVEL_IMAGE_FEATURE_DIR}/GaussianBlur-GaussianNoise-LowResolution-Mosaic"
LOW_LEVEL_AUG_IMAGE_FEATURE_DIR="${LOW_LEVEL_IMAGE_FEATURE_DIR}/GaborMaxResponse-GradientX-PatchShuffling-LBPTexture"

# Text feature directory (optional, for text-EEG alignment)
# Leave empty if not using text features
TEXT_FEATURE_DIR=""

# Preprocessed EEG data directory
EEG_DATA_DIR="./data/things_eeg/preprocessed_eeg"

# ============================================================================
# Hardware Configuration
# ============================================================================

# Training device
# Options: cuda:0, cuda:1, cpu, etc.
DEVICE="cuda:0"

# ============================================================================
# Model Architecture Configuration
# ============================================================================

# EEG encoder type
# Options:
#   - EEGProject: Simple projection network (recommended, fast)
#   - ATM: Attention-based Temporal Model (high accuracy but slower)
#   - EEGNet: Classic EEGNet architecture
#   - TSConv: Temporal convolutional network
#   - EEGTransformer: Transformer-based encoder
EEG_ENCODER_TYPE="EEGProject"

# Projector type (for feature alignment)
# Options:
#   - direct: Use encoder output directly, no additional projection
#   - linear: Single linear projection layer (recommended)
#   - mlp: Multi-layer perceptron projection
PROJECTOR="linear"

# Feature dimension after projection (only effective when PROJECTOR is not 'direct')
FEATURE_DIM=512

# ============================================================================
# Training Hyperparameters
# ============================================================================

# Batch size
# Recommended range: 256-2048, adjust based on GPU memory
BATCH_SIZE=1024

# Learning rate
# Recommended range: 1e-5 to 1e-3
LEARNING_RATE=1e-4

# Number of training epochs
NUM_EPOCHS=100

# Fixed epochs for the high-level and low-level checkpoints (published protocol: H60/L100).
# The blended checkpoint written by train.py combines exactly these two epochs.
TARGET_HIGH_EPOCH=60
TARGET_LOW_EPOCH=100

# CONTRAST/MSE ratio (1.0 means NO MSE / 0.0 means NO CONTRAST)
ALPHA=1.0

# ============================================================================
# EEG Channel Selection
# ============================================================================

# Selected EEG channels (posterior visual-related channels)
# Use empty array () to include all channels
# Current selection: 17 posterior channels (parietal and occipital regions)
SELECTED_CHANNELS=('P7' 'P5' 'P3' 'P1' 'Pz' 'P2' 'P4' 'P6' 'P8' 'PO7' 'PO3' 'POz' 'PO4' 'PO8' 'O1' 'Oz' 'O2')

# ============================================================================
# Output Configuration
# ============================================================================

# Output directory for results — each subject goes into its own sub-directory
OUTPUT_BASE_DIR="./results/things_eeg/subjects-intra-align"

# ============================================================================
# Subject Selection
# ============================================================================

# Subjects to train
# Options:
#   - Train all subjects: SUBJECT_IDS=(1 2 3 4 5 6 7 8 9 10)
#   - Train single subject: SUBJECT_IDS=(8)
#   - Train specific subjects: SUBJECT_IDS=(1 3 5 7 9)
# SUBJECT_IDS=(1 2 3 4 5 6 7 8 9 10)
SUBJECT_IDS=(1 2 3 4 5 6 7 8 9 10)

# ============================================================================
# Training Loop: Iterate over selected subjects, each with 5 different seeds
# ============================================================================

SEEDS=(2025 42 648 1010 17)

for SUB_ID in "${SUBJECT_IDS[@]}"
do
    SUB_OUTPUT_DIR="${OUTPUT_BASE_DIR}/sub-$(printf '%02d' $SUB_ID)"
    for SEED in "${SEEDS[@]}"
    do
        OUTPUT_NAME="seed-${SEED}"
        echo "Training subject ${SUB_ID}, seed ${SEED}..."
        python train.py \
            --batch_size "$BATCH_SIZE" \
            --learning_rate "$LEARNING_RATE" \
            --output_name "$OUTPUT_NAME" \
            --eeg_encoder_type "$EEG_ENCODER_TYPE" \
            --train_subject_ids $SUB_ID \
            --test_subject_ids $SUB_ID \
            --softplus \
            --num_epochs "$NUM_EPOCHS" \
            --target_high_epoch "$TARGET_HIGH_EPOCH" \
            --target_low_epoch "$TARGET_LOW_EPOCH" \
            --high_level_image_feature_dir "$HIGH_LEVEL_IMAGE_FEATURE_DIR" \
            --low_level_image_feature_dir "$LOW_LEVEL_IMAGE_FEATURE_DIR" \
            --text_feature_dir "$TEXT_FEATURE_DIR" \
            --eeg_data_dir "$EEG_DATA_DIR" \
            --device "$DEVICE"  \
            --output_dir "$SUB_OUTPUT_DIR" \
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
            --alpha "$ALPHA";
    done
    echo "Averaging results for subject ${SUB_ID}..."
    python compute_avg_results.py --result_dir "$SUB_OUTPUT_DIR";
done
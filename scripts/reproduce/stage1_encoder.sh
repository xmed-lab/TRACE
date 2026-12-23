#!/usr/bin/env bash
# Fixed-epoch (H60/L100) Stage-1 training for the Linear, ProjectWidth, and LaBraM encoders.
set -euo pipefail

ENCODER=${1:?Usage: stage1_encoder.sh Linear|ProjectWidth|LaBraM [extra train.py arguments]}
shift
case "$ENCODER" in
    Linear|ProjectWidth|LaBraM) ;;
    *) echo "Unsupported encoder: $ENCODER" >&2; exit 2 ;;
esac

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
REPRO_SUBJECT=${REPRO_SUBJECT:-8}
REPRO_SEED=${REPRO_SEED:-2025}
REPRO_WIDTH=${REPRO_WIDTH:-1024}
REPRO_DEVICE=${REPRO_DEVICE:-cuda:0}
REPRO_DATA_ROOT=${REPRO_DATA_ROOT:-./data/things_eeg}
REPRO_OUTPUT_ROOT=${REPRO_OUTPUT_ROOT:-./results/things_eeg/stage1-encoders}
PYTHON_BIN=${PYTHON_BIN:-python}

EXTRA_ENCODER_ARGS=()
RUN_GROUP="$ENCODER/sub-$(printf '%02d' "$REPRO_SUBJECT")"
if [[ "$ENCODER" == ProjectWidth ]]; then
    EXTRA_ENCODER_ARGS+=(--mlp_hidden_dim "$REPRO_WIDTH")
    RUN_GROUP="$RUN_GROUP/width-$REPRO_WIDTH"
elif [[ "$ENCODER" == LaBraM ]]; then
    : "${LABRAM_CKPT:?Set LABRAM_CKPT to the official pretrained checkpoint}"
    EXTRA_ENCODER_ARGS+=(--labram_ckpt "$LABRAM_CKPT" --labram_model_size "${LABRAM_MODEL_SIZE:-base}")
fi

exec "$PYTHON_BIN" train.py \
    --eeg_encoder_type "$ENCODER" \
    --train_subject_ids "$REPRO_SUBJECT" --test_subject_ids "$REPRO_SUBJECT" \
    --seed "$REPRO_SEED" --device "$REPRO_DEVICE" \
    --output_dir "$REPRO_OUTPUT_ROOT/$RUN_GROUP" --output_name "seed-$REPRO_SEED" \
    --batch_size 1024 --learning_rate 1e-4 --num_epochs 100 \
    --target_high_epoch 60 --target_low_epoch 100 \
    --projector linear --feature_dim 512 --alpha 1 --softplus --img_l2norm \
    --eeg_data_dir "$REPRO_DATA_ROOT/preprocessed_eeg" \
    --selected_channels P7 P5 P3 P1 Pz P2 P4 P6 P8 PO7 PO3 POz PO4 PO8 O1 Oz O2 \
    --time_window 0 250 --data_average --save_weights \
    --high_level_image_feature_dir "$REPRO_DATA_ROOT/image_feature/RN50" \
    --low_level_image_feature_dir "$REPRO_DATA_ROOT/image_feature/RN50-LOW" \
    --text_feature_dir '' \
    --image_aug --image_test_aug \
    --high_level_aug_image_feature_dirs "$REPRO_DATA_ROOT/image_feature/RN50/GaussianBlur-GaussianNoise-LowResolution-Mosaic" \
    --low_level_aug_image_feature_dirs "$REPRO_DATA_ROOT/image_feature/RN50-LOW/GaborMaxResponse-GradientX-PatchShuffling-LBPTexture" \
    --eeg_aug --eeg_aug_type smooth --frozen_eeg_prior \
    "${EXTRA_ENCODER_ARGS[@]}" "$@"

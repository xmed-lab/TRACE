#!/usr/bin/env bash
# Fixed-epoch (H60/L100) Stage-1 training for the temporal controls of Appendix B.8 / Table 16.
#
#   bash scripts/reproduce/temporal_controls.sh smoothing          # EEGProject, 204-ms input smoothing
#   bash scripts/reproduce/temporal_controls.sh weight_sharing 10  # EEGProject, first-layer weights tied in 10-sample (40-ms) blocks
#   bash scripts/reproduce/temporal_controls.sh tsconv 5 1         # TSConv, pooling window W=5, stride S=1 (20 / 4 ms)
#
# All other settings are identical to scripts/intra-subjects.sh (the input stays 17 x 250).
set -euo pipefail

CONTROL=${1:?Usage: temporal_controls.sh smoothing [WINDOW] | weight_sharing [BLOCK] | tsconv [WINDOW] [STRIDE]}
shift

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
REPRO_SUBJECT=${REPRO_SUBJECT:-8}
REPRO_SEED=${REPRO_SEED:-2025}
REPRO_DEVICE=${REPRO_DEVICE:-cuda:0}
REPRO_DATA_ROOT=${REPRO_DATA_ROOT:-./data/things_eeg}
REPRO_OUTPUT_ROOT=${REPRO_OUTPUT_ROOT:-./results/things_eeg/temporal-controls}
PYTHON_BIN=${PYTHON_BIN:-python}

case "$CONTROL" in
    smoothing)
        WINDOW=${1:-51}; shift $(( $# > 0 ? 1 : 0 ))
        ENCODER_ARGS=(--eeg_encoder_type EEGProject --eegproject_smoothing_window "$WINDOW")
        RUN_GROUP="smoothing-w$WINDOW"
        ;;
    weight_sharing)
        BLOCK=${1:-10}; shift $(( $# > 0 ? 1 : 0 ))
        ENCODER_ARGS=(--eeg_encoder_type ProjectTimeShared --time_share_block "$BLOCK")
        RUN_GROUP="weight-sharing-k$BLOCK"
        ;;
    tsconv)
        WINDOW=${1:-5}; STRIDE=${2:-1}
        shift $(( $# > 1 ? 2 : $# ))
        ENCODER_ARGS=(--eeg_encoder_type TSConvTemporal --tsconv_pool_window "$WINDOW" --tsconv_pool_stride "$STRIDE")
        RUN_GROUP="tsconv-w${WINDOW}-s${STRIDE}"
        ;;
    *) echo "Unknown control: $CONTROL" >&2; exit 2 ;;
esac
RUN_GROUP="$RUN_GROUP/sub-$(printf '%02d' "$REPRO_SUBJECT")"

exec "$PYTHON_BIN" train.py \
    "${ENCODER_ARGS[@]}" \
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
    "$@"

#!/bin/bash
# This script would launch the image feature processing script
# We process the augmentation and pooling of images here.
set -e
trap 'echo "Script Error"' ERR

# HF_HOME and TRANSFORMERS_CACHE
export HF_HOME="./cache/huggingface"
export TRANSFORMERS_CACHE="./cache/huggingface/transformers"
# Export TORCH_HOME
export TORCH_HOME="./cache/torch"

# Set your processing device
DEVICE="cuda:0"

# Set your THINGS-EEG's image set directory
IMAGE_SET_DIR="./data/things_eeg/image_set"
# Set output directory
OUTPUT_DIR="./data/things_eeg/image_feature"

# High-level features (RN50 full encode_image, 1024-dim)
python -m data_process.extract_feature \
            --output_dir "${OUTPUT_DIR}/RN50" \
            --aug_type "None" \
            --num_images_per_object_train 10 \
            --num_images_per_object_test 1 \
            --device "$DEVICE" \
            --image_set_dir "$IMAGE_SET_DIR"

for AUG_TYPE in GaussianBlur GaussianNoise LowResolution Mosaic
do
    python -m data_process.extract_feature \
            --output_dir "${OUTPUT_DIR}/RN50/${AUG_TYPE}" \
            --aug_type "$AUG_TYPE" \
            --num_images_per_object_train 10 \
            --num_images_per_object_test 1 \
            --device "$DEVICE" \
            --image_set_dir "$IMAGE_SET_DIR"
done

python -m data_process.fuse_feature \
            --image_feature_dir "${OUTPUT_DIR}/RN50" \
            --aug_type "GaussianBlur" "GaussianNoise" "LowResolution" "Mosaic"

# Low-level features: RN50 shallow (layer2+layer3 concat, 1536-dim)
python -m data_process.extract_feature \
            --output_dir "${OUTPUT_DIR}/RN50-LOW" \
            --aug_type "None" \
            --num_images_per_object_train 10 \
            --num_images_per_object_test 1 \
            --device "$DEVICE" \
            --image_set_dir "$IMAGE_SET_DIR" \
            --low_level_backbone rn50

for AUG_TYPE in GradientX PatchShuffling LBPTexture GaborMaxResponse
do
    python -m data_process.extract_feature \
            --output_dir "${OUTPUT_DIR}/RN50-LOW/${AUG_TYPE}" \
            --aug_type "$AUG_TYPE" \
            --num_images_per_object_train 10 \
            --num_images_per_object_test 1 \
            --device "$DEVICE" \
            --image_set_dir "$IMAGE_SET_DIR" \
            --low_level_backbone rn50
done

python -m data_process.fuse_feature \
            --image_feature_dir "${OUTPUT_DIR}/RN50-LOW" \
            --aug_type "GaborMaxResponse" "GradientX" "PatchShuffling" "LBPTexture"

# Optional: second high-level target set for the H+H (two high-level branches) control.
# Both branches use RN50 high-level features; the second branch is pooled over
# coarse augmentations. Enable with: EXTRACT_HH=1 bash scripts/image_feature_extract.sh
if [[ "${EXTRACT_HH:-0}" == "1" ]]; then
    for AUG_TYPE in CoarseAveragePooling CoarseMaxPooling CoarseSLIC
    do
        python -m data_process.extract_feature \
                --output_dir "${OUTPUT_DIR}/RN50/${AUG_TYPE}" \
                --aug_type "$AUG_TYPE" \
                --num_images_per_object_train 10 \
                --num_images_per_object_test 1 \
                --device "$DEVICE" \
                --image_set_dir "$IMAGE_SET_DIR"
    done

    python -m data_process.fuse_feature \
                --image_feature_dir "${OUTPUT_DIR}/RN50" \
                --aug_type "CoarseAveragePooling" "CoarseMaxPooling" "CoarseSLIC"
fi

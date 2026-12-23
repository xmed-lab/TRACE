#!/bin/bash
# This script downloads the IMAGE SET of things EEG
set -euo pipefail

# define paths
OUT_DIR="./data/things_eeg/image_set"
BASE_URL="https://files.osf.io/v1/resources/y63gw/providers/osfstorage/?zip=&source=files"

# make output dir
mkdir -p "$OUT_DIR"

# download files
wget -O "$OUT_DIR/image_set.zip" "$BASE_URL"

# unzip directly into OUT_DIR without
unzip -q -o "$OUT_DIR/image_set.zip" -d "$OUT_DIR"

# now unzip two sub-dirs (might be slow)
unzip -q -o "$OUT_DIR/test_images.zip" -d "$OUT_DIR"
unzip -q -o "$OUT_DIR/training_images.zip" -d "$OUT_DIR"

# remove downloaded zips
rm "$OUT_DIR/image_set.zip"
rm "$OUT_DIR/test_images.zip"
rm "$OUT_DIR/training_images.zip"

# echo
echo "Download DONE (at ${OUT_DIR})"

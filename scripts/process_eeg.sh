#!/bin/bash
set -e
trap 'echo "Script Error"' ERR

# Export HF_HOME
export HF_HOME="./cache/huggingface"
# Export TRANSFORMERS_CACHE
export TRANSFORMERS_CACHE="./cache/huggingface/transformers"
# Export TORCH_HOME
export TORCH_HOME="./cache/torch"

python -m data_process.preprocess_eeg --mvnn

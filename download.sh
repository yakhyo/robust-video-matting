#!/bin/bash
set -e

# Download RVM model weights (PyTorch + ONNX) from GitHub releases
# Usage: ./download.sh

BASE_URL="https://github.com/yakhyo/robust-video-matting/releases/download/weights"

WEIGHTS_DIR="weights"
mkdir -p ${WEIGHTS_DIR}

FILES=(
    "rvm_mobilenetv3.pt"
    "rvm_mobilenetv3.onnx"
    "rvm_resnet50.pt"
    "rvm_resnet50.onnx"
)

echo "Downloading model weights..."
for f in "${FILES[@]}"; do
    echo "  -> ${f}"
    curl -L --fail "${BASE_URL}/${f}" -o "${WEIGHTS_DIR}/${f}"
done

echo "Done! Weights saved to ${WEIGHTS_DIR}/"
ls -lh ${WEIGHTS_DIR}/

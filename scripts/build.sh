#!/bin/bash
set -e
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build"

mkdir -p "$BUILD"
cd "$BUILD"

cmake "$ROOT" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_CUDA_ARCHITECTURES=87

make -j$(nproc)
echo "Build OK → $BUILD/yolo_detect"

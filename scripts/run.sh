#!/bin/bash
# 用法： bash scripts/run.sh [额外参数]
#   bash scripts/run.sh --save-dir snaps --save-every 30
set -e

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

# 锁定最高频率，减少调度抖动（失败不致命）
sudo jetson_clocks 2>/dev/null || true

DEVICE="${CAM_DEVICE:-/dev/cam_imx219}"
BAYER="${CAM_BAYER:-rggb}"

# 引擎不存在则用 trtexec 现场构建
if [ ! -f "$ROOT/models/best.engine" ]; then
    echo "[run] best.engine 不存在，开始构建（约 3~8 分钟）..."
    /usr/src/tensorrt/bin/trtexec \
        --onnx="$ROOT/models/best.onnx" \
        --fp16 \
        --saveEngine="$ROOT/models/best.engine" \
        --memPoolSize=workspace:1024
fi

if [ ! -e "$DEVICE" ]; then
    echo "[run] 设备不存在：$DEVICE" >&2
    echo "      请先安装 udev 规则，或改用 --device /dev/videoN 指定" >&2
    exit 1
fi

exec "$ROOT/build/yolo_detect" \
    --engine "$ROOT/models/best.engine" \
    --device "$DEVICE" \
    --bayer  "$BAYER" \
    "$@"

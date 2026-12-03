#!/bin/bash
# 锁定最高频率以获得确定性延迟
sudo jetson_clocks 2>/dev/null || true

ROOT="$(cd "$(dirname "$0")/.." && pwd)"

# 先转换引擎（若尚未转换）
if [ ! -f "$ROOT/models/best.engine" ]; then
    echo "[run] Engine not found, building..."
    cd "$ROOT"
    python3 scripts/export_engine.py \
        --weights yolo/runs/detect/train3/weights/best.pt \
        --output  models/best.engine
fi

"$ROOT/build/yolo_detect" \
    --engine "$ROOT/models/best.engine" \
    --device /dev/video0 \
    --conf   0.5 \
    "$@"

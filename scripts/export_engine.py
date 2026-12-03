#!/usr/bin/env python3
"""
YOLO11n pt → ONNX → TensorRT FP16 engine 转换脚本
用法:
    python3 scripts/export_engine.py \
        --weights yolo/runs/detect/train3/weights/best.pt \
        --output  models/best.engine \
        --imgsz   640
"""

import argparse
import os
import sys
from pathlib import Path

def export_onnx(weights: str, output_onnx: str, imgsz: int) -> None:
    from ultralytics import YOLO
    model = YOLO(weights)
    model.export(
        format="onnx",
        imgsz=imgsz,
        opset=11,
        simplify=True,
        dynamic=False,
    )
    # ultralytics 默认在权重同目录生成 .onnx
    src = Path(weights).with_suffix(".onnx")
    if str(src) != output_onnx:
        import shutil
        shutil.move(str(src), output_onnx)
    print(f"[export] ONNX saved → {output_onnx}")


def build_engine(onnx_path: str, engine_path: str, fp16: bool = True) -> None:
    import tensorrt as trt

    logger = trt.Logger(trt.Logger.INFO)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)

    with open(onnx_path, "rb") as f:
        if not parser.parse(f.read()):
            for i in range(parser.num_errors):
                print(f"[TRT] parse error: {parser.get_error(i)}")
            raise RuntimeError("ONNX parse failed")

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)  # 1 GB

    if fp16 and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
        print("[build] FP16 enabled")
    else:
        print("[build] FP16 not available, using FP32")

    print("[build] Building TensorRT engine (may take a few minutes) ...")
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError("Engine build failed")

    with open(engine_path, "wb") as f:
        f.write(serialized)
    print(f"[build] Engine saved → {engine_path}")

    # 打印输入输出信息
    runtime = trt.Runtime(logger)
    engine  = runtime.deserialize_cuda_engine(serialized)
    for i in range(engine.num_io_tensors):
        name  = engine.get_tensor_name(i)
        shape = engine.get_tensor_shape(name)
        dtype = engine.get_tensor_dtype(name)
        mode  = engine.get_tensor_mode(name)
        print(f"  {'INPUT' if mode == trt.TensorIOMode.INPUT else 'OUTPUT'} "
              f"{name:20s}  shape={tuple(shape)}  dtype={dtype}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", default="yolo/runs/detect/train3/weights/best.pt")
    parser.add_argument("--output",  default="models/best.engine")
    parser.add_argument("--imgsz",   type=int, default=640)
    parser.add_argument("--no-fp16", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    onnx_path = args.output.replace(".engine", ".onnx")

    # Step1: pt → ONNX
    if not os.path.exists(onnx_path):
        export_onnx(args.weights, onnx_path, args.imgsz)
    else:
        print(f"[export] ONNX already exists: {onnx_path}")

    # Step2: ONNX → TRT engine
    build_engine(onnx_path, args.output, fp16=not args.no_fp16)


if __name__ == "__main__":
    main()

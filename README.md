# YOLO11 + TensorRT Real-Time Detection on Jetson Orin Nano Super

基于 **Jetson Orin Nano Super** 的实时目标检测系统，采用 YOLO11n + TensorRT FP16 + V4L2 零拷贝流水线，通过 USB 摄像头实现约 **~27 FPS** 的端到端推理。

---

## 硬件平台

| 项目 | 规格 |
|------|------|
| SoC | NVIDIA Jetson Orin Nano Super |
| GPU 架构 | Ampere（SM 8.7） |
| 内存架构 | 统一内存（UMA，CPU/GPU 共享物理内存） |
| 摄像头 | USB 摄像头（V4L2，YUYV 格式，640×480 @ 30fps） |
| 操作系统 | JetPack 6.x（Ubuntu 22.04 + CUDA 12.x） |

---

## 系统架构

```
USB 摄像头
    │  V4L2 mmap（零拷贝，UMA 物理地址直传 GPU）
    ▼
[采集线程]  ──双缓冲──►  [推理线程]
                              │
                              ├─ CUDA 预处理（YUYV → NCHW RGB float32 + Letterbox）
                              │    yuv_to_rgb_kernel.cu
                              │
                              ├─ TensorRT FP16 推理（异步 CUDA Stream）
                              │    YOLO11n  640×640 输入
                              │
                              ├─ CUDA Async DtoH 拷贝
                              │
                              ├─ NMS 后处理（CPU）
                              │
                              └─ 回调 → 主线程（cvtColor + OpenCV imshow）
```

### 关键设计

#### V4L2 零拷贝
Jetson 的 UMA 架构下，CPU mmap 的 V4L2 缓冲区与 GPU 物理内存共享同一块地址空间。通过 `cudaHostRegister` 获取设备指针，CUDA kernel 可**直接读取摄像头原始数据**，避免 CPU→GPU 的额外拷贝。

#### 双缓冲生产者-消费者
- **采集线程（生产者）**：持续调用 `v4l2_.captureFrame()` 获取新帧，写入空闲缓冲区，随后交换读写索引并通知推理线程。
- **推理线程（消费者）**：等待通知后取最新帧，执行完整的 GPU 推理流水线，完成后归还 V4L2 缓冲区。
- 两线程通过 `std::mutex` + `std::condition_variable` 同步，采集（33.3 ms）与推理（≈12 ms）充分重叠。

#### CUDA 预处理
单个 kernel（`yuv_to_rgb_kernel.cu`）在 GPU 上完成：
- YUYV → RGB 色彩空间转换
- Letterbox 缩放（保持宽高比，填充灰边）
- HWC → NCHW layout 转换
- 归一化（`/ 255.0f`）

#### TensorRT FP16 推理
YOLO11n 模型通过 ONNX 导出后，用 TensorRT 编译为 FP16 引擎（`best.engine`），在 Ampere GPU 上利用 Tensor Core 加速推理，单帧 GPU 耗时约 **12 ms**。

---

## 目标类别

本项目训练了 4 个检测类别：

| ID | 类别 |
|----|------|
| 0 | book（书） |
| 1 | airpods（耳机） |
| 2 | baby（婴儿） |
| 3 | makeup（化妆品） |

---

## 项目结构

```
USBcamera/
├── CMakeLists.txt          # CMake 构建配置（CUDA 架构 87）
├── include/
│   ├── pipeline.hpp        # 双缓冲流水线接口
│   ├── v4l2_manager.hpp    # V4L2 摄像头管理
│   ├── cuda_preprocessor.hpp
│   ├── trt_engine.hpp      # TensorRT 引擎封装
│   └── nms_processor.hpp   # NMS 后处理
├── src/
│   ├── main.cpp            # 入口：配置、显示、FPS 统计
│   ├── pipeline.cpp        # 双缓冲流水线实现
│   ├── v4l2_manager.cpp    # V4L2 零拷贝采集
│   ├── trt_engine.cpp      # TRT 引擎加载与推理
│   ├── nms_processor.cpp   # CPU NMS
│   └── cuda_preprocessor.cu # CUDA 预处理 kernel
├── kernal/
│   ├── yuv_to_rgb_kernel.cu # YUYV→RGB+Letterbox kernel
│   └── yuv_to_rgb_kernel.hpp
├── models/
│   └── best.onnx           # 导出的 ONNX 模型（.engine 在目标机上生成）
├── scripts/
│   ├── build.sh            # 一键编译脚本
│   ├── run.sh              # 运行脚本
│   └── export_engine.py    # pt → ONNX → TensorRT engine 转换
└── yolo/
    └── runs/detect/train3/ # YOLO11n 训练结果（权重、曲线图）
```

---

## 依赖环境

- JetPack 6.x（包含 CUDA 12.x、cuDNN、TensorRT 8.x/10.x）
- CMake ≥ 3.18
- OpenCV 4.x（含 CUDA 支持）
- Python 3.10+（仅用于模型转换）
- `ultralytics`（仅用于导出 ONNX）

---

## 快速开始

### 1. 生成 TensorRT 引擎（在 Jetson 上执行）

```bash
pip install ultralytics tensorrt
python3 scripts/export_engine.py \
    --weights yolo/runs/detect/train3/weights/best.pt \
    --output  models/best.engine
```

> `.engine` 文件与硬件绑定，必须在目标 Jetson 上生成。

### 2. 编译

```bash
bash scripts/build.sh
```

编译产物：`build/yolo_detect`

### 3. 运行

```bash
# 默认参数
bash scripts/run.sh

# 手动指定参数
./build/yolo_detect \
    --engine models/best.engine \
    --device /dev/video0 \
    --conf 0.5
```

按 **ESC** 或 **Ctrl+C** 退出。

---

## 性能参考（Jetson Orin Nano Super）

| 阶段 | 耗时 |
|------|------|
| CUDA 预处理（YUYV → NCHW） | ~1 ms |
| TensorRT FP16 推理 | ~12 ms |
| NMS 后处理 | < 1 ms |
| 端到端帧率 | **~27 FPS** |

---

## 训练说明

模型基于 **YOLO11n**（Ultralytics）微调，训练配置见 `yolo/runs/detect/train3/args.yaml`：

- 输入尺寸：640×640
- 训练轮数：100 epochs
- 批大小：32
- 优化器：Auto（AdamW）
- 数据增强：Mosaic、MixUp、随机翻转、HSV 扰动

---

## License

MIT

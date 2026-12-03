# YOLO11 + TensorRT 实时检测（Jetson CSI 摄像头）

基于 **Jetson Orin Nano** 的实时目标检测系统。采用 **V4L2 直采 RAW Bayer → CUDA 去马赛克 → TensorRT FP16 推理** 的纯 C++ 流水线，不依赖 Ultralytics 运行时，在 IMX219 CSI 摄像头上稳定跑 **30 FPS**。

> **与上游版本的差异**：原项目面向 USB UVC 摄像头（YUYV 格式），本分支改为 **CSI 传感器直采 10bit RAW Bayer（RG10）**，并自行实现去马赛克与色彩还原。改动动机与细节见文末「与上游版本的差异」。

---

## 硬件平台

| 项目 | 规格 |
|------|------|
| SoC | Jetson Orin Nano 8GB（Ampere，SM 8.7，8 SM，128-bit 内存总线） |
| 主摄 | IMX219（MIPI CSI-2，`RG10` = 10bit Bayer RGGB） |
| 副摄 | OV5647（MIPI CSI-2，`BG10` = 10bit Bayer BGGR） |
| 软件栈 | JetPack 6.x · L4T 5.15.148-tegra · CUDA 12.6 · TensorRT 10.3 · OpenCV 4.8.0 |

### 两路摄像头能力对比

| | IMX219 | OV5647 |
|---|---|---|
| fourcc | `RG10`（`V4L2_PIX_FMT_SRGGB10`） | `BG10`（`V4L2_PIX_FMT_SBGGR10`） |
| Bayer 排列 | RGGB | BGGR |
| 可选尺寸 | 3280×2464@21、3280×1848@28、1920×1080@30、1640×1232@30、1280×720@60 | 640×480@90、2592×1944@15、1920×1080@30、1296×972@30 |
| **两者共同尺寸** | **仅 1920×1080@30** | |

---

## 为什么不用 Argus / GStreamer

Jetson 上取 CSI 图像有两条路：

| 路径 | 优点 | 代价 |
|---|---|---|
| **GStreamer + `nvarguscamerasrc`** | ISP 代劳去马赛克、自动曝光、自动白平衡，直接出彩色图 | 只能拿到"处理后的结果"，学不到相机数据通路的本质 |
| **裸 V4L2（本项目）** | 完整掌握 buffer 所有权、格式协商、Bayer 数据格式 | 去马赛克、色彩还原、曝光全部自己负责 |

本项目选择后者。`/dev/videoN` 暴露的是 **VI 输出的原始 Bayer 数据**，中间没有 ISP 介入——这正是理解 Linux 摄像头栈最直接的方式。

代价是三件事必须自己做：

1. **去马赛克**：每个感光点只测一种颜色，需按 RGGB/BGGR 排列还原三通道
2. **色彩/亮度**：没有 AWB/AE，原始帧偏绿且偏暗
3. **10bit 解包**：10 位有效值装在 16 位容器里（IMX219 为左对齐，实测 `max = 65535`）

---

## 系统架构

```
IMX219 传感器
    │  MIPI CSI-2
    ▼
nvcsi → VI ──DMA──► DRAM（RAW Bayer 缓冲区）
    │
    │  V4L2 mmap（DQBUF 交出所有权）
    ▼
[采集线程] ──双缓冲──► [推理线程]
                          │
                          ├─ CUDA kernel：Bayer 去马赛克 + Letterbox + NCHW + 归一化
                          │    （单 kernel 完成，零拷贝读原始帧）
                          │
                          ├─ TensorRT 10 enqueueV3（FP16，输入 640×640）
                          │
                          ├─ cudaMemcpyAsync DtoH（固定内存）
                          │
                          ├─ CPU NMS（逐类别）
                          │
                          └─ 回调 → 主线程
                                     │
                                     ├─ [有显示] cvtColor + 画框 + imshow
                                     └─ [headless] 存 JPEG / 只打印结果
```

| 阶段 | 输出形态 |
|---|---|
| 传感器 | 光子 |
| V4L2 缓冲区 | RG10 原始字节（1920×1080×2 = 4,147,200 B/帧） |
| CUDA 预处理 | NCHW float32 张量 `[1, 3, 640, 640]` |
| TensorRT | `[1, 8, 8400]`（4 坐标 + 4 类别） |
| NMS | `std::vector<Detection>`（原图坐标） |

---

## 关键设计

### 1. 零拷贝：`cudaHostRegister` 的作用

`mmap()` 给的是 CPU 虚拟地址，CUDA 并不认识。必须两步：

```cpp
cudaHostRegister(ptr, len, cudaHostRegisterDefault);   // 向 CUDA 登记：这是合法主机内存
cudaHostGetDevicePointer(&dev_ptr, ptr, 0);            // 取得设备侧地址
```

登记之后，kernel 读 `dev_ptr` 就是直接读 V4L2 缓冲区那块 DRAM。在 Jetson 统一内存（UMA）架构下，**全流程零次 `cudaMemcpy`**，这也是项目里找不到任何 HostToDevice 拷贝的原因。

> 注意：UMA 上 `ptr` 和 `dev_ptr` 数值通常相同，但语义不同。写成 `kernel<<<>>>(ptr)` 在 Tegra 上"碰巧"能跑，在 x86 上必崩。

风险点：这一步极易**内存不足**。请求 4 块缓冲区，每块 4.1 MB，共 16.6 MB 固定内存；若分辨率被驱动悄悄放大到 3280×2464，单帧就是 16 MB、四块 65 MB，`cudaHostRegister` 会直接报 `out of memory`。

### 2. 格式协商必须回读校验

`VIDIOC_S_FMT` 是**协商**而非命令。驱动有权改写你的请求，并且**通常不返回错误**。

实测案例：请求 OV5647 的 `1280×720`，驱动静默给了 `640×480`（该传感器不支持 720p），`S_FMT` 返回成功。若不校验，错误会一路传播，最后以"内存不足"这种完全错误的现象暴露。

因此代码在 `S_FMT` 之后做了三重校验：

```cpp
if (width_ != width || height_ != height)          → 报尺寸不符
if (fmt.fmt.pix.pixelformat != 期望的 fourcc)      → 报格式不符
printf(... bytes/frame)                            → 打印帧字节数供核对
```

**这是排查摄像头问题的第一道防线。**

### 3. 单 kernel 完成四件事

`bayer_to_nchw_rgb_letterbox_kernel` 在一次遍历中完成：

- **去马赛克**：以 2×2 四元组为采样单元，绿点有两个取平均，R/B 各取一点
- **缩放 + Letterbox**：保持宽高比，填充色 `114`（与 Ultralytics 训练一致）
- **HWC → NCHW** 布局转换
- **归一化**：`/ 65535.0f`（左对齐 10bit）

采样采用 **gather 模式**：每个线程负责一个输出像素，反查它该从输入哪里取——输出尺寸固定、边界天然对齐，无需原子操作。

对「四元组网格」做**双线性插值**而非最近邻，避免 1/3 缩放比（1920→640）下的锯齿和奇偶错位。

### 4. 双缓冲 + 三线程

- **采集线程**：阻塞在 `select`，`DQBUF` 取帧写入空闲缓冲槽，`swap` 索引后 `notify_one`
- **推理线程**：等待条件变量 → 取最新帧 → GPU 流水线 → NMS → 回调
- **主线程**：`cvtColor` / 画框 / 显示或存图

分工原则：**GPU 密集的任务和 CPU 密集的任务分线程**。色彩转换（1~2 ms）和显示（3~5 ms）若塞进推理线程，GPU 会在等待 CPU 时闲置。

`headless` 模式下更进一步：只在需要存图的那一帧才 `memcpy` 原始帧（4 MB），其余帧零额外拷贝。

### 5. 设备名必须固定

`/dev/videoN` 的编号由**驱动 probe 顺序**决定，重启后会互换。实测本板上 `video0`/`video1` 在重启后对调，导致程序打开了另一颗摄像头——**不报错，只是画面变了**。

用 udev 按设备属性建固定符号链接：

```udev
# /etc/udev/rules.d/99-jetson-camera.rules
SUBSYSTEM=="video4linux", ATTR{name}=="vi-output, imx219*",    SYMLINK+="cam_imx219"
SUBSYSTEM=="video4linux", ATTR{name}=="vi-output, nv_ov5647*", SYMLINK+="cam_ov5647"
SUBSYSTEM=="video4linux", ATTR{name}=="imx219 10-0010",        SYMLINK+="subdev_imx219"
SUBSYSTEM=="video4linux", ATTR{name}=="nv_ov5647 9-0036",      SYMLINK+="subdev_ov5647"
```

关键点：匹配 `ATTR{name}`（驱动写入的稳定名字），**不要**匹配 `KERNEL=="video0"`（那正是会变的部分）。

---

## 目录结构

```
jetson_dual_csi_yolo/
├── CMakeLists.txt
├── include/
│   ├── pipeline.hpp          # 双缓冲流水线接口与全部状态
│   ├── v4l2_manager.hpp      # V4L2 采集封装
│   ├── cuda_preprocessor.hpp # 预处理接口 + LetterboxInfo
│   ├── trt_engine.hpp        # TensorRT 封装 + Logger
│   └── nms_processor.hpp     # 后处理接口 + Detection 结构
├── src/
│   ├── main.cpp              # 命令行 / 显示 / FPS / headless
│   ├── pipeline.cpp          # 采集与推理两个线程的循环体
│   ├── v4l2_manager.cpp      # V4L2 六步 + 零拷贝登记
│   ├── cuda_preprocessor.cu  # 唯一的 CUDA kernel（Bayer → NCHW）
│   ├── trt_engine.cpp        # 引擎加载 / tensor 解析 / 异步推理
│   └── nms_processor.cpp     # 置信度过滤 / 坐标还原 / 逐类 NMS
├── models/
│   ├── best.onnx             # 导出的 ONNX（.engine 在目标机上生成）
│   └── best.engine           # TensorRT FP16 引擎（硬件绑定，不入库）
├── scripts/
│   ├── build.sh              # 一键编译
│   ├── run.sh                # 运行脚本（自动构建 engine / 校验设备）
│   └── export_engine.py      # pt → ONNX（备选路径，engine 用 trtexec 构建）
└── yolo/runs/detect/train3/  # 训练结果（仅保留 weights/best.pt）
```

---

## 依赖

```bash
# 系统（JetPack 6.x 已自带 CUDA / TensorRT / OpenCV）
sudo apt install -y v4l-utils        # v4l2-ctl、media-ctl，调试必备
```

编译期需要 `nvcc` 在 PATH 中（`find_package(CUDA)` 靠它探测）：

```bash
export PATH=/usr/local/cuda/bin:$PATH
```

---

## 快速开始

### 1. 固定设备名

```bash
sudo cp 99-jetson-camera.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules
sudo udevadm trigger --subsystem-match=video4linux

ls -l /dev/cam_*        # 应看到 cam_imx219 / cam_ov5647
```

### 2. 生成 TensorRT 引擎（在目标机上执行）

```bash
cd ~/jetson_dual_csi_yolo

# 建议先锁频，否则 tactic 选择会变慢、性能数据也不稳
sudo jetson_clocks

/usr/src/tensorrt/bin/trtexec \
  --onnx=models/best.onnx --fp16 \
  --saveEngine=models/best.engine \
  --memPoolSize=workspace:1024
```

> `.engine` 与硬件绑定，必须在目标 Jetson 上生成。FP16 下 ONNX 11 MB → engine 8.4 MB。
> 首次构建约 **7~8 分钟**（未锁频时可达 459 秒）。

### 3. 编译

```bash
export PATH=/usr/local/cuda/bin:$PATH
bash scripts/build.sh
```

产物：`build/yolo_detect`

### 4. 运行

```bash
# 有显示器的桌面环境：直接出窗口
./build/yolo_detect --engine models/best.engine

# SSH / 无显示器：自动进入 headless，每 30 帧存一张带框图
./build/yolo_detect --engine models/best.engine --save-dir snaps --save-every 30

# 纯性能测试：不存图、不做 CPU 侧处理
./build/yolo_detect --engine models/best.engine --headless
```

按 `Ctrl+C` 退出。`DISPLAY` 为空时会自动切换到 headless。

---

## 命令行参数

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--engine <path>` | `models/best.engine` | TensorRT 引擎路径 |
| `--device <path>` | `/dev/cam_imx219` | V4L2 设备节点（建议用 udev 固定名） |
| `--cam-w` / `--cam-h` | `1920` / `1080` | 采集分辨率，必须是传感器支持的离散模式 |
| `--conf <float>` | `0.5` | 置信度阈值 |
| `--bayer rggb\|bggr` | `rggb` | Bayer 排列：IMX219=`rggb`，OV5647=`bggr` |
| `--headless` | 自动 | 不创建窗口，结果存图或只打印 |
| `--save-dir <dir>` | 空 | 存图目录（不存在会自动创建） |
| `--save-every <N>` | `30` | 每 N 帧存一张 |
| `--dump-tensor <path>` | 空 | 导出一次预处理张量（640×640×3 float32），用于验证 kernel |

调试环境变量：

```bash
YOLO_NMS_DEBUG=1 ./build/yolo_detect ...   # 打印输出张量各通道数值范围
```

---

## 目标类别

模型基于 YOLO11n 微调，共 4 类，均为**俯拍、近距离、置于桌面**的场景：

| ID | 类别 | 说明 |
|----|------|------|
| 0 | `book` | 粉紫色豹纹笔记本 |
| 1 | `airpods` | 圆形挂件 |
| 2 | `baby` | 青白色小块 |
| 3 | `makeup` | 金色方盒 |

> 模型对训练分布之外的内容（如天花板、远景）置信度极低（实测最高仅 0.45%），因此**必须把目标物体以俯视角度置于镜头前**才能检出。

---

## 性能实测

测试条件：1920×1080@30 采集，FP16 引擎，`--headless`（不含显示开销）。

| 阶段 | 实测耗时 |
|---|---|
| CUDA 预处理（Bayer + Letterbox + NCHW） | **≈ 9.6 ms** |
| TensorRT FP16 推理 | **≈ 4.3 ms** |
| 异步 DtoH | ≈ 0.1 ms |
| CPU NMS | < 0.1 ms |
| **GPU 段合计** | **≈ 14.0 ms** |
| **端到端帧率** | **30 FPS（受摄像头 30 fps 上限约束）** |

纯引擎基准（`trtexec`，不含任何前后处理）：

```
GPU Compute Time: mean = 4.348 ms  median = 4.316 ms  p99 = 4.898 ms
Throughput:       229.5 qps
```

**当前瓶颈是预处理**（9.6 ms）：新 kernel 每个输出像素需读取 16 个散落的 16bit 值（4 个 Bayer 四元组 × 4 点），访存完全不连续。可优化方向：先做 2×2 binning 降到 960×540 再缩放，或改用共享内存分块加载。目标是压到 2 ms 以内。

---

## 已知限制

| 问题 | 说明 |
|---|---|
| **曝光/增益控件不生效** | `exposure`、`gain` 可通过 `v4l2-ctl` 设置并成功读回，但画面不变。该 L4T 版本的采集路径上这些控件由设备树固定配置决定，需走 Argus 才能动态控制 |
| **无双路支持** | 当前为单路实现：一个 `fd`、一个采集线程、一个引擎。双路需扩展为两个采集后端 + batch=2 推理 |
| **双缓冲归还竞态** | `captureLoop` 与 `inferLoop` 各有一处归还 V4L2 缓冲区的代码，互相靠索引猜测。若推理耗时超过 2 个采集周期，采集线程可能回收 GPU 正在读取的缓冲区，表现为画面撕裂而非崩溃。正确做法是显式状态机或单点归还 |
| **NMS 为 O(n²)** | 8400 候选，`conf=0.5` 过滤后通常 < 50 个，可接受；若把阈值降到 0.05，帧率会明显下降 |
| **`stride()` 假设无行填充** | 用 `width*2` 而非 `fmt.fmt.pix.bytesperline`。当前宽度均为 4 的倍数，紧排成立；换非常规宽度需修正 |
| **`S_PARM` 帧率设置基本无效** | 帧率由传感器模式决定，该 ioctl 在 `vi-output` 上通常被忽略，且未检查返回值 |

---

## 与上游版本的差异

上游项目（`wicriyy/jetson_camera`）面向 USB UVC 摄像头，本分支为适配板载 CSI 传感器做了如下改动：

| 项目 | 上游 | 本分支 |
|---|---|---|
| 摄像头 | USB UVC（`/dev/video0`） | CSI IMX219 / OV5647（udev 固定名） |
| 格式 | `YUYV`（`V4L2_PIX_FMT_YUYV`） | `RG10` / `BG10`（`V4L2_PIX_FMT_SRGGB10` / `SBGGR10`） |
| 分辨率 | 640×480 | 1920×1080 |
| 预处理 | YUYV → RGB（YUV 矩阵） | Bayer → RGB（2×2 四元组去马赛克 + 双线性） |
| 归一化 | `/255.0f` | `/65535.0f`（10bit 左对齐） |
| 显示 | 强制 `imshow` | 自动检测 `DISPLAY`，无显示则 headless 存图 |
| 设备管理 | 硬编码 `/dev/video0` | udev 按 `ATTR{name}` 建固定符号链接 |
| 格式校验 | 仅检查 pixelformat | 尺寸 + 格式 + 帧字节数三重校验 |
| 引擎构建 | Python 脚本（依赖 ultralytics） | 直接用 `trtexec` |

---

## 训练说明

基于 **YOLO11n**（Ultralytics）微调，配置见 `yolo/runs/detect/train3/args.yaml`：

- 输入尺寸：640×640
- 训练轮数：100 epochs
- 批大小：32
- 优化器：Auto（AdamW）
- 数据增强：Mosaic、MixUp、随机翻转、HSV 扰动

---

## License

MIT

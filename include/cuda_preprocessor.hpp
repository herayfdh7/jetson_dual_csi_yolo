#pragma once
#include <cuda_runtime.h>
#include <cstdint>

/**
 * CudaPreprocessor
 *
 * 单 CUDA 核函数，完成：
 *   YUYV (YUY2, V4L2_PIX_FMT_YUYV) 解码
 *   → Letterbox 等比缩放到 dst_w × dst_h（填充色 114）
 *   → 归一化 /255.0f
 *   → 输出 NCHW float32，通道顺序 RGB
 *
 * 输入：GPU 可访问的 YUYV 原始帧（Pinned / UMA）
 * 输出：GPU 设备内存，shape [1, 3, dst_h, dst_w]
 */
struct LetterboxInfo {
    float scale;
    int   pad_x;
    int   pad_y;
    int   src_w;
    int   src_h;
    int   dst_w;
    int   dst_h;
};

class CudaPreprocessor {
public:
    CudaPreprocessor() = default;
    ~CudaPreprocessor();

    bool init(int src_w, int src_h, int net_w = 640, int net_h = 640);
    void destroy();

    /**
     * 执行预处理（异步，在 stream 上提交）
     * @param yuyv_dev  YUYV 帧的设备/UMA 指针
     * @param stream    CUDA stream
     * @return 输出张量设备指针（float*，NCHW RGB）
     */
    float* process(const void* yuyv_dev, cudaStream_t stream);

    const LetterboxInfo& letterbox() const { return lb_; }
    float* output_dev() const { return output_dev_; }

private:
    float*        output_dev_ = nullptr;  // [1, 3, net_h, net_w]
    LetterboxInfo lb_{};
};

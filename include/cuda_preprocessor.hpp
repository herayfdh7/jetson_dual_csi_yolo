#pragma once
#include <cuda_runtime.h>
#include <cstdint>

/**
 * CudaPreprocessor
 *
 * 单 CUDA 核函数，完成：
 *   RAW Bayer（RG10 / BG10，10bit 在 16bit 容器里）
 *   → 2x2 四元组去马赛克（R / G / B 还原）
 *   → Letterbox 等比缩放到 dst_w × dst_h（填充色 114）
 *   → 归一化 /65535.0f
 *   → 输出 NCHW float32，通道顺序 RGB
 *
 * 输入：GPU 可访问的 RAW 帧（Pinned / UMA）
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
    int   scaled_w;   // 缩放后（未加 pad）的有效区域宽
    int   scaled_h;   // 缩放后（未加 pad）的有效区域高
};

class CudaPreprocessor {
public:
    CudaPreprocessor() = default;
    ~CudaPreprocessor();

    /**
     * @param rggb true = RGGB 排列（IMX219 / RG10）
     *             false = BGGR 排列（OV5647 / BG10）
     */
    bool init(int src_w, int src_h, int net_w = 640, int net_h = 640,
              bool rggb = true);
    void destroy();

    /**
     * 执行预处理（异步，在 stream 上提交）
     * @param raw_dev  RAW 帧的设备/UMA 指针（每像素 2 字节）
     * @param stream   CUDA stream
     * @return 输出张量设备指针（float*，NCHW RGB）
     */
    float* process(const void* raw_dev, cudaStream_t stream);

    const LetterboxInfo& letterbox() const { return lb_; }
    float* output_dev() const { return output_dev_; }

private:
    float*        output_dev_ = nullptr;  // [1, 3, net_h, net_w]
    LetterboxInfo lb_{};
    bool          rggb_ = true;
};

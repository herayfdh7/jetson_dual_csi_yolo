#pragma once
#include <string>
#include <vector>
#include <cstdint>
#include <cuda_runtime.h>

/**
 * V4L2Manager
 *
 * 封装 V4L2 MMAP 采集流程，并通过 cudaHostRegister 将每块
 * 内核缓冲区注册为 CUDA Pinned Memory，实现零拷贝采集管道。
 *
 * 帧格式：YUYV (V4L2_PIX_FMT_YUYV)，每帧大小 = width * height * 2
 */
class V4L2Manager {
public:
    struct FrameBuffer {
        void*    ptr      = nullptr;   // mmap 用户空间地址（同时是 Pinned Memory），CPU地址
        void*    dev_ptr  = nullptr;   // 对应 CUDA 设备指针（Jetson UMA 直接访问）
        size_t   length   = 0;
        int      index    = -1;        // v4l2驱动给的缓冲区编号
    };

    V4L2Manager() = default;
    ~V4L2Manager();

    V4L2Manager(const V4L2Manager&)            = delete;
    V4L2Manager& operator=(const V4L2Manager&) = delete;

    bool open(const std::string& device, int width, int height,
              int fps = 30, int n_bufs = 4);

    bool startStream();
    bool stopStream();

    bool captureFrame(FrameBuffer& out_frame);
    bool releaseFrame(const FrameBuffer& frame);

    int width()  const { return width_;  }
    int height() const { return height_; }
    int stride() const { return width_ * 2; } // YUYV: 2 bytes/pixel

    void close();

private:
    int                       fd_      = -1;
    int                       width_   = 0;
    int                       height_  = 0;
    std::vector<FrameBuffer>  buffers_;
    bool                      streaming_ = false;

    bool requestBuffers(int n_bufs);
    bool mmapBuffers();
    void unmapBuffers();
    bool registerCudaPinnedMemory();
    void unregisterCudaPinnedMemory();
};

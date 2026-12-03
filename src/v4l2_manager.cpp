#include "v4l2_manager.hpp"

#include <fcntl.h>
#include <unistd.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <linux/videodev2.h>
#include <cerrno>
#include <cstring>
#include <cstdio>
#include <cassert>

// 一个必须的重试循环
/*
    EINTR 的意思是「系统调用被信号打断」。你的程序注册了 SIGINT（main.cpp 里那个 sig_handler），所以按 Ctrl+C 时，正在执行的 ioctl 可能返回 EINTR 而不是真的失败。
如果不重试，一次 Ctrl+C 就会让 DQBUF 假装出错、程序走进错误分支。这是异步信号处理的经典坑，几乎每个生产级 V4L2 代码都有这七行。
*/

static int xioctl(int fd, unsigned long req, void* arg) {
    int r;
    do { r = ioctl(fd, req, arg); } while (r == -1 && errno == EINTR);
    return r;
}

// ─────────────────────────────────────────────────────────────────────────────

V4L2Manager::~V4L2Manager() { close(); }

// 释放资源
void V4L2Manager::close() {
    if (streaming_) stopStream(); // ① 先停流
    unregisterCudaPinnedMemory(); // ② 再取消 CUDA 登记
    unmapBuffers();               // ③ 再解除映射
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; } // ④ 最后关设备
}

bool V4L2Manager::open(const std::string& device, int width, int height,
                       int fps, int n_bufs)
{
    width_  = width;
    height_ = height;

    fd_ = ::open(device.c_str(), O_RDWR | O_NONBLOCK);
    if (fd_ < 0) { perror(("[V4L2] open " + device).c_str()); return false; }

    v4l2_capability cap{};
    if (xioctl(fd_, VIDIOC_QUERYCAP, &cap) < 0) {  // 能力获取
        perror("[V4L2] VIDIOC_QUERYCAP"); return false;
    }
    if (!(cap.capabilities & V4L2_CAP_VIDEO_CAPTURE)) {  
        fprintf(stderr, "[V4L2] Not a video capture device\n"); return false;
    }
    if (!(cap.capabilities & V4L2_CAP_STREAMING)) {
        fprintf(stderr, "[V4L2] Device does not support streaming\n"); return false;
    }

    //VIDIOC_S_FMT 设置CSI摄像头参数
    v4l2_format fmt{};
    fmt.type                = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width       = width;
    fmt.fmt.pix.height      = height;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_SRGGB10;
    fmt.fmt.pix.field       = V4L2_FIELD_NONE;
    if (xioctl(fd_, VIDIOC_S_FMT, &fmt) < 0) {   // 设置CSI摄像头参数
        perror("[V4L2] VIDIOC_S_FMT"); return false;
    }
    width_  = static_cast<int>(fmt.fmt.pix.width);
    height_ = static_cast<int>(fmt.fmt.pix.height);

    // ── 协商结果校验 ──
    // S_FMT 是"协商"不是"命令"：驱动有权改写，且通常不报错。
    // 不校验，错误就会静默传播到下游，最后以"内存不足"这种假象暴露。
    if (width_ != width || height_ != height) {
        fprintf(stderr, "[V4L2] size negotiated %dx%d, requested %dx%d\n",
                width_, height_, width, height);
        return false;
    }
    if (fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_SRGGB10) {
        fprintf(stderr, "[V4L2] RG10 unsupported, driver returned fourcc 0x%08x\n",
                fmt.fmt.pix.pixelformat);
        return false;
    }
    printf("[V4L2] Format: RG10 (SRGGB10) %dx%d | %zu bytes/frame\n",
           width_, height_, static_cast<size_t>(width_) * height_ * 2);


    // open里的三个子步骤，申请并映射Buffer到用户空间 cpu和cuda直接操作这块物理内存，无需
    if (!requestBuffers(n_bufs)) return false;
    if (!mmapBuffers())          return false;
    if (!registerCudaPinnedMemory()) return false;

    printf("[V4L2] Initialized: %d buffers, zero-copy pinned\n",
           static_cast<int>(buffers_.size()));
    return true;
}

// 申请缓冲区BUffer
bool V4L2Manager::requestBuffers(int n_bufs) {
    v4l2_requestbuffers req{};
    req.count  = n_bufs;
    req.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_REQBUFS, &req) < 0) {
        perror("[V4L2] VIDIOC_REQBUFS"); return false;
    }
    if (req.count < 2) {
        fprintf(stderr, "[V4L2] Insufficient buffer memory\n"); return false;
    }
    buffers_.resize(req.count);
    return true;
}


// 申请完Buffer后要映射缓冲区虚拟地址
bool V4L2Manager::mmapBuffers() {
    for (size_t i = 0; i < buffers_.size(); ++i) {
        v4l2_buffer buf{};
        buf.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index  = static_cast<uint32_t>(i);
        if (xioctl(fd_, VIDIOC_QUERYBUF, &buf) < 0) {
            perror("[V4L2] VIDIOC_QUERYBUF"); return false;
        }
        buffers_[i].length = buf.length;
        buffers_[i].index  = static_cast<int>(i);
        buffers_[i].ptr = mmap(nullptr, buf.length,
                               PROT_READ | PROT_WRITE,
                               MAP_SHARED, fd_, buf.m.offset);
        if (buffers_[i].ptr == MAP_FAILED) {
            perror("[V4L2] mmap"); return false;
        }
    }
    return true;
}


// 释放mmap映射的buffer区
void V4L2Manager::unmapBuffers() {
    for (auto& b : buffers_) {
        if (b.ptr && b.ptr != MAP_FAILED) {
            munmap(b.ptr, b.length);
            b.ptr = nullptr;
        }
    }
    buffers_.clear();
}

//登记cuda设备，将buffer内存登记为GPU内核可以直接使用的，实现零拷贝
bool V4L2Manager::registerCudaPinnedMemory() {
    for (auto& b : buffers_) {
        cudaError_t err = cudaHostRegister(b.ptr, b.length,
                                           cudaHostRegisterDefault);
        if (err != cudaSuccess) {
            fprintf(stderr, "[CUDA] cudaHostRegister failed: %s\n",
                    cudaGetErrorString(err));
            return false;
        }
        err = cudaHostGetDevicePointer(&b.dev_ptr, b.ptr, 0);
        if (err != cudaSuccess) {
            fprintf(stderr, "[CUDA] cudaHostGetDevicePointer failed: %s\n",
                    cudaGetErrorString(err));
            return false;
        }
    }
    return true;
}

void V4L2Manager::unregisterCudaPinnedMemory() {
    for (auto& b : buffers_) {
        if (b.ptr && b.ptr != MAP_FAILED) {
            cudaHostUnregister(b.ptr);
            b.dev_ptr = nullptr;
        }
    }
}

// 初始化摄像头，QBUF后再STEAMON
bool V4L2Manager::startStream() {
    for (size_t i = 0; i < buffers_.size(); ++i) {
        v4l2_buffer buf{};
        buf.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE;
        buf.memory = V4L2_MEMORY_MMAP;
        buf.index  = static_cast<uint32_t>(i);
        if (xioctl(fd_, VIDIOC_QBUF, &buf) < 0) {
            perror("[V4L2] VIDIOC_QBUF"); return false;
        }
    }
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (xioctl(fd_, VIDIOC_STREAMON, &type) < 0) {
        perror("[V4L2] VIDIOC_STREAMON"); return false;
    }
    streaming_ = true;
    printf("[V4L2] Stream started\n");
    return true;
}

bool V4L2Manager::stopStream() {
    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    xioctl(fd_, VIDIOC_STREAMOFF, &type);
    streaming_ = false;
    return true;
}

// Buffer交给应用层，RAW出队
bool V4L2Manager::captureFrame(FrameBuffer& out_frame) {
    fd_set fds;
    FD_ZERO(&fds);
    FD_SET(fd_, &fds);
    timeval tv{2, 0};
    int r = select(fd_ + 1, &fds, nullptr, nullptr, &tv);
    if (r <= 0) {
        if (r == 0) fprintf(stderr, "[V4L2] select timeout\n");
        else        perror("[V4L2] select");
        return false;
    }

    v4l2_buffer buf{};
    buf.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    if (xioctl(fd_, VIDIOC_DQBUF, &buf) < 0) {
        perror("[V4L2] VIDIOC_DQBUF"); return false;
    }

    out_frame       = buffers_[buf.index];
    out_frame.index = static_cast<int>(buf.index);
    return true;
}


// Buffer交给驱动层，RAW入队
bool V4L2Manager::releaseFrame(const FrameBuffer& frame) {
    v4l2_buffer buf{};
    buf.type   = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    buf.memory = V4L2_MEMORY_MMAP;
    buf.index  = static_cast<uint32_t>(frame.index);
    if (xioctl(fd_, VIDIOC_QBUF, &buf) < 0) {
        perror("[V4L2] VIDIOC_QBUF (release)"); return false;
    }
    return true;
}

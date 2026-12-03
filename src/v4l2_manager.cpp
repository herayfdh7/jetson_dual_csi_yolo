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

static int xioctl(int fd, unsigned long req, void* arg) {
    int r;
    do { r = ioctl(fd, req, arg); } while (r == -1 && errno == EINTR);
    return r;
}

// ─────────────────────────────────────────────────────────────────────────────

V4L2Manager::~V4L2Manager() { close(); }

void V4L2Manager::close() {
    if (streaming_) stopStream();
    unregisterCudaPinnedMemory();
    unmapBuffers();
    if (fd_ >= 0) { ::close(fd_); fd_ = -1; }
}

bool V4L2Manager::open(const std::string& device, int width, int height,
                       int fps, int n_bufs)
{
    width_  = width;
    height_ = height;

    fd_ = ::open(device.c_str(), O_RDWR | O_NONBLOCK);
    if (fd_ < 0) { perror(("[V4L2] open " + device).c_str()); return false; }

    v4l2_capability cap{};
    if (xioctl(fd_, VIDIOC_QUERYCAP, &cap) < 0) {
        perror("[V4L2] VIDIOC_QUERYCAP"); return false;
    }
    if (!(cap.capabilities & V4L2_CAP_VIDEO_CAPTURE)) {
        fprintf(stderr, "[V4L2] Not a video capture device\n"); return false;
    }
    if (!(cap.capabilities & V4L2_CAP_STREAMING)) {
        fprintf(stderr, "[V4L2] Device does not support streaming\n"); return false;
    }

    // YUYV 格式
    v4l2_format fmt{};
    fmt.type                = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    fmt.fmt.pix.width       = width;
    fmt.fmt.pix.height      = height;
    fmt.fmt.pix.pixelformat = V4L2_PIX_FMT_YUYV;
    fmt.fmt.pix.field       = V4L2_FIELD_NONE;
    if (xioctl(fd_, VIDIOC_S_FMT, &fmt) < 0) {
        perror("[V4L2] VIDIOC_S_FMT"); return false;
    }
    width_  = static_cast<int>(fmt.fmt.pix.width);
    height_ = static_cast<int>(fmt.fmt.pix.height);
    if (fmt.fmt.pix.pixelformat != V4L2_PIX_FMT_YUYV) {
        fprintf(stderr, "[V4L2] YUYV format not supported by device\n"); return false;
    }
    printf("[V4L2] Format: YUYV %dx%d\n", width_, height_);

    v4l2_streamparm parm{};
    parm.type                                  = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe.numerator   = 1;
    parm.parm.capture.timeperframe.denominator = fps;
    xioctl(fd_, VIDIOC_S_PARM, &parm);

    if (!requestBuffers(n_bufs)) return false;
    if (!mmapBuffers())          return false;
    if (!registerCudaPinnedMemory()) return false;

    printf("[V4L2] Initialized: %d buffers, zero-copy pinned\n",
           static_cast<int>(buffers_.size()));
    return true;
}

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

void V4L2Manager::unmapBuffers() {
    for (auto& b : buffers_) {
        if (b.ptr && b.ptr != MAP_FAILED) {
            munmap(b.ptr, b.length);
            b.ptr = nullptr;
        }
    }
    buffers_.clear();
}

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

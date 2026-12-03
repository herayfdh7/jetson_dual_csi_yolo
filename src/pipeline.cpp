#include "pipeline.hpp"
#include <cstdio>
#include <cassert>
#include <chrono>

using clk = std::chrono::steady_clock;
using ms  = std::chrono::duration<double, std::milli>;

// ─────────────────────────────────────────────────────────────────────────────

bool DoubleBufPipeline::init(const Config& cfg, DetCallback callback) {
    callback_ = std::move(callback);

    if (!v4l2_.open(cfg.device, cfg.cam_w, cfg.cam_h, cfg.fps)) {
        fprintf(stderr, "[Pipeline] V4L2 open failed\n"); return false;
    }
    if (!preprocessor_.init(v4l2_.width(), v4l2_.height(),
                             cfg.net_size, cfg.net_size, cfg.bayer_rggb)) {
        fprintf(stderr, "[Pipeline] Preprocessor init failed\n"); return false;
    }
    if (!engine_.loadEngine(cfg.engine_path)) {
        fprintf(stderr, "[Pipeline] TRT engine load failed\n"); return false;
    }

    nms_.init(cfg.conf_thresh, cfg.nms_thresh,
              cfg.num_classes, cfg.class_names);

    dump_tensor_path_ = cfg.dump_tensor_path;

    cudaError_t err = cudaStreamCreate(&stream_);
    if (err != cudaSuccess) {
        fprintf(stderr, "[Pipeline] cudaStreamCreate failed: %s\n",
                cudaGetErrorString(err));
        return false;
    }

    output_bytes_ = static_cast<size_t>(
        engine_.outputChannels()) * engine_.outputBoxes() * sizeof(float);
    err = cudaMallocHost(&output_host_, output_bytes_);
    if (err != cudaSuccess) {
        fprintf(stderr, "[Pipeline] cudaMallocHost failed: %s\n",
                cudaGetErrorString(err));
        return false;
    }

    printf("[Pipeline] Init OK | cam=%dx%d net=%d engine=%s\n",
           v4l2_.width(), v4l2_.height(), cfg.net_size,
           cfg.engine_path.c_str());
    return true;
}

// ─────────────────────────────────────────────────────────────────────────────

bool DoubleBufPipeline::start() {
    if (!v4l2_.startStream()) return false;
    stop_flag_ = false;
    running_   = true;
    capture_thread_ = std::thread(&DoubleBufPipeline::captureLoop, this);
    infer_thread_   = std::thread(&DoubleBufPipeline::inferLoop,   this);
    printf("[Pipeline] Started\n");
    return true;
}

void DoubleBufPipeline::stop() {
    bool expected = true;
    if (!running_.compare_exchange_strong(expected, false)) return;

    stop_flag_ = true;
    buf_cv_.notify_all();
    if (capture_thread_.joinable()) capture_thread_.join();
    if (infer_thread_.joinable())   infer_thread_.join();
    v4l2_.stopStream();

    engine_.destroy();
    preprocessor_.destroy();
    if (stream_) { cudaStreamDestroy(stream_); stream_ = nullptr; }
    if (output_host_) { cudaFreeHost(output_host_); output_host_ = nullptr; }

    printf("[Pipeline] Stopped\n");
}

// ─────────────────────────────────────────────────────────────────────────────
// 采集线程（生产者）

void DoubleBufPipeline::captureLoop() {
    int  cap_cnt = 0;
    auto cap_t0  = clk::now();

    while (!stop_flag_) {
        V4L2Manager::FrameBuffer frame;
        if (!v4l2_.captureFrame(frame)) continue;

        if (++cap_cnt >= 30) {
            double elapsed = ms(clk::now() - cap_t0).count();
            printf("[CAP ] camera deliver %.1f fps\n", cap_cnt * 1000.0 / elapsed);
            cap_cnt = 0;
            cap_t0  = clk::now();
        }

        {
            std::unique_lock<std::mutex> lk(buf_mtx_);
            auto& wb = buf_[write_buf_];
            if (wb.valid) {
                V4L2Manager::FrameBuffer tmp;
                tmp.index = wb.v4l2_idx;
                v4l2_.releaseFrame(tmp);
                wb.valid = false;
            }
            wb.dev_ptr  = frame.dev_ptr;
            wb.cpu_ptr  = frame.ptr;
            wb.v4l2_idx = frame.index;
            wb.valid    = true;

            std::swap(write_buf_, read_buf_);
            frame_ready_ = true;
        }
        buf_cv_.notify_one();
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// 推理线程（消费者）

void DoubleBufPipeline::inferLoop() {
    int frame_id = 0;

    while (!stop_flag_) {
        PinnedFrame cur_frame;
        {
            std::unique_lock<std::mutex> lk(buf_mtx_);
            buf_cv_.wait(lk, [this]{ return frame_ready_ || stop_flag_.load(); });
            if (stop_flag_) break;

            cur_frame    = buf_[read_buf_];
            frame_ready_ = false;
        }

        if (!cur_frame.valid || !cur_frame.dev_ptr) continue;

        auto t0 = clk::now();

        // 1. CUDA 预处理（YUYV → NCHW RGB float32，含 Letterbox，零拷贝）
        float* input_dev = preprocessor_.process(cur_frame.dev_ptr, stream_);

        // 2. TRT 推理（异步）
        engine_.infer(input_dev, stream_);

        // 3. 异步 DtoH 拷贝推理结果
        cudaMemcpyAsync(output_host_, engine_.outputDevice(),
                        output_bytes_, cudaMemcpyDeviceToHost, stream_);

        // 4. 同步等待 GPU 完成
        cudaStreamSynchronize(stream_);
        auto t1 = clk::now();

        // 4.5 调试：导出一次预处理张量，用于验证 CUDA kernel 输出
        if (!dump_tensor_path_.empty() && !dumped_ && frame_id == 20) {
            const int nw = preprocessor_.letterbox().dst_w;
            const int nh = preprocessor_.letterbox().dst_h;
            size_t n = static_cast<size_t>(3) * nh * nw;
            std::vector<float> h(n);
            cudaMemcpy(h.data(), preprocessor_.output_dev(),
                       n * sizeof(float), cudaMemcpyDeviceToHost);
            FILE* fp = fopen(dump_tensor_path_.c_str(), "wb");
            if (fp) {
                fwrite(h.data(), sizeof(float), n, fp);
                fclose(fp);
                printf("[Pipeline] dumped %dx%dx3 float tensor -> %s\n",
                       nw, nh, dump_tensor_path_.c_str());
            }
            dumped_ = true;
        }

        // 5. NMS 后处理
        const auto& lb = preprocessor_.letterbox();
        auto dets = nms_.process(
            output_host_,
            engine_.outputChannels(), engine_.outputBoxes(),
            lb.scale, lb.pad_x, lb.pad_y,
            lb.src_w, lb.src_h);
        auto t2 = clk::now();

        // 6. 回调（携带 YUYV CPU 指针，主线程负责 cvtColor）
        if (callback_) callback_(dets, frame_id++,
                                  cur_frame.cpu_ptr,
                                  v4l2_.width(), v4l2_.height());
        auto t3 = clk::now();

        if (frame_id % 90 == 0) {
            printf("[INFER] gpu=%.1fms  nms=%.1fms  cb=%.1fms  total=%.1fms\n",
                   ms(t1 - t0).count(),
                   ms(t2 - t1).count(),
                   ms(t3 - t2).count(),
                   ms(t3 - t0).count());
        }

        // 7. 归还 V4L2 缓冲区
        {
            std::lock_guard<std::mutex> lk(buf_mtx_);
            auto& rb = buf_[read_buf_];
            if (rb.valid && rb.v4l2_idx == cur_frame.v4l2_idx) {
                V4L2Manager::FrameBuffer tmp;
                tmp.index = cur_frame.v4l2_idx;
                v4l2_.releaseFrame(tmp);
                rb.valid = false;
            }
        }
    }
}

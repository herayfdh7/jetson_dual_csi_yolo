#pragma once
#include "v4l2_manager.hpp"
#include "cuda_preprocessor.hpp"
#include "trt_engine.hpp"
#include "nms_processor.hpp"

#include <atomic>
#include <mutex>
#include <condition_variable>
#include <thread>
#include <vector>
#include <string>
#include <functional>

/**
 * DoubleBufPipeline
 *
 * 双缓冲生产者-消费者流水线：
 *
 *   [采集线程]            [推理线程]
 *   V4L2 captureFrame →  双缓冲 →  CUDA预处理 → TRT推理 → NMS → callback
 *
 * 时序：采集 (33.3ms) 与 GPU推理 (≈12ms) 充分重叠，
 *       稳态端到端延迟 ≤ 1 帧采集周期。
 */
class DoubleBufPipeline {
public:
    // 每帧检测结果回调（携带 RAW CPU 指针供可视化使用）
    using DetCallback = std::function<void(const std::vector<Detection>&,
                                           int frame_id,
                                           const void* raw_cpu_ptr,
                                           int src_w, int src_h)>;

    DoubleBufPipeline()  = default;
    ~DoubleBufPipeline() { stop(); }

    struct Config {
        std::string device       = "/dev/video0";
        std::string engine_path;
        int         cam_w        = 1920;
        int         cam_h        = 1080;
        int         fps          = 30;
        int         net_size     = 640;
        int         num_classes  = 4;
        float       conf_thresh  = 0.5f;
        float       nms_thresh   = 0.45f;
        std::vector<std::string> class_names;
        bool        bayer_rggb   = true;   // true=RGGB(IMX219) false=BGGR(OV5647)
        std::string dump_tensor_path;      // 非空则在第 20 帧导出一次预处理张量
    };

    bool init(const Config& cfg, DetCallback callback);
    bool start();
    void stop();

    bool running() const { return running_; }

private:
    // ── 双缓冲区 ────────────────────────────────────────────────────────────
    struct PinnedFrame {
        void*  dev_ptr  = nullptr;   // RAW 帧 UMA 设备指针（来自 V4L2Manager）
        void*  cpu_ptr  = nullptr;   // RAW 帧 CPU mmap 地址（供可视化使用）
        int    v4l2_idx = -1;        // V4L2 缓冲区索引（releaseFrame 用）
        bool   valid    = false;
    };

    PinnedFrame   buf_[2];           // 双缓冲区 A/B
    int           write_buf_ = 0;    // 采集线程当前写缓冲索引
    int           read_buf_  = 1;    // 推理线程当前读缓冲索引
    bool          frame_ready_ = false;

    std::mutex              buf_mtx_;
    std::condition_variable buf_cv_;

    // ── 成员对象 ────────────────────────────────────────────────────────────
    V4L2Manager       v4l2_;
    CudaPreprocessor  preprocessor_;
    TrtEngine         engine_;
    NmsProcessor      nms_;
    DetCallback       callback_;

    cudaStream_t      stream_ = nullptr;

    // 推理输出（主机固定内存，异步 DtoH）
    std::string       dump_tensor_path_;
    bool              dumped_ = false;
    float*            output_host_ = nullptr;
    size_t            output_bytes_ = 0;

    std::thread       capture_thread_;
    std::thread       infer_thread_;
    std::atomic<bool> running_{false};
    std::atomic<bool> stop_flag_{false};

    void captureLoop();
    void inferLoop();
};

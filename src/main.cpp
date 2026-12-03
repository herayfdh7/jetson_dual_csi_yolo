#include "pipeline.hpp"
#include <opencv2/opencv.hpp>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <atomic>
#include <mutex>
#include <vector>

// ─────────────────────────────────────────────────────────────────────────────

static std::atomic<bool> g_quit{false};
static DoubleBufPipeline* g_pipeline_ptr = nullptr;

static void sig_handler(int) {
    g_quit = true;
    if (g_pipeline_ptr) g_pipeline_ptr->stop();
}

// ─────────────────────────────────────────────────────────────────────────────
// 推理线程只做快速 memcpy（YUYV, ≈0.3ms），cvtColor 由主线程完成

struct DisplayData {
    std::vector<uint8_t>   yuyv;
    std::vector<Detection> dets;
    double                 fps   = 0.0;
    int                    w     = 0;
    int                    h     = 0;
    bool                   ready = false;
};

static std::mutex  g_disp_mtx;
static DisplayData g_disp;
static DisplayData g_disp_back;

// ─────────────────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    DoubleBufPipeline::Config cfg;
    cfg.device      = "/dev/video0";
    cfg.engine_path = "models/best.engine";
    cfg.cam_w       = 640;
    cfg.cam_h       = 480;
    cfg.fps         = 30;
    cfg.net_size    = 640;
    cfg.num_classes = 4;
    cfg.conf_thresh = 0.5f;
    cfg.nms_thresh  = 0.45f;
    cfg.class_names = {"book", "airpods", "baby", "makeup"};

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "--engine" && i+1 < argc) cfg.engine_path = argv[++i];
        if (arg == "--device" && i+1 < argc) cfg.device      = argv[++i];
        if (arg == "--conf"   && i+1 < argc) cfg.conf_thresh = std::stof(argv[++i]);
    }

    std::signal(SIGINT,  sig_handler);
    std::signal(SIGTERM, sig_handler);

    DoubleBufPipeline pipeline;
    g_pipeline_ptr = &pipeline;

    int    frame_count = 0;
    auto   t_start     = std::chrono::steady_clock::now();
    double current_fps = 0.0;

    const std::vector<cv::Scalar> CLASS_COLORS = {
        {0, 255,   0},
        {0, 165, 255},
        {0,   0, 255},
        {255, 0, 255},
    };

    // ── 检测结果回调（推理线程）：仅做 memcpy
    auto callback = [&](const std::vector<Detection>& dets,
                        int frame_id,
                        const void* yuyv_cpu_ptr,
                        int src_w, int src_h)
    {
        ++frame_count;
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - t_start).count();
        if (elapsed >= 1.0) {
            current_fps = frame_count / elapsed;
            printf("[FPS] %.1f  frame=%d\n", current_fps, frame_id);
            frame_count = 0;
            t_start     = now;
        }

        if (!dets.empty()) {
            printf("Frame %d: %zu detection(s)\n", frame_id, dets.size());
            for (const auto& d : dets) {
                const char* cls = (d.class_id < (int)cfg.class_names.size())
                                      ? cfg.class_names[d.class_id].c_str()
                                      : "unknown";
                printf("  [%s] conf=%.2f  box=(%.0f,%.0f)-(%.0f,%.0f)\n",
                       cls, d.confidence, d.x1, d.y1, d.x2, d.y2);
            }
        }

        if (!yuyv_cpu_ptr) return;

        const size_t yuyv_sz = static_cast<size_t>(src_w) * src_h * 2;
        g_disp_back.yuyv.resize(yuyv_sz);
        std::memcpy(g_disp_back.yuyv.data(), yuyv_cpu_ptr, yuyv_sz);
        g_disp_back.dets  = dets;
        g_disp_back.fps   = current_fps;
        g_disp_back.w     = src_w;
        g_disp_back.h     = src_h;
        g_disp_back.ready = true;

        {
            std::lock_guard<std::mutex> lk(g_disp_mtx);
            std::swap(g_disp, g_disp_back);
        }
    };

    if (!pipeline.init(cfg, callback)) {
        fprintf(stderr, "[main] Pipeline init failed\n"); return 1;
    }
    if (!pipeline.start()) {
        fprintf(stderr, "[main] Pipeline start failed\n"); return 1;
    }

    printf("[main] Running... Press Ctrl+C or ESC to stop\n");

    // ── 主线程：cvtColor(YUYV→BGR) + 绘图 + imshow
    cv::namedWindow("YOLO Detection", cv::WINDOW_AUTOSIZE);
    DisplayData local;

    while (!g_quit && pipeline.running()) {
        bool has_frame = false;
        {
            std::lock_guard<std::mutex> lk(g_disp_mtx);
            if (g_disp.ready) {
                std::swap(local, g_disp);
                g_disp.ready = false;
                has_frame    = true;
            }
        }

        if (has_frame) {
            cv::Mat yuyvMat(local.h, local.w, CV_8UC2, local.yuyv.data());
            cv::Mat bgrMat;
            cv::cvtColor(yuyvMat, bgrMat, cv::COLOR_YUV2BGR_YUYV);

            for (const auto& d : local.dets) {
                const cv::Scalar& color =
                    (d.class_id < (int)CLASS_COLORS.size())
                        ? CLASS_COLORS[d.class_id]
                        : cv::Scalar(255, 255, 255);
                cv::rectangle(bgrMat,
                              cv::Point((int)d.x1, (int)d.y1),
                              cv::Point((int)d.x2, (int)d.y2),
                              color, 2);
                std::string label =
                    (d.class_id < (int)cfg.class_names.size()
                         ? cfg.class_names[d.class_id] : "unknown")
                    + " " + std::to_string((int)(d.confidence * 100)) + "%";
                int baseline = 0;
                cv::Size tsz = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                               0.5, 1, &baseline);
                int ly = std::max((int)d.y1 - 4, tsz.height + 4);
                cv::rectangle(bgrMat,
                              cv::Point((int)d.x1, ly - tsz.height - 4),
                              cv::Point((int)d.x1 + tsz.width, ly + baseline - 4),
                              color, cv::FILLED);
                cv::putText(bgrMat, label, cv::Point((int)d.x1, ly - 4),
                            cv::FONT_HERSHEY_SIMPLEX, 0.5,
                            cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
            }

            char fpsbuf[32];
            snprintf(fpsbuf, sizeof(fpsbuf), "FPS: %.1f", local.fps);
            cv::putText(bgrMat, fpsbuf, cv::Point(10, 28),
                        cv::FONT_HERSHEY_SIMPLEX, 0.9,
                        cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
            cv::putText(bgrMat, fpsbuf, cv::Point(10, 28),
                        cv::FONT_HERSHEY_SIMPLEX, 0.9,
                        cv::Scalar(0, 255, 0), 2, cv::LINE_AA);

            cv::imshow("YOLO Detection", bgrMat);
        }

        int key = cv::waitKey(1);
        if (key == 27) {
            g_quit = true;
            pipeline.stop();
        }
    }

    cv::destroyAllWindows();
    return 0;
}

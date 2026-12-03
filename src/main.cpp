#include "pipeline.hpp"
#include <opencv2/opencv.hpp>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <chrono>
#include <atomic>
#include <mutex>
#include <thread>
#include <vector>
#include <string>
#include <filesystem>

// ─────────────────────────────────────────────────────────────────────────────

static std::atomic<bool> g_quit{false};
static DoubleBufPipeline* g_pipeline_ptr = nullptr;

static void sig_handler(int) {
    g_quit = true;
    if (g_pipeline_ptr) g_pipeline_ptr->stop();
}

// ─────────────────────────────────────────────────────────────────────────────
// 推理线程只做快速 memcpy（RAW, 1920x1080 ≈ 4MB），
// 去马赛克 / 画框 / 存图全部交给主线程。
// headless 模式下更进一步：只在需要存图的那一帧才拷贝，其余帧零拷贝开销。

struct DisplayData {
    std::vector<uint8_t>   raw;       // RAW Bayer 原始字节（16bit 容器）
    std::vector<Detection> dets;
    double                 fps   = 0.0;
    int                    w     = 0;
    int                    h     = 0;
    int                    frame_id = 0;
    bool                   ready = false;
};

static std::mutex  g_disp_mtx;
static DisplayData g_disp;
static DisplayData g_disp_back;

// ─────────────────────────────────────────────────────────────────────────────

int main(int argc, char** argv) {
    DoubleBufPipeline::Config cfg;
    cfg.device      = "/dev/cam_imx219";
    cfg.engine_path = "models/best.engine";
    cfg.cam_w       = 1920;
    cfg.cam_h       = 1080;
    cfg.fps         = 30;
    cfg.net_size    = 640;
    cfg.num_classes = 4;
    cfg.conf_thresh = 0.5f;
    cfg.nms_thresh  = 0.45f;
    cfg.class_names = {"book", "airpods", "baby", "makeup"};
    cfg.bayer_rggb  = true;          // IMX219=RGGB, OV5647=BGGR

    bool        headless   = false;
    std::string save_dir;
    int         save_every = 30;

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if      (arg == "--engine" && i + 1 < argc) cfg.engine_path = argv[++i];
        else if (arg == "--device" && i + 1 < argc) cfg.device      = argv[++i];
        else if (arg == "--conf"   && i + 1 < argc) cfg.conf_thresh = std::stof(argv[++i]);
        else if (arg == "--cam-w"  && i + 1 < argc) cfg.cam_w       = std::stoi(argv[++i]);
        else if (arg == "--cam-h"  && i + 1 < argc) cfg.cam_h       = std::stoi(argv[++i]);
        else if (arg == "--save-dir"   && i + 1 < argc) save_dir    = argv[++i];
        else if (arg == "--save-every" && i + 1 < argc) save_every  = std::stoi(argv[++i]);
        else if (arg == "--dump-tensor" && i + 1 < argc) cfg.dump_tensor_path = argv[++i];
        else if (arg == "--headless") headless = true;
        else if (arg == "--bayer"  && i + 1 < argc) {
            std::string v = argv[++i];
            cfg.bayer_rggb = (v == "rggb" || v == "RGGB");
        }
    }

    // 没有显示设备时自动进入 headless（SSH 下必然如此）
    if (!std::getenv("DISPLAY")) headless = true;

    if (!save_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(save_dir, ec);
        if (ec) {
            fprintf(stderr, "[main] cannot create %s: %s\n",
                    save_dir.c_str(), ec.message().c_str());
            return 1;
        }
    }

    printf("[main] device=%s bayer=%s headless=%d save_dir=%s every=%d\n",
           cfg.device.c_str(), cfg.bayer_rggb ? "RGGB" : "BGGR",
           (int)headless, save_dir.empty() ? "(none)" : save_dir.c_str(),
           save_every);

    std::signal(SIGINT,  sig_handler);
    std::signal(SIGTERM, sig_handler);

    DoubleBufPipeline pipeline;
    g_pipeline_ptr = &pipeline;

    int    frame_count = 0;
    int    saved       = 0;
    auto   t_start     = std::chrono::steady_clock::now();
    double current_fps = 0.0;

    const std::vector<cv::Scalar> CLASS_COLORS = {
        {0, 255,   0},
        {0, 165, 255},
        {0,   0, 255},
        {255, 0, 255},
    };

    // ── 检测结果回调（推理线程）──
    auto callback = [&](const std::vector<Detection>& dets,
                        int frame_id,
                        const void* raw_ptr,
                        int src_w, int src_h)
    {
        ++frame_count;
        auto now = std::chrono::steady_clock::now();
        double elapsed = std::chrono::duration<double>(now - t_start).count();
        if (elapsed >= 1.0) {
            current_fps = frame_count / elapsed;
            printf("[FPS] %.1f  frame=%d  det=%zu\n",
                   current_fps, frame_id, dets.size());
            frame_count = 0;
            t_start     = now;
        }

        for (const auto& d : dets) {
            const char* cls = (d.class_id < (int)cfg.class_names.size())
                                  ? cfg.class_names[d.class_id].c_str()
                                  : "unknown";
            printf("  [%s] conf=%.2f  box=(%.0f,%.0f)-(%.0f,%.0f)\n",
                   cls, d.confidence, d.x1, d.y1, d.x2, d.y2);
        }

        if (!raw_ptr) return;

        // 只在真正需要成图时才拷贝，避免每帧 4MB memcpy 白烧 CPU
        const bool need_image =
            (!headless) ||
            (!save_dir.empty() && save_every > 0 && (frame_id % save_every == 0));
        if (!need_image) return;

        const size_t bytes = static_cast<size_t>(src_w) * src_h * 2;
        if (g_disp_back.raw.size() != bytes) g_disp_back.raw.resize(bytes);
        std::memcpy(g_disp_back.raw.data(), raw_ptr, bytes);

        g_disp_back.dets     = dets;
        g_disp_back.fps      = current_fps;
        g_disp_back.w        = src_w;
        g_disp_back.h        = src_h;
        g_disp_back.frame_id = frame_id;
        g_disp_back.ready    = true;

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

    printf("[main] Running... (headless=%d) Ctrl+C 退出\n", (int)headless);

    DisplayData local;

    if (!headless) {
        cv::namedWindow("YOLO Detection", cv::WINDOW_AUTOSIZE);
    }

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

        if (has_frame && !local.raw.empty()) {
            // RAW（10bit 左对齐）→ 8bit 灰度 → Bayer 去马赛克 → BGR
            cv::Mat raw16(local.h, local.w, CV_16UC1, local.raw.data());
            cv::Mat img8;
            raw16.convertTo(img8, CV_8U, 255.0 / 65535.0);

            cv::Mat bgr;
            cv::cvtColor(img8, bgr,
                         cfg.bayer_rggb ? cv::COLOR_BayerRG2BGR
                                        : cv::COLOR_BayerBG2BGR);

            for (const auto& d : local.dets) {
                const cv::Scalar& color =
                    (d.class_id < (int)CLASS_COLORS.size())
                        ? CLASS_COLORS[d.class_id]
                        : cv::Scalar(255, 255, 255);
                cv::rectangle(bgr,
                              cv::Point((int)d.x1, (int)d.y1),
                              cv::Point((int)d.x2, (int)d.y2),
                              color, 2);
                std::string label =
                    (d.class_id < (int)cfg.class_names.size()
                         ? cfg.class_names[d.class_id] : "unknown")
                    + " " + std::to_string((int)(d.confidence * 100)) + "%";
                int baseline = 0;
                cv::Size tsz = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX,
                                               0.6, 2, &baseline);
                int ly = std::max((int)d.y1 - 4, tsz.height + 4);
                cv::rectangle(bgr,
                              cv::Point((int)d.x1, ly - tsz.height - 4),
                              cv::Point((int)d.x1 + tsz.width, ly + baseline - 4),
                              color, cv::FILLED);
                cv::putText(bgr, label, cv::Point((int)d.x1, ly - 4),
                            cv::FONT_HERSHEY_SIMPLEX, 0.6,
                            cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
            }

            char fpsbuf[64];
            snprintf(fpsbuf, sizeof(fpsbuf), "FPS: %.1f", local.fps);
            cv::putText(bgr, fpsbuf, cv::Point(10, 34),
                        cv::FONT_HERSHEY_SIMPLEX, 1.0,
                        cv::Scalar(0, 0, 0), 4, cv::LINE_AA);
            cv::putText(bgr, fpsbuf, cv::Point(10, 34),
                        cv::FONT_HERSHEY_SIMPLEX, 1.0,
                        cv::Scalar(0, 255, 0), 2, cv::LINE_AA);

            if (!save_dir.empty()) {
                char path[512];
                snprintf(path, sizeof(path), "%s/frame_%05d.jpg",
                         save_dir.c_str(), local.frame_id);
                if (cv::imwrite(path, bgr)) {
                    ++saved;
                    printf("[main] saved %s\n", path);
                } else {
                    fprintf(stderr, "[main] imwrite failed: %s\n", path);
                }
            }

            if (!headless) {
                cv::imshow("YOLO Detection", bgr);
            }
        }

        if (headless) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        } else {
            int key = cv::waitKey(1);
            if (key == 27) { g_quit = true; pipeline.stop(); }
        }
    }

    pipeline.stop();
    if (!headless) cv::destroyAllWindows();
    printf("[main] done, saved %d image(s)\n", saved);
    return 0;
}

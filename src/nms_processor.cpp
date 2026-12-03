#include "nms_processor.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>

void NmsProcessor::init(float conf_thresh, float nms_thresh,
                        int num_classes,
                        std::vector<std::string> class_names)
{
    conf_thresh_  = conf_thresh;
    nms_thresh_   = nms_thresh;
    num_classes_  = num_classes;
    class_names_  = std::move(class_names);
}

// ─────────────────────────────────────────────────────────────────────────────

std::vector<Detection> NmsProcessor::process(
    const float* raw_output,
    int channels, int boxes,
    float lb_scale, int lb_pad_x, int lb_pad_y,
    int img_w, int img_h) const
{
    // YOLO11 输出 layout: [channels, boxes]
    //   channels = 4 (cx, cy, w, h) + num_classes
    //   值域：cx/cy/w/h 为 640 坐标系下像素值，class scores 为 sigmoid 后概率

    // ── 一次性诊断：打印每个通道的数值范围 ──
    // 用来判断类别分数是「已过 sigmoid 的概率」还是「原始 logits」
    static const bool dbg_on = (std::getenv("YOLO_NMS_DEBUG") != nullptr);
    static bool dbg_done = false;
    if (dbg_on && !dbg_done) {
        dbg_done = true;
        for (int c = 0; c < channels; ++c) {
            float mn = 1e30f, mx = -1e30f;
            for (int b = 0; b < boxes; ++b) {
                float v = raw_output[(size_t)c * boxes + b];
                if (v < mn) mn = v;
                if (v > mx) mx = v;
            }
            printf("[NMS-dbg] ch%-2d  min=%9.4f  max=%9.4f\n", c, mn, mx);
        }
    }

    int nc = channels - 4;
    std::vector<Detection> candidates;
    candidates.reserve(512);

    for (int b = 0; b < boxes; ++b) {
        // 读取 class 最大分数
        float max_score = 0.0f;
        int   best_cls  = 0;
        for (int c = 0; c < nc; ++c) {
            float s = raw_output[(4 + c) * boxes + b];
            if (s > max_score) { max_score = s; best_cls = c; }
        }
        if (max_score < conf_thresh_) continue;

        // 读取 cx, cy, w, h（网络输入坐标系，0~640）
        float cx = raw_output[0 * boxes + b];
        float cy = raw_output[1 * boxes + b];
        float bw = raw_output[2 * boxes + b];
        float bh = raw_output[3 * boxes + b];

        // 转换为 x1y1x2y2（网络坐标）
        float nx1 = cx - bw * 0.5f;
        float ny1 = cy - bh * 0.5f;
        float nx2 = cx + bw * 0.5f;
        float ny2 = cy + bh * 0.5f;

        // Letterbox 逆变换 → 原始图像坐标
        float ox1 = (nx1 - lb_pad_x) / lb_scale;
        float oy1 = (ny1 - lb_pad_y) / lb_scale;
        float ox2 = (nx2 - lb_pad_x) / lb_scale;
        float oy2 = (ny2 - lb_pad_y) / lb_scale;

        // 裁剪到图像边界
        ox1 = std::max(0.0f, std::min(ox1, static_cast<float>(img_w - 1)));
        oy1 = std::max(0.0f, std::min(oy1, static_cast<float>(img_h - 1)));
        ox2 = std::max(0.0f, std::min(ox2, static_cast<float>(img_w - 1)));
        oy2 = std::max(0.0f, std::min(oy2, static_cast<float>(img_h - 1)));

        if (ox2 <= ox1 || oy2 <= oy1) continue;

        candidates.push_back({ox1, oy1, ox2, oy2, max_score, best_cls});
    }

    return nms(candidates);
}

// ─────────────────────────────────────────────────────────────────────────────

float NmsProcessor::iou(const Detection& a, const Detection& b) {
    float ix1 = std::max(a.x1, b.x1);
    float iy1 = std::max(a.y1, b.y1);
    float ix2 = std::min(a.x2, b.x2);
    float iy2 = std::min(a.y2, b.y2);

    float inter_w = std::max(0.0f, ix2 - ix1);
    float inter_h = std::max(0.0f, iy2 - iy1);
    float inter   = inter_w * inter_h;
    if (inter == 0.0f) return 0.0f;

    float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / (area_a + area_b - inter);
}

std::vector<Detection> NmsProcessor::nms(std::vector<Detection>& dets) const {
    // 按置信度降序
    std::sort(dets.begin(), dets.end(),
              [](const Detection& a, const Detection& b) {
                  return a.confidence > b.confidence;
              });

    std::vector<bool> suppressed(dets.size(), false);
    std::vector<Detection> result;
    result.reserve(dets.size());

    for (size_t i = 0; i < dets.size(); ++i) {
        if (suppressed[i]) continue;
        result.push_back(dets[i]);
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (suppressed[j]) continue;
            if (dets[j].class_id != dets[i].class_id) continue;
            if (iou(dets[i], dets[j]) >= nms_thresh_)
                suppressed[j] = true;
        }
    }
    return result;
}

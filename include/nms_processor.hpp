#pragma once
#include <vector>
#include <string>

struct Detection {
    float x1, y1, x2, y2;   // 原始图像坐标（已还原 letterbox）
    float confidence;
    int   class_id;
};

/**
 * NmsProcessor
 *
 * CPU 端后处理：
 *   1. 置信度过滤
 *   2. 坐标还原（Letterbox 逆变换）
 *   3. 逐类别 NMS
 */
class NmsProcessor {
public:
    NmsProcessor() = default;

    /**
     * @param conf_thresh  置信度阈值（默认 0.5）
     * @param nms_thresh   NMS IoU 阈值（默认 0.45）
     * @param num_classes  类别数
     * @param class_names  类别名（可选）
     */
    void init(float conf_thresh = 0.5f, float nms_thresh = 0.45f,
              int num_classes = 4,
              std::vector<std::string> class_names = {});

    /**
     * 执行后处理
     * @param raw_output  TRT 推理原始输出（主机内存），shape [channels, boxes]
     * @param channels    4 + num_classes
     * @param boxes       8400
     * @param lb_scale    letterbox 缩放比
     * @param lb_pad_x    letterbox 左填充
     * @param lb_pad_y    letterbox 上填充
     * @param img_w / img_h  原始图像尺寸（用于裁剪边界）
     */
    std::vector<Detection> process(
        const float* raw_output,
        int channels, int boxes,
        float lb_scale, int lb_pad_x, int lb_pad_y,
        int img_w, int img_h) const;

    const std::vector<std::string>& classNames() const { return class_names_; }

private:
    float conf_thresh_ = 0.5f;
    float nms_thresh_  = 0.45f;
    int   num_classes_ = 4;
    std::vector<std::string> class_names_;

    static float iou(const Detection& a, const Detection& b);
    std::vector<Detection> nms(std::vector<Detection>& dets) const;
};
